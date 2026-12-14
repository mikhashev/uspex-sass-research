# Stage B: the pipelines of the search space on hardware (RTX 3060)

`scripts/hw_pipelines.py` runs each pipeline mode of `search/` on the GPU with the rest of the genome left at the baseline, in one session with the stock harness. Per pipeline it keeps the emitted `candidate_kernels.asm`, `parity_seed*.jsonl`, `stress.jsonl` and `bench_run*.jsonl`; `summary.json` holds the verdicts and the medians. Same host and binary as `stage_b_host_b/`.

| pipeline | verdict |
|---|---|
| `baseline_w_pp` | parity 3 x 10/10, stress 5000 for both kernels; timed, and within 0.1 % of the stock harness on every cell: the emitter's baseline is the upstream kernel |
| `x_pp` | parity 3 x 10/10 on seeds 1, 101 and 202, each line equal to the stock harness's (`max_abs` and `rel_l2` included, so the output is bit-equal), repeats bit-exact, stress 5000 for both kernels; timed |
| `wx_xds_pp` | no return from the first launch: the parity run of seed 1 was killed after 20 s, having written its `init` line. Under a launch of 56 registers it runs, and with its header brought in as two 64-bit loads it runs at 48 too; the last two sections |
| `wx_xds_pp_split` | the same |

## `x_pp` against the stock harness

Medians of 5 runs x 6 rounds x 2 samples, all in one session. `x_pp` brings the next load of the quantized activation forward to the top of the loop, into `R18:R19` on the barrier the baseline leaves free (5); nothing else of the genome differs from the baseline.

| shape | stock `1w`, us | stock `4w`, us | `x_pp` `1w`, % | `x_pp` `4w`, % |
|---|---|---|---|---|
| `4096x4096` | 33.20 | 32.38 | -1.6 | -0.9 |
| `12288x4096` | 93.59 | 92.18 | -0.5 | -0.3 |
| `4096x12288` | 107.41 | 93.23 | -7.4 | -0.5 |
| `5120x5120` | 51.38 | 49.88 | -1.2 | -0.8 |
| `17408x5120` | 165.33 | 161.84 | -1.2 | -0.2 |
| `5120x17408` | 202.74 | 164.16 | -8.4 | -0.6 |
| `5120x25600` | 291.93 | 261.60 | -6.9 | -5.6 |
| `1024x3072` | 7.37 | 8.15 | -1.4 | -0.1 |
| `2048x2048` | 10.09 | 10.79 | -2.8 | -0.0 |

- `1w` gains 7 to 8 % on the three shapes with `K` of 12288 and more, where it was at 77 to 83 % of peak after turnaround, and `4w` 5.6 % on `5120x25600`, where it was at 87.5 %.
- In the cells the engine runs, that is -5.6 % on `5120x25600` (`4w`) and -0.1 to -1.6 % on the rest. Measured against the records of `stage_b_host_b/`, taken earlier with the stock harness, the same comparison gives -5.7 %.
## `x_pp` in the cells the engine runs, per model

`x_pp/engine_shapes.json` is `scripts/shape_sweep.py` on the same shapes as `stage_b_dispatch/engine_shapes.json`, taken about an hour after it. The time is the engine's kernel in each cell, in us per launch; `matvec and lm_head` sums QKV, O and Down over the layers and adds `lm_head`, scaled by rows as in `stage_b_dispatch/`.

| model | QKV | O | Down | `lm_head` | matvec and `lm_head` per token |
|---|---|---|---|---|---|
| 0.6B | 15.16, 15.24 | 6.32, 6.35 | 8.14, 8.14 | -0.1 % | 1112, 1115 (+0.2 %) |
| 1.7B | 18.82, 19.10 | 10.80, 10.80 | 26.03, 25.78 | -0.1 % | 2122, 2122 (0.0 %) |
| 4B | 30.91, 30.58 | 21.87, 21.65 | 48.60, 47.96 | -0.2 % | 4359, 4315 (-1.0 %) |
| 8B | 48.40, 48.05 | 32.74, 32.42 | 93.19, 92.79 | -0.2 % | 7407, 7366 (-0.5 %) |
| 14B | 70.94, 69.24 | 49.87, 49.47 | 164.13, 163.10 | -1.0 % | 12827, 12687 (-1.1 %) |
| 32B | 100.61, 98.67 | 77.86, 77.78 | 261.49, 246.89 | -1.0 % | 29586, 28508 (-3.6 %) |

Each cell reads stock, `x_pp`.

- Where the engine runs it, `x_pp` is worth 3.6 % of the matvec time of the 32B model, whose Down is `5120x25600`, and 0.5 to 1.1 % on the 4B, 8B and 14B models. On the two smallest it changes nothing outside the run-to-run noise.
- The 7 to 8 % of `1w` on long rows is on cells the engine gives to `4w`. It is there if the crossover moves, or for a kernel that splits rows another way.
- The fused SwiGLU kernel is not timed by the harness and is not in these sums.

## The two pipelines that do not return: the last two registers are not the kernel's

- Both pass the static verifier and the emulator of `search/` (its tests cover every pipeline) and neither comes back from its first launch on this GPU, the 4-warp kernel in the parity run and the 1-warp kernel in the warm-up of `--bench-only` alike.
- With half of the pipelines of a random genome being these, `GpuHarnessBackend.evaluate` raising `DeviceFaultError` on a timeout ends a search run at its first random candidate (seed 101, `ee4d621a4de3`, pipeline `wx_xds_pp`). The GPU serves the next run after the hung one is killed.
- The cause is the registers, not the schedule. Both pipelines carry the next header in `R44:R47`; the two that run stay below `R46`. `scripts/reg_probe.py` adds one instruction to both kernels of `x_pp` and runs the parity (`register_probe.json`):

| | `R45` | `R46` | `R47` |
|---|---|---|---|
| `REGISTER_COUNT` 48: `S_MOV_I Rn, 1` in the prologue | 10/10 | no return | no return |
| `REGISTER_COUNT` 48: `S_IADD3_R R29, R29, Rn, RZ` before the accumulator | 10/10 | no return | no return |
| `REGISTER_COUNT` 56: both instructions | 10/10 | 10/10 | 10/10 |

- So on this SM86 GPU a kernel launched with `REGISTER_COUNT n` has `R0` to `R(n-3)`: an instruction that so much as reads `R(n-2)` or `R(n-1)`, and the launch never comes back. `nvrm.asm` says the same of SM120 in `gpu_qmd_to_v5`, which adds 2 there ("SM120 keeps two registers per thread for itself ... or its top two registers read as zero"); on SM86 `gpu_fill_qmd_base` writes the count as given, and the symptom is stronger. The engine and the harness launch both matvecs with 48, which leaves 46 registers. A verifier that allows `R<48` lets through a kernel that cannot run.
- Asking for 56 instead is not free: with the stock kernels on `5120x25600`, `1w` goes from 292 to 314 us and `4w` stays (261.7 against 260.8 us).
- Along the way, three schedule suspects were ruled out by hand-patching the emitted sources: a barrier shared by loads, six registers under one barrier, and a wait on a barrier nothing writes, which returns at once with stale data (6 of 10 parity cases fail, exit 1).

## The two pipelines under a launch of 56 registers

What the two would be worth if `R46` and `R47` were the kernel's. The harness takes `--regs N`, the count of registers per thread the launch asks for (48 as the engine does), and both scripts pass it on; the stock harness is timed under the same count.

```bash
python scripts/hw_candidate.py <x_pp.asm> <wx_xds_pp.asm> <wx_xds_pp_split.asm> --regs 56 --out artifacts/stage_b_candidates/rc56
```

The three sources are the `candidate_kernels.asm` of the pipeline directories above, each copied under the pipeline's name. Under 56 all three come back, pass parity on seeds 1, 101 and 202 with every line equal to the stock's, the two cases at `5120x25600` included, and 5000 chained launches on both kernels. `wx_xds_pp_split` gives the time of `wx_xds_pp` within 0.4 %.

The four columns in the middle are against the stock launched with 56, in the same session. The last is against the stock launched with 48, the engine's count, in the session of `stage_b_search_pilot/winners/stock/`, half an hour earlier.

| shape | stock at 48 `1w`/`4w`, us | stock at 56 `1w`/`4w`, us | `x_pp` `1w` | `wx_xds_pp` `1w` | `x_pp` `4w` | `wx_xds_pp` `4w` | `wx_xds_pp` against the stock at 48, `1w` / `4w` |
|---|---|---|---|---|---|---|---|
| `2048x2048` | 10.11 / 10.84 | 11.14 / 11.18 | -3.4 % | -7.0 % | -1.3 % | -3.9 % | +2.4 % / -0.8 % |
| `1024x3072` | 7.39 / 8.18 | 9.34 / 8.41 | -2.7 % | -3.9 % | -1.1 % | -2.6 % | +21.5 % / +0.2 % |
| `4096x4096` | 33.22 / 32.40 | 35.10 / 32.71 | -2.0 % | -4.1 % | -1.1 % | -1.9 % | +1.3 % / -1.0 % |
| `12288x4096` | 93.60 / 92.17 | 94.42 / 92.83 | -0.7 % | -1.5 % | -0.4 % | -0.7 % | -0.7 % / +0.0 % |
| `5120x5120` | 51.41 / 49.90 | 53.88 / 50.39 | -2.1 % | -5.3 % | -1.0 % | -1.7 % | -0.8 % / -0.7 % |
| `17408x5120` | 165.34 / 161.86 | 165.72 / 162.92 | -1.0 % | -1.8 % | -0.3 % | -0.5 % | -1.6 % / +0.2 % |
| `4096x12288` | 107.46 / 93.25 | 114.95 / 93.55 | -8.4 % | -14.4 % | -0.7 % | -1.5 % | -8.5 % / -1.2 % |
| `5120x17408` | 202.85 / 164.23 | 215.60 / 164.23 | -10.2 % | -20.7 % | -0.6 % | -1.4 % | -15.7 % / -1.4 % |
| `5120x25600` | 292.20 / 261.82 | 313.94 / 261.00 | -7.1 % | -18.9 % | -6.3 % | -8.5 % | -12.9 % / -8.8 % |

- Under the same launch `wx_xds_pp` takes 18.9 % off `1w` on `5120x25600`, 20.7 % on `5120x17408` and 14.4 % on `4096x12288`, where `x_pp` takes 7.1, 10.2 and 8.4; and 8.5 % off `4w` on `5120x25600`, where `x_pp` takes 6.3.
- The launch at 56 is the price. It costs the stock `1w` 6 to 7.5 % on the three shapes with `K` of 12288 and more, 5 to 10 % on the shapes of 2.6 to 16 MB, and 26 % on `1024x3072`; `4w` 0 to 3 %, the most on the smallest shapes. Against the stock at 48, `wx_xds_pp` is left with 12.9 % on `5120x25600`, 15.7 % on `5120x17408` and 8.5 % on `4096x12288` with `1w` and 8.8 % on `5120x25600` with `4w`, and is a fifth slower on `1024x3072` with `1w`.
- So the two are the better pipelines, by 2 points on `4w` at `5120x25600` and by 12 on `1w`, but only with two registers more than the engine's launch gives, and that launch cannot go to 56 for every kernel. The way to have them in the engine's launch is to fit them into `R0` to `R45`. At the baseline genome both kernels of `wx_xds_pp` leave `R22`, `R23`, `R26` and `R27` free under 46: two pairs, enough for the header brought in as two 64-bit loads where the pipeline now brings it as one 128-bit load into `R44:R47`.

`rc56/` holds the records: the stock's parity at the shape, stress and 5 table runs, and per pipeline its source, the same parity and stress runs and `summary.json` with the medians. The candidates' table samples are not kept, and the stress records are without their table lines.

## The two pipelines fitted into the engine's launch

The header does not need four registers in a row. Brought in as two 64-bit loads, into `R44:R45` and `R26:R27`, it leaves `R46` and `R47` alone, and nothing else of the baseline genome uses `R26` or `R27` in either kernel. One load becomes two, per block and buffer. `scripts/split_header_load.py` rewrites an emitted source this way and refuses anything that is not a `wx_xds` pipeline at the baseline genome.

```bash
python scripts/split_header_load.py artifacts/stage_b_candidates/wx_xds_pp/candidate_kernels.asm wx_xds_pp_refit.asm
python scripts/split_header_load.py artifacts/stage_b_candidates/wx_xds_pp_split/candidate_kernels.asm wx_xds_pp_split_refit.asm
python scripts/hw_candidate.py wx_xds_pp_refit.asm wx_xds_pp_split_refit.asm --out artifacts/stage_b_candidates/refit
python scripts/shape_sweep.py artifacts/stage_b_candidates/refit/wx_xds_pp_refit/q81_bench_cand --shapes <the shapes of stage_b_dispatch/engine_shapes.json> --out artifacts/stage_b_candidates/refit/engine_shapes.json
```

At the engine's 48 both come back, pass parity on seeds 1, 101 and 202 with every line equal to the stock's, the two cases at `5120x25600` included, and 5000 chained launches on both kernels. `wx_xds_pp_split` gives the time of `wx_xds_pp` within 0.3 % (`refit/`).

`scripts/harden_candidate.py` then ran both over the 31 shapes of the table and of the dispatch sweep on seeds 1 to 6: 186 runs and 2232 parity lines each, every line equal to the stock's (`refit/*/hardening.json`), and three stress runs of 50000 chained launches per kernel, all passing.

Against the stock timed in the same session:

| shape | stock `1w`, us | stock `4w`, us | re-fitted `wx_xds_pp` `1w`, % | re-fitted `wx_xds_pp` `4w`, % |
|---|---|---|---|---|
| `2048x2048` | 10.11 | 10.82 | -5.8 | -3.5 |
| `1024x3072` | 7.38 | 8.17 | -1.3 | -2.8 |
| `4096x4096` | 33.22 | 32.39 | -3.4 | -1.5 |
| `12288x4096` | 93.57 | 92.19 | -1.3 | -0.5 |
| `5120x5120` | 51.41 | 49.88 | -3.9 | -1.5 |
| `17408x5120` | 165.33 | 161.84 | -2.0 | -0.4 |
| `4096x12288` | 107.43 | 93.24 | -12.9 | -1.4 |
| `5120x17408` | 202.83 | 164.18 | -18.5 | -1.4 |
| `5120x25600` | 292.06 | 261.75 | -14.6 | -8.9 |

- `4w` is faster on every shape of the table: 8.8 % on `5120x25600`, 3.7 % on `2048x2048`, 1.4 to 1.5 % on the shapes of 10 to 56 MB. `x_pp` gave 5.6 % on `5120x25600` and 0 to 0.9 % on the rest.
- `1w` is faster on every shape too: 14.6 % on `5120x25600`, 18.5 % on `5120x17408`, 12.9 % on `4096x12288`, where `x_pp` gave 6.9, 8.4 and 7.4.

In the cells the engine runs, with its kernel, against the stock sweep of `stage_b_dispatch/`, taken on another day (`refit/engine_shapes.json`):

| shape | the engine's kernel | stock, us | re-fitted `wx_xds_pp` | `x_pp` |
|---|---|---|---|---|
| `1024x2048` | `4w` | 6.32 | -0.5 % | +0.4 % |
| `1024x3072` | `4w` | 8.14 | -2.9 % | -0.1 % |
| `2048x2048` | `4w` | 10.80 | -3.5 % | +0.0 % |
| `3072x1024` | `4w` | 11.67 | +3.4 % | +0.7 % |
| `3072x2048` | `4w` | 14.82 | -1.6 % | +1.1 % |
| `4096x1024` | `4w` | 15.16 | +2.9 % | +0.5 % |
| `4096x2048` | `4w` | 18.82 | -0.2 % | +1.5 % |
| `2560x4096` | `4w` | 21.87 | -3.6 % | -1.0 % |
| `2048x6144` | `4w` | 26.03 | -3.7 % | -1.0 % |
| `5120x2560` | `4w` | 28.36 | -0.9 % | +3.3 % |
| `6144x2560` | `1w` | 30.91 | -2.4 % | -1.1 % |
| `4096x4096` | `4w` | 32.74 | -1.7 % | -1.0 % |
| `5120x4096` | `4w` | 40.18 | -2.0 % | -0.7 % |
| `6144x4096` | `1w` | 48.40 | -2.4 % | -0.7 % |
| `2560x9728` | `4w` | 48.60 | -2.7 % | -1.3 % |
| `5120x5120` | `4w` | 49.87 | -1.5 % | -0.8 % |
| `6144x5120` | `1w` | 61.77 | -4.8 % | -1.8 % |
| `7168x5120` | `1w` | 70.94 | -3.8 % | -2.4 % |
| `5120x8192` | `4w` | 77.86 | -1.0 % | -0.1 % |
| `9216x5120` | `1w` | 90.56 | -3.4 % | -2.0 % |
| `4096x12288` | `4w` | 93.19 | -1.3 % | -0.4 % |
| `12288x4096` | `1w` | 93.63 | -1.1 % | -0.4 % |
| `10240x5120` | `1w` | 100.61 | -3.6 % | -1.9 % |
| `32768x2560` | `1w` | 153.01 | -0.5 % | -0.2 % |
| `5120x17408` | `4w` | 164.13 | -1.4 % | -0.6 % |
| `17408x5120` | `1w` | 165.21 | -1.9 % | -1.1 % |
| `65536x2048` | `1w` | 243.29 | -0.2 % | -0.1 % |
| `32768x4096` | `1w` | 243.91 | -0.5 % | -0.2 % |
| `131072x1024` | `1w` | 244.09 | -0.1 % | -0.1 % |
| `26214x5120` | `1w` | 246.56 | -1.6 % | -1.0 % |
| `5120x25600` | `4w` | 261.49 | -8.8 % | -5.6 % |

- Faster on 29 of the 31 shapes: 8.8 % on `5120x25600`, 3.4 to 4.8 % on the cells of 6144 to 10240 rows with `K` of 5120, 0 to 3.7 % on the rest. Slower on two of the small ones: `3072x1024` by 3.4 % and `4096x1024` by 2.9 %.
- Per model, stock first; the time is the engine's kernel in each cell, in us per launch, and `matvec and lm_head` sums as in the `x_pp` table:

| model | QKV | O | Down | `lm_head` | matvec and `lm_head` per token |
|---|---|---|---|---|---|
| 0.6B | 15.16, 15.60 | 6.32, 6.29 | 8.14, 7.91 | -0.1 % | 1112, 1117 (+0.4 %) |
| 1.7B | 18.82, 18.77 | 10.80, 10.42 | 26.03, 25.06 | -0.2 % | 2122, 2082 (-1.9 %) |
| 4B | 30.91, 30.18 | 21.87, 21.09 | 48.60, 47.29 | -0.5 % | 4359, 4254 (-2.4 %) |
| 8B | 48.40, 47.23 | 32.74, 32.16 | 93.19, 91.93 | -0.5 % | 7407, 7293 (-1.5 %) |
| 14B | 70.94, 68.27 | 49.87, 49.13 | 164.13, 161.80 | -1.6 % | 12827, 12574 (-2.0 %) |
| 32B | 100.61, 97.04 | 77.86, 77.09 | 261.49, 238.52 | -1.6 % | 29586, 27816 (-6.0 %) |

- Against `x_pp` on the same sums: 32B -6.0 % against -3.6 %, 4B -2.4 % against -1.0 %, 8B -1.5 % against -0.5 %, 14B -2.0 % against -1.1 %, 1.7B -1.9 % against 0.0 %; the 0.6B model gains nothing with either: its QKV, `4096x1024`, is 2.9 % slower, and the 0.1 to 2.9 % the other cells save does not cover it.

`refit/` holds the records in the form of `rc56/`, and `engine_shapes.json` of the sweep.
