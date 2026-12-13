# Stage B: the pipelines of the search space on hardware (RTX 3060)

`scripts/hw_pipelines.py` runs each pipeline mode of `search/` on the GPU with the rest of the genome left at the baseline, in one session with the stock harness. Per pipeline it keeps the emitted `candidate_kernels.asm`, `parity_seed*.jsonl`, `stress.jsonl` and `bench_run*.jsonl`; `summary.json` holds the verdicts and the medians. Same host and binary as `stage_b_host_b/`.

| pipeline | verdict |
|---|---|
| `baseline_w_pp` | parity 3 x 10/10, stress 5000 for both kernels; timed, and within 0.1 % of the stock harness on every cell: the emitter's baseline is the upstream kernel |
| `x_pp` | parity 3 x 10/10 on seeds 1, 101 and 202, each line equal to the stock harness's (`max_abs` and `rel_l2` included, so the output is bit-equal), repeats bit-exact, stress 5000 for both kernels; timed |
| `wx_xds_pp` | no return from the first launch: the parity run of seed 1 was killed after 20 s, having written its `init` line. Under a launch of 56 registers it runs; the last section |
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
