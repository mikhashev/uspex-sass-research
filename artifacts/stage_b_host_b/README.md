# Stage B on host B: checks, baseline and sweeps (RTX 3060)

Raw records of the Stage B checks on the Ubuntu node, produced by `harness/q81_bench` built with `SSE2=1` against `llm.asm` at `b7b1cfe`. `f7b06d2`, the later `origin/main`, assembles the same `q81_bench` (same sha256, `env.txt`), so the records hold for it too. Environment and exact commands: `env.txt`.

| file | command | result |
|---|---|---|
| `step4_test_only.jsonl` | `make -C harness SSE2=1 test` | 10/10 `parity` lines `pass`, 2/2 `repeat` lines `bit_exact`, exit 0 |
| `step4_test_only_seeds.jsonl` | `./harness/build/q81_bench --test-only --seed 1` (then `2`, `3`, `12345`) | 4 x 10/10 `pass`, 8/8 `repeat` `bit_exact` |
| `step4_test_only_minimal_set.jsonl` | `make -C harness SSE2=1 KERNELS_ASM=$PWD/harness/kernels_q81_set.asm BUILD_DIR=build/minimal test` | the same lines; only `sass_bytes` differs (21248 against 256768) |
| `step4_negative_control.jsonl`, `step4_negative_control_candidate.diff` | the candidate of the diff, built through `KERNELS_ASM`, default run; remade with the later harness, which has 28 parity cases | 26/28 `parity` lines fail with `tolerance`, no `bench` line, exit 1 |
| `step5_bench_run1..5.jsonl` | `./harness/build/q81_bench --bench-only --l2-mb 3 --iters 32 --rounds 6` | 9 shapes x ABBA x 6 rounds, 32 chained launches per sample; one warm-up run was discarded before run 1 |
| `step5_stress_5000.jsonl` | `./harness/build/q81_bench --stress 5000` | tests, bench, then 5000 chained launches per kernel: `pass` for `4w` and `1w`, exit 0 |
| `step5_sweeps.json` | `python3 scripts/bench_sweeps.py harness/build/q81_bench artifacts/stage_b_host_b/step5_sweeps.json` | medians of 5 runs x 6 rounds x 2 slots per cell, for `--iters`, `--l2-mb` and five small shapes |

`python3 scripts/bench_stats.py artifacts/stage_b_host_b/step5_bench_run*.jsonl --turnaround-us 1.49,1.60 --markdown` prints the baseline and the noise below.

## Baseline

Median ns per launch over the 60 samples of each cell (5 runs x 6 rounds x 2 slots). `B160` is what the kernel reads per launch (`bytes_160`). Peak is 360 GB/s (192-bit GDDR6 at 15 Gbps). The last two columns take the turnaround of the dependent chain off each launch (1.49 us for `1w`, 1.60 us for `4w`, from `64x256` in the sweeps) and are what the kernel alone reaches.

| shape | B160, MB | `1w`, us | `4w`, us | `4w`/`1w` | `1w`, GB/s | `4w`, GB/s | `4w`, % of peak | `1w` kernel, % of peak | `4w` kernel, % of peak |
|---|---|---|---|---|---|---|---|---|---|
| `1024x3072` | 1.97 | 7.39 | 8.17 | 1.105 | 267.1 | 241.6 | 67.1 | 92.9 | 83.5 |
| `2048x2048` | 2.63 | 10.11 | 10.81 | 1.070 | 260.5 | 243.5 | 67.6 | 84.9 | 79.4 |
| `4096x4096` | 10.51 | 33.24 | 32.43 | 0.976 | 316.1 | 324.0 | 90.0 | 91.9 | 94.7 |
| `5120x5120` | 16.41 | 51.42 | 49.92 | 0.971 | 319.1 | 328.7 | 91.3 | 91.3 | 94.3 |
| `4096x12288` | 31.49 | 107.44 | 93.25 | 0.868 | 293.1 | 337.7 | 93.8 | 82.6 | 95.4 |
| `12288x4096` | 31.51 | 93.58 | 92.16 | 0.985 | 336.7 | 341.9 | 95.0 | 95.1 | 96.7 |
| `5120x17408` | 55.75 | 202.85 | 164.18 | 0.809 | 274.8 | 339.6 | 94.3 | 76.9 | 95.2 |
| `17408x5120` | 55.78 | 165.31 | 161.86 | 0.979 | 337.4 | 344.6 | 95.7 | 94.6 | 96.7 |
| `5120x25600` | 81.97 | 292.12 | 261.75 | 0.896 | 280.6 | 313.2 | 87.0 | 78.3 | 87.5 |

The engine gives `M <= 5120` to `4w` and the rest to `1w`. In the cells it uses, the kernel alone is at 94-95 % of peak on six shapes, 87.5 % on `5120x25600`, and 79-84 % on the two under 3 MB, where a fifth of each launch is turnaround.

Parity: the all-zero cases and the two up to `5x1024` come out bit-equal to the reference. At bench scale `max_abs` is 3.0e-5 to 1.2e-4 and `rel_l2` 4.3e-8 to 6.9e-8 against the 1e-5 gate; the four seeds move `rel_l2` between 1.6e-8 and 1.3e-7.

Stress: `4w` 161.5 ms for 5000 launches (32.3 us each), `1w` 165.5 ms (33.1 us each), both with canaries intact and every launch bit-exact.

Train and held-out shapes follow `STAGE_A_FEASIBILITY.md` section 6.4: train is `4096x4096`, `4096x12288`, `5120x17408`, the others are held out.

## Noise

- A/A (the same variant timed twice within a round): median 0.04-0.45 % per cell; the two shapes under 3 MB are the noisiest (0.19-0.45 %).
- 10 of 1080 samples (0.9 %) lie more than 5 % above the median of their cell, the largest at 3.4x: Xorg shares the card. Take medians, never single samples.
- Between the 5 runs the median of a cell agrees within 0.24 % on the shapes of 10 MB and more, and within 0.62 % on the two smallest.
- Against the records of the previous commit, taken with another build of the harness on another day: within 0.14 % on the shapes of 10 MB and more, within 0.04 % on the two smallest.
- By section 7 of `STAGE_A_FEASIBILITY.md` (`max(3 x noise floor, 2.0 %)`) the improvement threshold stays at 2.0 %.

## What sits around the kernel

`step5_sweeps.json`. A chain of i dependent launches takes `i * (kernel + turnaround) + C`.

| | `1w` | `4w` |
|---|---|---|
| `C`, the fixed cost of a chain, over the shape table | 2.8-7.8 us | 3.6-8.0 us |
| the same per launch at 32 launches | 0.09-0.24 us | 0.11-0.25 us |
| turnaround: `64x256` at 32 launches, 10.8 KB read | 1.49 us | 1.60 us |

Small shapes, us per launch at 1 and at 32 launches per chain:

| shape | `1w`, 1 | `1w`, 32 | `4w`, 1 | `4w`, 32 |
|---|---|---|---|---|
| `64x256` | 5.76 | 1.49 | 5.96 | 1.60 |
| `256x256` | 6.02 | 1.69 | 6.41 | 1.93 |
| `1024x256` | 6.46 | 2.23 | 8.55 | 4.39 |
| `4096x256` | 8.86 | 4.53 | 15.62 | 12.66 |
| `1024x1024` | 7.49 | 3.53 | 9.47 | 4.92 |

- `64x256` reads 10.8 KB, 0.03 us at peak: its 1.49 us is one dependent launch before the next one starts, the floor under every launch. No schedule change touches it. It is a fifth of `1024x3072` and 0.5 % of `5120x25600`.
- `C` is 2.8-8.0 us per chain, so at 32 launches it adds 0.09-0.25 us to each: 1.1-1.5 % of a launch on the two smallest shapes, under 0.6 % on the others. A line in 1/i leaves up to 1.6 us on `5120x25600` `1w`, so `C` is a guide, not a constant.
- `1024x256` and `4096x256` read 160 KB and 640 KB, 0.5 us and 1.8 us at peak. `1w` takes 2.2 us and 4.5 us, `4w` 4.4 us and 12.7 us: at `K = 256` each `4w` warp has a quarter of a block to stream, one row per block, and a reduction to sit through.

## L2

`--l2-mb` sets how many rotated copies of the weights the chain cycles through (`n_rot` in each `bench` line).

- `2048x2048` `1w` runs 8.85 us while the chain reads one copy of its 2.63 MB and 10.1-10.4 us from two copies up: 2.63 MB fits in L2, 5.3 MB does not. That brackets the capacity around the assumed 3 MB.
- `1024x3072` gains 3.3 % from keeping its 1.97 MB in L2 (7.39 us with two copies, 7.64 with sixteen); `4w` on `2048x2048` gains nothing (10.75 us against 10.78-11.08 us).
- On the shapes of 10 MB and more the time moves within 1 % from one to thirteen copies, with one exception: `4096x12288` `1w`, +1.4 % at five copies.
- At the default of 3 MB every shape of the table streams from DRAM (`n_rot` of 3 to 4 puts 7.9 MB under the two smallest).

## Candidate file, seed, shape, and the gate

- `KERNELS_ASM=<file>` assembles that file in place of `dense/kernels_sm86.asm`. `harness/kernels_q81_set.asm` is the upstream `q4k/kernels_q4k_dp4a_sm86.asm` plus copies of the constants and the pad macro it takes from two files that are not included: 0.2 s to assemble against 1.4 s, 21248 B against 256768 B. Its image is a 256-byte aligned block of the full set (`scripts/test_kernels_set.py`), and on the GPU its `--test-only` lines are those of the full set (`step4_test_only_minimal_set.jsonl`).
- A candidate includes its own kernel source, by absolute path or through the `-I` directories of the Makefile. The negative control is `kernels_q81_set.asm` including a copy of the dp4a source with one PRMT selector changed, `0x7652` to `0x7653` on line 262, in the compute macro both kernels share:

  ```bash
  sed '262s/0x7652/0x7653/' "$LLM_ASM_DIR/00-engine/kernels/sm86/dense/q4k/kernels_q4k_dp4a_sm86.asm" > broken.asm
  sed 's|%include "q4k/kernels_q4k_dp4a_sm86.asm"|%include "'"$PWD"'/broken.asm"|' harness/kernels_q81_set.asm > candidate.asm
  make -C harness SSE2=1 KERNELS_ASM=$PWD/candidate.asm BUILD_DIR=build/candidate
  ./harness/build/candidate/q81_bench
  ```

  26 of the 28 parity cases fail with `tolerance` (`rel_l2` 5.7e-3 to 2.4e-2; the two all-zero cases pass), no `bench` line is written, the exit code is 1.
- The gate holds only when the parity cases ran: `--bench-only` skips them. Run a candidate without it, and read timing only after an exit code of 0.
- A run proves every shape it is going to time: with `--shape M K` both kernels get a parity case at that shape, and a default run gets one per table shape, 28 parity cases in all, with `add_res` 0 as the benchmark sets it. The reason is in `artifacts/stage_b_search_pilot/README.md`: among the search's candidates 27 pass the bench-scale case `5120x17408` and fail `128x12288`, 31 the other way round. `--test-only` alone runs the ten fixed cases, and its lines are what they were.
- `--seed <u64>` fixes the data and the `init` line echoes it. Seed 0 is ignored, as it would leave the generator at zero. The default is 11400714819323198485.
- `--shape M K` times that one shape with both kernels instead of the table. `M` from 1 to 262016, `K` a multiple of 256 from 256 to 1048576, the weights at most 80 MiB. `151936x4096` (371 MiB) does not fit. Anything else, a stray argument, or an option without its value exits 2 with one `error` line before the GPU is touched.

## The harness since the records

Three changes on the host side of `q81_bench.asm` after the bench, stress and sweep records were taken, none in a timed region (`env.txt` has both binaries):

- A parity case for every shape a run is going to time, both kernels, as above.
- The FP64 reference takes two rows at a time through packed SSE2 and `pmaddwd`, each row summed in its old order: 24 ms against 85 ms for 131M MACs, the same bits.
- The staging buffer for uploads is cached, as the engine's own is. Uncached, the copy of the weights into it ran at 274 MB/s and was three quarters of a parity case at bench scale; the copy is now 12 ms for 82 MB.
- `--regs N` sets the count of registers per thread the launch asks for, 48 as the engine does; any other is echoed in the `init` line. `scripts/reg_probe.py` and `scripts/hw_pipelines.py` take it too. What it shows on the two pipelines that need `R46` and `R47` is in `artifacts/stage_b_candidates/README.md`.

With the later binary `step4_test_only.jsonl`, `step4_test_only_seeds.jsonl` and `step4_test_only_minimal_set.jsonl` reproduce line for line; only `step4_negative_control.jsonl` was remade. The bench records were not: the table medians of a default run agree within 0.64 % between the two binaries, the largest change of a median over 18 shape and kernel pairs, two runs of each, which is inside the noise above. 840 parity lines over 30 default runs, none failed. A default run takes 2.0 s against 2.9 s, `--test-only` 0.26 s against 0.74 s.
