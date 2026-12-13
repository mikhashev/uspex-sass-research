# Stage B on host B: first GPU run (RTX 3060)

Raw records of the Stage B checks on the Ubuntu node (Steps 1 to 5), produced by `harness/q81_bench` built with `SSE2=1` against `llm.asm` at `b7b1cfe`. Environment and exact commands: `env.txt`.

| file | command | result |
|---|---|---|
| `step4_test_only.jsonl` | `make -C harness SSE2=1 test` | 6/6 `parity` lines `pass` (`max_abs` 0, `rel_l2` 0, `reason` `ok`), 2/2 `repeat` lines `bit_exact`, exit 0 |
| `step5_bench_run1..5.jsonl` | `./harness/build/q81_bench --bench-only --l2-mb 3 --iters 32 --rounds 6` | 9 shapes x ABBA x 6 rounds, 32 chained launches per sample; one warm-up run was discarded before run 1 |
| `step5_stress_5000.jsonl` | `./harness/build/q81_bench --stress 5000` | tests, bench, then 5000 chained launches per kernel: `pass` for `4w` and `1w`, exit 0 |

## Baseline

Median ns per launch over the 60 samples of each cell (5 runs x 6 rounds x 2 slots). `B160` is what the kernel reads per launch (`bytes_160`). Peak is 360 GB/s (192-bit GDDR6 at 15 Gbps).

| shape | B160, MB | `1w`, us | `4w`, us | `4w`/`1w` | `1w`, GB/s | `4w`, GB/s | `4w`, % of peak |
|---|---|---|---|---|---|---|---|
| `4096x4096` | 10.51 | 33.19 | 32.39 | 0.976 | 316.5 | 324.4 | 90.1 |
| `12288x4096` | 31.51 | 93.54 | 92.13 | 0.985 | 336.9 | 342.0 | 95.0 |
| `4096x12288` | 31.49 | 107.37 | 93.19 | 0.868 | 293.3 | 337.9 | 93.9 |
| `5120x5120` | 16.41 | 51.36 | 49.85 | 0.971 | 319.6 | 329.2 | 91.4 |
| `17408x5120` | 55.78 | 165.21 | 161.79 | 0.979 | 337.6 | 344.8 | 95.8 |
| `5120x17408` | 55.75 | 202.70 | 164.13 | 0.810 | 275.0 | 339.7 | 94.3 |
| `5120x25600` | 81.97 | 291.83 | 261.52 | 0.896 | 280.9 | 313.5 | 87.1 |
| `1024x3072` | 1.97 | 7.39 | 8.17 | 1.106 | 267.1 | 241.5 | 67.1 |
| `2048x2048` | 2.63 | 10.11 | 10.81 | 1.070 | 260.4 | 243.4 | 67.6 |

Stress: `4w` 164.3 ms for 5000 launches (32.9 us each), `1w` 166.9 ms (33.4 us each), both with canaries intact and every launch bit-exact.

Train and held-out shapes follow `STAGE_A_FEASIBILITY.md` section 6.4: train is `4096x4096`, `4096x12288`, `5120x17408`, the others are held out.

## Noise

- A/A (the same variant timed twice within a round): median 0.02-0.33 % per cell; the two shapes under 3 MB are the noisiest (0.19-0.33 %).
- 14 of 1080 samples (1.3 %) lie more than 5 % above the median of their cell, the largest at 2.7x: Xorg shares the card. Take medians, never single samples.
- Between the 5 runs the median of a cell agrees within 0.2 % on the shapes of 10 MB and more, with one exception (run 3 of `12288x4096` `4w`, +0.85 %, four slow samples in it), and within 0.6 % on the two smallest shapes.
- By section 7 of `STAGE_A_FEASIBILITY.md` (`max(3 x noise floor, 2.0 %)`) the improvement threshold stays at 2.0 %.
