# Stage B: the search on the GPU with every pipeline runnable (RTX 3060)

The pilot of `stage_b_search_pilot/` again, with the two `wx_xds` pipelines
runnable: `scripts/hw_search.py`, a wrapper since removed, brought their header
in as two 64-bit loads (`scripts/split_header_load.py`) before it looked for
`R46` and `R47`, and the harness is the later one, with a parity case at the
timed shape. Same methods, seeds, budget and shape:

```bash
python3 scripts/hw_search.py --mode gpu --methods random,local,uspex --seeds 101,202,303 --budget 60 \
    --shape 5120 25600 --variant 4w --out-dir harness/build/search_fitted
python3 scripts/search_trace_stats.py harness/build/search_fitted --markdown   # the first table below
```

That is the command as it was run. `search/` then took the wrapper's work on
itself, and the same pilot straight through `search/` is in
`stage_b_search_native/`, with every evaluation timed: the 96 that this one lost
at bench scale only all had a load with a stall of 1 cycle right before the
pointer advance, which the emitter no longer emits.

540 evaluations in 6 min 54 s: 0.71 s for a timed one, 0.50 s for one rejected
for parity (9 min 27 s and 1.30 s in the first pilot).

## What became of the 540 evaluations

A speedup is against the stock kernel timed by the search itself at the shape:
264.34 µs.

| method | seed | evaluations | rejected: registers | rejected: pipeline filter | rejected: verifier | rejected: parity, small case | rejected: parity, bench scale only | rejected: no return | rejected: other | faster than baseline by 2 % or more | best, % | best pipeline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| local | 101 | 60 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 46 of 54 | 9.8 | wx_xds_pp_split |
| local | 202 | 60 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 45 of 57 | 9.7 | wx_xds_pp_split |
| local | 303 | 60 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 44 of 55 | 9.8 | wx_xds_pp_split |
| random | 101 | 60 | 0 | 0 | 0 | 0 | 20 | 0 | 0 | 33 of 40 | 9.8 | wx_xds_pp |
| random | 202 | 60 | 0 | 0 | 0 | 0 | 25 | 0 | 0 | 21 of 35 | 9.7 | wx_xds_pp |
| random | 303 | 60 | 0 | 0 | 0 | 0 | 23 | 0 | 0 | 26 of 37 | 9.7 | wx_xds_pp |
| uspex | 101 | 60 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 46 of 57 | 9.7 | wx_xds_pp_split |
| uspex | 202 | 60 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 40 of 56 | 9.7 | wx_xds_pp_split |
| uspex | 303 | 60 | 0 | 0 | 0 | 0 | 7 | 0 | 0 | 42 of 53 | 9.6 | wx_xds_pp_split |

540 evaluations, 444 timed; 96 wrong at bench scale only, none rejected for
registers, none lost to a run that did not come back.

By pipeline, over the nine runs:

| pipeline | timed | slowest | median | fastest | wrong at bench scale only |
|---|---|---|---|---|---|
| `baseline_w_pp` | 101 | -0.31 % | +0.77 % | +1.19 % | 16, 14 % of those that reached the GPU |
| `x_pp` | 96 | +5.21 % | +6.11 % | +6.70 % | 21, 18 % of those that reached the GPU |
| `wx_xds_pp` | 46 | +9.44 % | +9.65 % | +9.79 % | 24, 34 % of those that reached the GPU |
| `wx_xds_pp_split` | 201 | +9.33 % | +9.65 % | +9.82 % | 35, 15 % of those that reached the GPU |

## The nine winners

All on a `wx_xds` pipeline. The verification is `scripts/hw_candidate.py` on the
re-fitted sources (the winners as the search wrote them, with the header in two
loads; each winner's directory holds that source as `candidate_kernels.asm`):
parity at `5120x25600` on seeds 1, 101 and 202, the stress run, the shape table,
next to the stock harness in one session.

```bash
python3 scripts/split_header_load.py harness/build/search_fitted/<method>_seed<seed>_best.asm <name>.asm
python3 scripts/hw_candidate.py <name>.asm [...] --out harness/build/search_winners
```

| winner | pipeline | best µs in the search | against the search's baseline | against the stock timed in the same session, `5120x25600` 4w | `5120x25600` 1w | parity lines bit-equal to the stock's |
|---|---|---|---|---|---|---|
| `local_seed101_best` | `wx_xds_pp_split` | 238.43 | +9.80 % | 238.58 µs, -8.9 % | -14.7 % | yes, 3 seeds |
| `local_seed202_best` | `wx_xds_pp_split` | 238.78 | +9.67 % | 238.91 µs, -8.8 % | -14.5 % | yes, 3 seeds |
| `local_seed303_best` | `wx_xds_pp_split` | 238.39 | +9.81 % | 238.50 µs, -8.9 % | -14.7 % | yes, 3 seeds |
| `random_seed101_best` | `wx_xds_pp` | 238.56 | +9.75 % | 238.73 µs, -8.8 % | -14.5 % | yes, 3 seeds |
| `random_seed202_best` | `wx_xds_pp` | 238.72 | +9.69 % | 238.87 µs, -8.8 % | -14.5 % | yes, 3 seeds |
| `random_seed303_best` | `wx_xds_pp` | 238.62 | +9.73 % | 238.62 µs, -8.9 % | -14.6 % | yes, 3 seeds |
| `uspex_seed101_best` | `wx_xds_pp_split` | 238.67 | +9.71 % | 238.73 µs, -8.8 % | -14.6 % | yes, 3 seeds |
| `uspex_seed202_best` | `wx_xds_pp_split` | 238.78 | +9.67 % | 238.83 µs, -8.8 % | -14.5 % | yes, 3 seeds |
| `uspex_seed303_best` | `wx_xds_pp_split` | 238.90 | +9.62 % | 238.97 µs, -8.7 % | -14.4 % | yes, 3 seeds |

The stock in that session: 292.13 µs with the 1-warp kernel, 261.85 µs with the
4-warp one. With the kernel the engine picks, over the nine winners:
`5120x25600` -8.7 to -8.9 %, `17408x5120` -1.9 to -2.1 %, `12288x4096` -1.2 to
-1.4 %, `4096x12288` -1.3 to -1.5 %, `5120x17408` -1.4 to -1.5 %, `4096x4096`
-1.4 to -1.6 %, `5120x5120` -1.1 to -1.6 %, `2048x2048` -3.7 to -5.6 %,
`1024x3072` -0.9 to -3.0 %.

## What it says

- The order of the pipelines is fixed: `baseline_w_pp` +0.77 % at the median,
  `x_pp` +6.11 %, both `wx_xds` at +9.65 %. Every winner is on a `wx_xds`
  pipeline, at +9.6 to +9.8 % against the search's baseline, where the winners
  of the first pilot, all on `x_pp`, were at +6.1 to +6.7 %.
- The six dimensions of the genome other than the pipeline move the time within
  0.35 % on the `wx_xds` pipelines and 1.1 % on the others around the median of
  their pipeline.
- The three methods still do not separate at 60 evaluations: the medians of
  their winners are 9.73 %, 9.80 % and 9.67 %.
- The search adds little to the pipeline taken at its baseline genome: the
  winners take 8.7 to 8.9 % off the 4-warp kernel on `5120x25600` in the same
  session, the pipeline itself 8.8 % (`artifacts/stage_b_candidates/refit/`).
  On the small shapes the winners have 1 to 2 points more: `2048x2048` -3.7 to
  -5.6 % against -3.7 %.
- 18 % of the evaluations are wrong at bench scale only and pass every case up
  to `5x1024` (11 % in the first pilot); `wx_xds_pp` loses a third of the
  candidates that reach the GPU to it. None names both bench-scale cases. The
  harness rejects them before timing, at 0.50 s each.

## The 1-warp kernel in an engine cell: `10240x5120`

The same run with `--variant 1w --shape 10240 5120`, the QKV of the 32B model, a cell the engine gives to the 1-warp kernel (`1w_10240x5120/`). 540 evaluations in 4 min 47 s, 0.46 s for a timed one.

| method | seed | evaluations | rejected: registers | rejected: pipeline filter | rejected: verifier | rejected: parity, small case | rejected: parity, bench scale only | rejected: no return | rejected: other | faster than baseline by 2 % or more | best, % | best pipeline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| local | 101 | 60 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 46 of 55 | 4.0 | wx_xds_pp_split |
| local | 202 | 60 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 35 of 57 | 3.6 | wx_xds_pp |
| local | 303 | 60 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 43 of 56 | 3.7 | wx_xds_pp_split |
| random | 101 | 60 | 0 | 0 | 0 | 0 | 20 | 0 | 0 | 18 of 40 | 3.8 | wx_xds_pp_split |
| random | 202 | 60 | 0 | 0 | 0 | 0 | 25 | 0 | 0 | 11 of 35 | 3.6 | wx_xds_pp |
| random | 303 | 60 | 0 | 0 | 0 | 0 | 23 | 0 | 0 | 19 of 37 | 3.8 | wx_xds_pp |
| uspex | 101 | 60 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 22 of 56 | 3.7 | wx_xds_pp_split |
| uspex | 202 | 60 | 0 | 0 | 0 | 0 | 12 | 0 | 0 | 29 of 48 | 3.7 | wx_xds_pp |
| uspex | 303 | 60 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 36 of 55 | 3.7 | wx_xds_pp |

540 evaluations, 439 timed; 101 wrong at bench scale only, none rejected for registers, none lost to a run that did not come back. A speedup is against the stock kernel timed by the search at the shape: 101.32 µs.

| pipeline | timed | slowest | median | fastest | wrong at bench scale only |
|---|---|---|---|---|---|
| `baseline_w_pp` | 100 | -0.98 % | -0.32 % | +0.20 % | 20 |
| `x_pp` | 103 | +1.52 % | +1.78 % | +2.31 % | 24 |
| `wx_xds_pp` | 71 | +3.44 % | +3.64 % | +3.77 % | 22 |
| `wx_xds_pp_split` | 165 | +3.42 % | +3.62 % | +3.96 % | 35 |

Every winner is on a `wx_xds` pipeline, at +3.6 to +4.0 % against the search's baseline; the medians of the methods are 3.77 %, 3.65 % and 3.68 %. The nine are bit-equal to the stock on three seeds at the shape and pass 5000 chained launches; timed next to the stock in the same session (`shape_10240x5120.json` in each winner's directory), they take 3.3 to 3.6 % off the 1-warp kernel there, where the pipeline at its baseline genome takes 3.6 % (`artifacts/stage_b_candidates/refit/engine_shapes.json`). So on this cell the search adds nothing to the pipeline.

The 4-warp kernel is the faster one on this shape for the stock too, 96.49 µs against 100.58 µs, and for every winner (`stage_b_dispatch/`).

## Records

| file | how it was made | what it holds |
|---|---|---|
| `summary.json` | the search | the baseline, the winner of each run, the aggregates |
| `<method>_seed<seed>.jsonl` | the search | every evaluation: the genome, the verdict, the time |
| `<method>_seed<seed>_best.asm`, `_best.json` | the search | the winner as emitted, and its genome |
| `winners/stock/` | `hw_candidate.py` | the stock harness: parity at the shape on 3 seeds, stress |
| `winners/<method>_seed<seed>_best/` | `hw_candidate.py` | the winner: its source with the header in two 64-bit loads, the same parity and stress runs, `summary.json` with the medians of its table and of the stock's |

Table samples are not kept, the medians are in `summary.json`; the stress
records are without their table lines.

`1w_10240x5120/` has the same files for the run on the 1-warp kernel, plus `winners/<name>/shape_10240x5120.json`, the winner at the searched shape.
