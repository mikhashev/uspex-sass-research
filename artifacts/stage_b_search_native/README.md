# Stage B: the search on the GPU through `search/` itself, every evaluation timed (RTX 3060)

The pilot of `stage_b_search_fitted/` again, with the search run straight through
`search/`: since `search/` carries the header of the two `wx_xds` pipelines in
`R14:R15` and gives the last load before the pointer advance 2 cycles at least,
both pipelines run at the engine's 48 registers as the search emits them, and no
wrapper stands between the search and the harness. The harness is the one with a
parity case at the timed shape. Same methods, seeds, budget and shapes:

```bash
python3 -m search.run_search --mode gpu --methods random,local,uspex --seeds 101,202,303 --budget 60 \
    --shape 5120 25600 --variant 4w --out-dir harness/build/search_native
python3 scripts/search_trace_stats.py harness/build/search_native --markdown   # the first table below
```

## The control run

One run of the random method first, on its own (`control_random_seed101/`): 60
evaluations, 43 s of them, all 60 timed. Nothing is rejected: not for parity at
either scale, not for registers, not by the verifier, and no run fails to come
back.

Nine minutes later the pilot runs the same run again. It is the same 60 genomes
in the same order, and the time of an evaluation repeats within 0.03 % at the
median and 0.11 % at most; the winner is the same genome, at 238.54 against
238.56 µs. What moves is the stock kernel that the search times itself: 261.41 µs
in the control, 264.33 µs in the pilot, where the stock harness reads 261.5 to
261.9 µs in the table runs of the same morning. So the same genome is +8.75 %
against the search's baseline in one and +9.75 % in the other; against the stock
timed beside it, it is -8.8 %.

## What became of the 540 evaluations

A speedup is against the stock kernel timed by the search itself at the shape:
264.33 µs. 540 evaluations in 7 min 5 s, 0.72 s for a timed one (6 min 54 s and
0.71 s in `stage_b_search_fitted/`, 444 of 540 timed).

| method | seed | evaluations | rejected: registers | rejected: pipeline filter | rejected: verifier | rejected: parity, small case | rejected: parity, bench scale only | rejected: no return | rejected: other | faster than baseline by 2 % or more | best, % | best pipeline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| local | 101 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 42 of 60 | 9.8 | wx_xds_pp |
| local | 202 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 58 of 60 | 9.8 | wx_xds_pp |
| local | 303 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 33 of 60 | 9.8 | wx_xds_pp_split |
| random | 101 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 47 of 60 | 9.8 | wx_xds_pp |
| random | 202 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 42 of 60 | 9.7 | wx_xds_pp |
| random | 303 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 45 of 60 | 9.8 | wx_xds_pp |
| uspex | 101 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 54 of 60 | 9.8 | wx_xds_pp |
| uspex | 202 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 52 of 60 | 9.8 | wx_xds_pp_split |
| uspex | 303 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 51 of 60 | 9.7 | wx_xds_pp_split |

540 evaluations, 540 timed: none wrong at any scale, none rejected, none lost to
a run that did not come back. The same nine runs in `stage_b_search_fitted/`
timed 444 and lost 96 to the bench-scale race.

By pipeline, over the nine runs:

| pipeline | timed | slowest | median | fastest |
|---|---|---|---|---|
| `baseline_w_pp` | 116 | +0.35 % | +0.85 % | +1.18 % |
| `x_pp` | 120 | +5.78 % | +6.26 % | +6.75 % |
| `wx_xds_pp` | 193 | +9.56 % | +9.71 % | +9.84 % |
| `wx_xds_pp_split` | 111 | +9.56 % | +9.69 % | +9.80 % |

## The nine winners

All on a `wx_xds` pipeline. The verification is `scripts/hw_candidate.py` on the
winners as the search wrote them: parity at `5120x25600` on seeds 1, 101 and 202,
the stress run, the shape table, next to the stock harness in one session.

```bash
python3 scripts/hw_candidate.py harness/build/search_native/*_seed*_best.asm --out harness/build/search_native_winners
python3 scripts/harden_candidate.py harness/build/search_native_winners/local_seed101_best/candidate_kernels.asm \
    --out harness/build/search_native_winners/local_seed101_best
```

| winner | pipeline | best µs in the search | against the search's baseline | against the stock timed in the same session, `5120x25600` 4w | `5120x25600` 1w | parity lines bit-equal to the stock's |
|---|---|---|---|---|---|---|
| `local_seed101_best` | `wx_xds_pp` | 238.33 | +9.84 % | 238.38 µs, -8.8 % | -14.6 % | yes, 3 seeds |
| `local_seed202_best` | `wx_xds_pp` | 238.41 | +9.81 % | 238.49 µs, -8.8 % | -14.6 % | yes, 3 seeds |
| `local_seed303_best` | `wx_xds_pp_split` | 238.44 | +9.80 % | 238.51 µs, -8.8 % | -14.6 % | yes, 3 seeds |
| `random_seed101_best` | `wx_xds_pp` | 238.56 | +9.75 % | 238.61 µs, -8.7 % | -14.5 % | yes, 3 seeds |
| `random_seed202_best` | `wx_xds_pp` | 238.60 | +9.73 % | 238.67 µs, -8.7 % | -14.5 % | yes, 3 seeds |
| `random_seed303_best` | `wx_xds_pp` | 238.54 | +9.76 % | 238.61 µs, -8.7 % | -14.5 % | yes, 3 seeds |
| `uspex_seed101_best` | `wx_xds_pp` | 238.51 | +9.77 % | 238.55 µs, -8.8 % | -14.5 % | yes, 3 seeds |
| `uspex_seed202_best` | `wx_xds_pp_split` | 238.42 | +9.80 % | 238.43 µs, -8.8 % | -14.6 % | yes, 3 seeds |
| `uspex_seed303_best` | `wx_xds_pp_split` | 238.61 | +9.73 % | 238.60 µs, -8.7 % | -14.5 % | yes, 3 seeds |

The stock in that session: 291.77 µs with the 1-warp kernel, 261.46 µs with the
4-warp one. With the kernel the engine picks, over the nine winners:
`5120x25600` -8.7 to -8.8 %, `17408x5120` -1.9 to -2.0 %, `4096x12288` -1.3 to
-1.5 %, `12288x4096` -1.2 to -1.4 %, `5120x17408` -1.4 to -1.5 %, `5120x5120`
-1.1 to -1.6 %, `4096x4096` -1.4 to -1.6 %, `1024x3072` -1.5 to -3.1 %,
`2048x2048` -4.1 to -5.7 %.

`local_seed101_best` then went through `scripts/harden_candidate.py`: the 31
shapes of the table and of the dispatch sweep on seeds 1 to 6, 186 runs and 2232
parity lines, every line equal to the stock's, and three stress runs of 50000
chained launches per kernel, all passing (`hardening.json` in its directory).

## What it says

- Nothing is lost any more. The 1140 evaluations of this directory, the 1-warp
  run below included, were all timed. Of the 1080 evaluations of the two runs of
  `stage_b_search_fitted/`, 197 were wrong at bench scale only, and every one of
  them had a load with a stall of 1 cycle right before the pointer advance.
- The winners are where they were: 238.33 to 238.61 µs in the search (238.39 to
  238.90 before), -8.7 to -8.8 % against the stock in the same session (-8.7 to
  -8.9 %). Eight of the nine name a stall of 1 cycle for the last load of their
  order, which the emitter now raises to 2. Such genomes failed at bench scale
  before; with the 2 cycles they run as fast as the ones that name 2. The cycle
  bought nothing.
- The six dimensions of the genome other than the pipeline move the time within
  0.3 % on the `wx_xds` pipelines around the median of their pipeline, and the
  three methods still do not separate at 60 evaluations: the medians of their
  winners are 9.81 %, 9.75 % and 9.77 %.
- The search still adds nothing to the pipeline taken at its baseline genome: the
  winners take 8.7 to 8.8 % off the 4-warp kernel on `5120x25600`, the pipeline
  itself 8.8 % in the same morning (`../stage_b_candidates/native/`).
- One reading in 1140 is off. Evaluation 17 of the 1-warp run below, `random`,
  seed 101, read 112.49 µs, 15 % over its neighbours, and passed parity. Timed
  again with `scripts/hw_candidate.py` and `scripts/shape_sweep.py`, that kernel
  takes 97.30 µs at the shape, as its form of `stage_b_search_fitted/` did then
  (97.63 µs) and as the winners do. A transient of that one bench run, between
  two evaluations that repeated as usual: it can cost the search a good
  candidate, and cannot make it keep a bad one.

## The 1-warp kernel in an engine cell: `10240x5120`

The same run with `--variant 1w --shape 10240 5120`, the QKV of the 32B model, a
cell the engine gives to the 1-warp kernel (`1w_10240x5120/`). 540 evaluations in
4 min 45 s, 0.46 s for a timed one. A speedup is against the stock kernel timed
by the search at the shape: 101.30 µs.

| method | seed | evaluations | rejected: registers | rejected: pipeline filter | rejected: verifier | rejected: parity, small case | rejected: parity, bench scale only | rejected: no return | rejected: other | faster than baseline by 2 % or more | best, % | best pipeline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| local | 101 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 49 of 60 | 3.9 | wx_xds_pp_split |
| local | 202 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 56 of 60 | 3.9 | wx_xds_pp |
| local | 303 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 30 of 60 | 4.0 | wx_xds_pp |
| random | 101 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 25 of 60 | 3.8 | wx_xds_pp_split |
| random | 202 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 25 of 60 | 3.7 | wx_xds_pp |
| random | 303 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 35 of 60 | 3.7 | wx_xds_pp |
| uspex | 101 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 39 of 60 | 3.9 | wx_xds_pp_split |
| uspex | 202 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 32 of 60 | 3.8 | wx_xds_pp_split |
| uspex | 303 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36 of 60 | 3.9 | wx_xds_pp_split |

540 evaluations, 540 timed, none rejected. By pipeline, over the nine runs
(`wx_xds_pp_split` without the slow reading of "What it says", its 109 others):

| pipeline | timed | slowest | median | fastest |
|---|---|---|---|---|
| `baseline_w_pp` | 128 | -0.92 % | -0.30 % | +0.40 % |
| `x_pp` | 115 | +1.46 % | +1.83 % | +2.41 % |
| `wx_xds_pp` | 187 | +3.43 % | +3.64 % | +4.00 % |
| `wx_xds_pp_split` | 110 | +3.43 % | +3.62 % | +3.93 % |

Every winner is on a `wx_xds` pipeline, at +3.7 to +4.0 % against the search's
baseline. All nine are bit-equal to the stock on three seeds at the shape and
pass 5000 chained launches. Timed next to the stock in the same session
(`shape_10240x5120.json` in each winner's directory, the stock's in
`winners/stock/`):

| winner | pipeline | best µs in the search | against the search's baseline | at the shape, `1w` | at the shape, `4w` |
|---|---|---|---|---|---|
| `local_seed101_best` | `wx_xds_pp_split` | 97.32 | +3.93 % | 96.99 µs, -3.6 % | 95.73 µs, -0.8 % |
| `local_seed202_best` | `wx_xds_pp` | 97.30 | +3.95 % | 96.99 µs, -3.6 % | 95.81 µs, -0.7 % |
| `local_seed303_best` | `wx_xds_pp` | 97.25 | +4.00 % | 96.96 µs, -3.6 % | 95.75 µs, -0.8 % |
| `random_seed101_best` | `wx_xds_pp_split` | 97.49 | +3.76 % | 97.13 µs, -3.4 % | 95.88 µs, -0.6 % |
| `random_seed202_best` | `wx_xds_pp` | 97.59 | +3.66 % | 97.20 µs, -3.4 % | 95.95 µs, -0.6 % |
| `random_seed303_best` | `wx_xds_pp` | 97.52 | +3.73 % | 97.15 µs, -3.4 % | 95.98 µs, -0.5 % |
| `uspex_seed101_best` | `wx_xds_pp_split` | 97.37 | +3.88 % | 97.02 µs, -3.6 % | 95.84 µs, -0.7 % |
| `uspex_seed202_best` | `wx_xds_pp_split` | 97.41 | +3.84 % | 97.04 µs, -3.5 % | 95.85 µs, -0.7 % |
| `uspex_seed303_best` | `wx_xds_pp` | 97.39 | +3.87 % | 97.05 µs, -3.5 % | 95.81 µs, -0.7 % |

The stock in that session, at the shape: 100.59 µs with the 1-warp kernel,
96.50 µs with the 4-warp one. The winners take 3.4 to 3.6 % off the 1-warp
kernel there, where the pipeline at its baseline genome takes 3.6 %
(`../stage_b_candidates/refit/engine_shapes.json`): on this cell the search adds
nothing to the pipeline, as before. The 4-warp kernel is the faster one on this
shape for the stock and for every winner.

`local_seed303_best` went through `scripts/harden_candidate.py` as the 4-warp
winner above did, with the same result (`hardening.json` in its directory).

## Records

| file | how it was made | what it holds |
|---|---|---|
| `summary.json` | the search | the baseline, the winner of each run, the aggregates |
| `<method>_seed<seed>.jsonl` | the search | every evaluation: the genome, the verdict, the time |
| `<method>_seed<seed>_best.asm`, `_best.json` | the search | the winner as emitted, and its genome |
| `winners/stock/` | `hw_candidate.py` | the stock harness: parity at the shape on 3 seeds, stress |
| `winners/<method>_seed<seed>_best/` | `hw_candidate.py` | the winner as the search emitted it, the same parity and stress runs, `summary.json` with the medians of its table and of the stock's; for `local_seed101_best` also `hardening.json` |
| `control_random_seed101/` | the search | the control run: its trace, its winner, its summary |

Table samples are not kept, the medians are in `summary.json`; the stress
records are without their table lines.

`1w_10240x5120/` has the same files for the run on the 1-warp kernel, plus
`winners/<name>/shape_10240x5120.json`, the winner at the searched shape,
`winners/stock/shape_10240x5120.json`, the stock at it, and `hardening.json` for
`local_seed303_best`.
