# Stage B: the search on the GPU, a pilot (RTX 3060)

`scripts/hw_search.py`, since removed, was `search/run_search.py` as it was, with
two guards in front of the GPU and nothing else changed in `search/`: a candidate
whose emitted text touches `R46` or `R47` is rejected before it is assembled,
and a harness run that does not come back rejects the candidate once the stock
harness has shown the device well. `search/` has both guards now, and the two
pipelines fit the launch as it emits them. Three methods, three seeds each, 60
evaluations a run, on `5120x25600` with the 4-warp kernel:

```bash
python3 scripts/hw_search.py --mode gpu --methods random,local,uspex --seeds 101,202,303 --budget 60 \
    --shape 5120 25600 --variant 4w --out-dir harness/build/search_pilot
python3 scripts/search_trace_stats.py harness/build/search_pilot --markdown   # the first table below
```

540 evaluations in 9 min 27 s, 1.3 s each. The records were taken with the harness
of commit `3df22fd`; the host side of the harness changed afterwards ("The harness
since"). With the two `wx_xds` pipelines runnable, the same pilot is in
`stage_b_search_fitted/`, and through `search/` itself, every evaluation timed,
in `stage_b_search_native/`.

## What became of the 540 evaluations

A speedup is against the stock kernel timed by the search itself at the shape:
264.26 µs.

| method | seed | evaluations | rejected: registers | rejected: pipeline filter | rejected: verifier | rejected: parity, small case | rejected: parity, bench scale only | rejected: no return | rejected: other | faster than baseline by 2 % or more | best, % | best pipeline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| local | 101 | 60 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 13 of 57 | 6.6 | x_pp |
| local | 202 | 60 | 1 | 0 | 0 | 0 | 4 | 0 | 0 | 43 of 55 | 6.7 | x_pp |
| local | 303 | 60 | 1 | 0 | 0 | 0 | 2 | 0 | 0 | 22 of 57 | 6.7 | x_pp |
| random | 101 | 60 | 26 | 0 | 0 | 0 | 12 | 0 | 0 | 15 of 22 | 6.4 | x_pp |
| random | 202 | 60 | 25 | 0 | 0 | 0 | 11 | 0 | 0 | 10 of 24 | 6.4 | x_pp |
| random | 303 | 60 | 35 | 0 | 0 | 0 | 7 | 0 | 0 | 7 of 18 | 6.1 | x_pp |
| uspex | 101 | 60 | 14 | 0 | 0 | 0 | 10 | 0 | 0 | 20 of 36 | 6.2 | x_pp |
| uspex | 202 | 60 | 8 | 0 | 0 | 0 | 3 | 0 | 0 | 33 of 49 | 6.3 | x_pp |
| uspex | 303 | 60 | 12 | 0 | 0 | 0 | 6 | 0 | 0 | 29 of 42 | 6.3 | x_pp |

540 evaluations, 360 timed; 122 rejected for registers, 58 wrong at bench scale
only, none wrong in a case up to `5x1024`, none lost to a run that did not come back.

By pipeline, over the nine runs:

| pipeline | timed | slowest | median | fastest | 2 % or more faster | wrong at bench scale only |
|---|---|---|---|---|---|---|
| `baseline_w_pp` | 168 | -0.61 % | +0.79 % | +1.24 % | 0 % | 29, 15 % of those that reached the GPU |
| `x_pp` | 192 | +5.05 % | +6.23 % | +6.73 % | 100 % | 29, 13 % of those that reached the GPU |
| `wx_xds_pp` | 0 | | | | | 59 rejected for registers |
| `wx_xds_pp_split` | 0 | | | | | 63 rejected for registers |

The 58 that are wrong at bench scale are all in the 4-warp kernel: 31 fail only
`128x12288`, 27 fail only `5120x17408`, none fails both.

## The nine winners

All on `x_pp`. The search timed each against its own baseline; the verification
(`scripts/hw_candidate.py`) timed each next to the stock harness in one session:
parity at `5120x25600` on seeds 1, 101 and 202, the stress run, the shape table.

```bash
python3 scripts/hw_candidate.py artifacts/stage_b_search_pilot/*_seed*_best.asm --out harness/build/search_winners
```

| winner | best µs in the search | against the search's baseline, 264.26 µs | against the stock timed in the same session, `5120x25600` 4w | `5120x25600` 1w | parity lines bit-equal to the stock's |
|---|---|---|---|---|---|
| `local_seed101_best` | 246.95 | +6.55 % | 247.36 µs, -5.5 % | -6.7 % | yes, 3 seeds |
| `local_seed202_best` | 246.60 | +6.68 % | 246.82 µs, -5.7 % | -7.1 % | yes, 3 seeds |
| `local_seed303_best` | 246.49 | +6.72 % | 246.66 µs, -5.8 % | -7.1 % | yes, 3 seeds |
| `random_seed101_best` | 247.27 | +6.43 % | 247.61 µs, -5.4 % | -6.7 % | yes, 3 seeds |
| `random_seed202_best` | 247.34 | +6.41 % | 247.58 µs, -5.4 % | -6.7 % | yes, 3 seeds |
| `random_seed303_best` | 248.10 | +6.12 % | 248.43 µs, -5.1 % | -6.2 % | yes, 3 seeds |
| `uspex_seed101_best` | 247.78 | +6.24 % | 247.96 µs, -5.3 % | -6.2 % | yes, 3 seeds |
| `uspex_seed202_best` | 247.65 | +6.29 % | 247.91 µs, -5.3 % | -6.7 % | yes, 3 seeds |
| `uspex_seed303_best` | 247.56 | +6.32 % | 247.62 µs, -5.4 % | -6.7 % | yes, 3 seeds |

The stock in that session: 292.20 µs with the 1-warp kernel, 261.82 µs with the
4-warp one. The candidates' times agree with the search's to 0.4 µs; the two
baselines differ by 0.9 %, so the percentages do. Every winner passes 5000 chained
launches on both kernels.

On the rest of the table the picture is the one `x_pp` alone gave in
`artifacts/stage_b_candidates/README.md`: with the kernel the engine picks, over
the nine winners, `5120x25600` -5.1 to -5.8 %, `17408x5120` -0.9 to -1.2 %,
`4096x12288` -0.4 to -0.5 %, `5120x17408` -0.5 to -0.7 %, `12288x4096` -0.3 to
-0.5 %, `4096x4096` -0.8 to -1.1 %, `5120x5120` -0.3 to -0.9 %, `2048x2048` -0.5
to -1.3 %, and on the smallest shape, `1024x3072`, -1.0 to +1.4 %: half of them
are slower there.

## What it says

- The pipeline is the gain. Every `x_pp` candidate timed is 5 % or more faster;
  no `baseline_w_pp` candidate is 1.3 % faster. The six other dimensions of the
  genome move the time within about 0.8 % of their pipeline's: with `x_pp` they
  span 5.05 to 6.73 %.
- At 60 evaluations a run the three methods do not separate: the medians of their
  winners are 6.41 %, 6.68 % and 6.29 %.
- A third of the evaluations give no timing. 122 (23 %) touch `R46` or `R47`: the
  static verifier of `search/` allows them, and they are every candidate on the
  two `wx_xds` pipelines, which have therefore never run on this GPU. 58 (11 %)
  are wrong at bench scale only, and pass every case up to `5x1024`.
- Neither bench-scale case covers the other: 27 candidates pass `5120x17408` and
  fail `128x12288`, 31 the other way round. A candidate that passed both had no
  check at all on the shape it was timed at. The harness closes that now.
- A candidate rejected for parity costs 60 % of a timed one, 0.78 s of 1.30 s
  with the harness of the time; one rejected for registers costs its assembly,
  47 ms, and nothing on the GPU.

## The harness since

Three changes on the host side of `harness/q81_bench.asm` after these records,
none in a timed region:

- A parity case for every shape a run is going to time, both kernels: the shape
  of `--shape`, or each of the nine table shapes in a default run. `--test-only`
  alone has none to vouch for and is as it was.
- The FP64 reference takes two rows at a time through packed SSE2 and `pmaddwd`,
  each row summed in its old order: 24 ms against 85 ms for 131M MACs, the same
  bits.
- The staging buffer for uploads is cached, as the engine's own is. Uncached, the
  copy of the weights into it ran at 274 MB/s and was three quarters of a parity
  case at bench scale; the copy is now 12 ms for 82 MB.

Checked with the earlier binaries: `--test-only` and `--test-only --shape` outputs
are identical line for line over seeds and shapes down to `1x256` and up to
`262016x256`; the table medians of a default run agree within 0.64 % (the largest
change of a median over 18 shape and kernel pairs, two runs of each binary); 840
parity lines over 30 default runs, none failed. One evaluation as the evaluator
runs it (`--seed 101 --shape 5120 25600`) takes 0.78 s against 1.35 s, with two
parity cases more; a default run, now 28 parity cases and the table, 2.0 s
against 2.9 s with ten.

## Records

| file | how it was made | what it holds |
|---|---|---|
| `summary.json` | the search | the baseline, the winner of each run, the aggregates |
| `<method>_seed<seed>.jsonl` | the search | every evaluation: the genome, the verdict, the time |
| `<method>_seed<seed>_best.asm`, `_best.json` | the search | the winner as emitted, and its genome |
| `winners/stock/` | `hw_candidate.py` | the stock harness: parity at the shape on 3 seeds, stress, 5 table runs |
| `winners/<method>_seed<seed>_best/` | `hw_candidate.py` | the winner: its source, the same parity runs, stress, `summary.json` with the medians |

The parity runs keep the ten fixed cases and the two at `5120x25600` in one file
(`parity_shape_seed<N>.jsonl`). The stress records are without their table lines,
and the candidates' table samples only as medians.
