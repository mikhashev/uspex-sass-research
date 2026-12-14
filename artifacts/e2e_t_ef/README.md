# End-to-end check of the candidate in the engine

The drivers are `shakedown.py` (one engine against itself on the engine's own bench) and
`crossover_t_ef.py` (the choice between the two kernels on the grid of Stage B, once more with
the kernels of the candidate). Nothing here is a registered run.

## The stock engine does not run on this host

### Default build: `shakedown_tg128/`, `shakedown_tg512/`

`shakedown.py` on the stock engine of a clean checkout of the engine at its head, built with
`make` (the default: host code with AVX2 and FMA), three models in Q4_K_M, one warm-up call and
ten runs on each, at `--bench-tg 128` and at `--bench-tg 512`.

Measured: every one of the 66 calls ended with return code -4, the process killed by signal 4,
illegal instruction, 0.74 to 1.36 s after the start of the call; each call wrote the two banner
lines to stderr and nothing else. There is no perf block and no timing of any kind in these two
folders.

Measured, by the engine's own scan of the binary (`scripts/check_isa.py --profile avx1`,
`default_build/isa_default_build_avx1.txt`): 83 instruction forms beyond AVX1, of which 13 are
AVX2 forms and 70 are in the class "FMA/F16C/AVX2/BMI or later". Measured, from `lscpu`
(`default_build/cpu.txt`): the host CPU is an Ivy Bridge part with AVX and F16C and without
AVX2 and FMA. The instruction that faulted was not traced, so which of these forms it was is
not known.

### The same source built for the SSE2 baseline: `default_build/`

Built from the same clean checkout with `make -C kernels/sm86/dense BUILD=build/sse2 SSE2=1`.

Measured: the kernel pack `kernels_sm86.o` has one sha256 in both builds; the host objects
`gpu_model.o`, `main.o`, `sampling.o` and `gguf_loader.o` differ, `nvrm.o` and
`tokenizer_gguf.o` do not (`default_build/builds_sha256.txt`). The scan against the SSE2 profile
finds 9509 instructions and none beyond SSE2 (`default_build/isa_sse2_build_sse2.txt`).

This build was started by hand on the smallest model, every call bounded by a timeout:

| Call | What happened |
|---|---|
| `--bench-pp 512 --bench-tg 128` | model loaded ("baked 271-QMD chained GPU graph"), then no further output until the process was killed after about two minutes; one core at 100 %, the GPU at 0 % utilization in the samples taken during the wait |
| `--pp-serial --bench-pp 2 --bench-tg 8` | the same, killed at 45 s |
| the same with `--kv-fp16` | the same, killed at 30 s |
| the same with `--kv-fp32` | the same, killed at 30 s |
| `make test-hello` (the engine's proof of life: one 256-thread kernel, its semaphore release, a copy engine round trip) | passes (`default_build/test_hello_sse2.log`) |

The stderr of each call is in `default_build/sse2_call_*.stderr`. GPU and driver:
`default_build/gpu.txt`. The engine's own readme names RTX 3090, 3080 Ti, A40 and RTX A6000 as
the GPUs and drivers 610.x and 595.x as the drivers it was run on.

So on this host the launch path of the engine works and the model graph does not complete,
with either prefill path and with each of the three KV cache formats. Not known: which launch
of the graph stops, and whether the cause is the GPU, the driver or something else.

## The grid of Stage B with the kernels of the candidate: `crossover/`

`crossover_t_ef.py` times the stock harness and a harness with the two kernels of the candidate
on the 90 cells of `artifacts/stage_b_dispatch/crossover.json`, in one session, and says for
three rules of choice how far behind the faster kernel each leaves each cell. The driver stops
on a dirty tree.

`crossover_first_start/` holds the log of the first start of the driver: it stopped in the
assembler, because the folder for the build had not been created. No timing was taken; the
driver was corrected and started again.

Run: 2026-12-14, 12:54:33 to 12:57:23 UTC, at `d5c98bc`, from a clean tree, `crossover_t_ef.py`
with its defaults (5 runs, 6 rounds, 32 iterations a round, seed 1): the stock harness and a
harness with the two kernels of the candidate, one after the other in one session, the two
kernels interleaved in every round. `crossover_report.py` reads the record; its output is
`crossover/report.txt`. The sweep records keep medians only.

Measured: how far behind the faster kernel of the cell each rule leaves a cell (the cell's time
under the rule against the faster kernel of the same harness; mean over the 90 cells, then the
worst cell):

| rule | stock kernels | the candidate's kernels |
|---|---|---|
| of the engine: four warps while M is at most 5120 | +6.44 % mean, +50.11 % at most | +6.80 % mean, +66.84 % at most |
| of Stage B: four warps while K is at least 4096 and M at least 1536 | +0.10 % mean, +4.66 % at most | +0.12 % mean, +3.05 % at most |

On stock this grid repeats the one of Stage B (0.1 % and 4.6 %; 6.5 % and 50 %,
`../stage_b_dispatch/README.md`), down to the worst cell of the rule of Stage B, `2560x3584`.

Measured: on the candidate's kernels the rule of Stage B leaves more than 0.5 % on 6 of the 90
cells: `512x4096` +3.05 %, `2048x5120` +2.02 %, `2560x3584` +1.63 %, `512x5120` +1.53 %,
`3072x5120` +1.11 %, `1536x3584` +0.55 %. On stock it is 4 cells, the worst `2560x3584` +4.66 %.
In four cells the faster kernel is not the same for stock and for the candidate, beyond 0.5 %
on either side: `2560x3072`, `1536x3584`, `2048x5120`, `3072x5120`; in three of them a margin of
the four-warp kernel under stock (0.94 %, 2.40 %, 4.16 %) is a margin of the one-warp kernel
under the candidate (1.36 %, 2.02 %, 1.11 %).

Measured: the candidate against stock on the cells, kernel by kernel (time of the candidate
against time of stock, same kernel, same cell). The one-warp kernel is faster on 90 of 90 cells,
by 0.64 % to 14.43 %, median 5.33 %. The four-warp kernel is faster on 81 of 90, by up to
15.23 %, median 4.40 %, and slower by more than 0.5 % on six cells, all at K = 1024 with M at
least 3072: `3072x1024` +0.56 %, `6144x1024` +0.53 %, `8192x1024` +0.61 %, `12288x1024` +0.66 %,
`16384x1024` +0.78 %, `32768x1024` +0.84 %. The rule of the engine gives the four-warp kernel to
`3072x1024`.

Hold-out, measured: the rule of Stage B was chosen on the stock kernels and on this grid. Of
the 31 shapes of the earlier sweep (`../stage_c/tstar_hardening/run_t_ef/`), 13 are not cells
of the grid. On each of the 13, in both readings of the candidate, the rule takes the faster
kernel; the narrowest margins are at K = 5120: `17408x5120` 160.29 against 159.91 us,
`26214x5120` 240.32 against 239.68 us, `7168x5120` 67.36 against 67.12 us. The table is section
4 of the report.

The cell `4096x1024` with the four-warp kernel, measured: section 5 of the report lists every
reading of it in the records of the stage. They fall into two groups whatever the kernels,
14.09 to 14.30 us (three readings) and 15.02 to 15.36 us (eight). The one-warp kernel on the
same cell stays within 0.28 us for one set of kernels.

Not done: no rule other than the two above was tried on the candidate's kernels; nothing was
timed in the engine (see above).

## What the engine launches for the three files, and what the plain Q4_K launches sum to

`plain_launches.py` reads the class of every weight from the three model files, layer by
layer, and derives the launches of a decode layer from the source of the engine
(`gpu_model.asm`, SM86 build): one launch for Q, K and V together when the three classes agree,
Q and K together and V apart when only Q and K agree; gate and up of the Q4_K class in one
launch of `k_matvec_swiglu_q4_k_q8_1`; the head in one launch through the same dispatcher. Its
output is `plain_launches.txt`. Read from the files and from the source; not seen on a GPU.

Measured, from the files: Q, K, O, gate and up are Q4_K in every layer of the three files, and
the head (the tied embeddings) is Q6_K. V and Down are of one class in every layer: Q6_K in
half of the layers, Q4_K in the other half.

| model | layers with V and Down in Q6_K | count |
|---|---|---|
| 0.6B and 1.7B, 28 layers | 0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27 | 14 of 28 |
| 4B, 36 layers | 0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31, 32, 33, 34, 35 | 18 of 36 |

Computed from this and the source: the plain Q4_K matvec, the kernel the candidate changes,
is launched per token as follows, and not for the head.

| model | a layer with V and Down in Q6_K | a layer with V and Down in Q4_K | a decode step |
|---|---|---|---|
| 0.6B | Q and K `3072x1024`; O `1024x2048` | Q, K and V `4096x1024`; O `1024x2048`; Down `1024x3072` | 70 launches: 28 of `1024x2048`; 14 each of `3072x1024`, `4096x1024`, `1024x3072` |
| 1.7B | Q and K `3072x2048`; O `2048x2048` | Q, K and V `4096x2048`; O `2048x2048`; Down `2048x6144` | 70: 28 of `2048x2048`; 14 each of `3072x2048`, `4096x2048`, `2048x6144` |
| 4B | Q and K `5120x2560`; O `2560x4096` | Q, K and V `6144x2560`; O `2560x4096`; Down `2560x9728` | 90: 36 of `2560x4096`; 18 each of `5120x2560`, `6144x2560`, `2560x9728` |

The per-model sums of `../stage_c/tstar_hardening/README.md` (QKV, O, Down and the head in
every layer, every weight taken as Q4_K) do not describe these files: the head is not a plain
launch, and Down is one in half of the layers.

Measured on these twelve shapes (`../stage_c/tstar_hardening/run_t_ef/`; the four-warp kernel's
time against the one-warp kernel's, positive meaning the one-warp kernel is faster; two
readings of the candidate where they differ):

| shape | stock | the candidate | the kernel the rule of the engine gives |
|---|---|---|---|
| `3072x1024` | +46.3 % | +56.9 % | four warps |
| `4096x1024` | +39.5 % | +63.5 %, +56.0 % | four warps |
| `1024x2048` | +17.3 % | +9.2 % | four warps |
| `1024x3072` | +10.7 % | +9.6 % | four warps |
| `3072x2048` | +5.3 % | +3.0 % | four warps |
| `4096x2048` | +5.7 % | +3.6 % | four warps |
| `2048x2048` | +7.1 % | +2.8 % | four warps |
| `2048x6144` | -5.1 % | -1.2 % | four warps |
| `5120x2560` | +9.0 % | +10.4 % | four warps |
| `6144x2560` | +8.9 % | +9.9 % | one warp |
| `2560x4096` | -6.2 % | -4.4 % | four warps |
| `2560x9728` | -25.2 % | -5.6 % | four warps |

So the rule of the engine gives the slower kernel to 8 of the 12 shapes on the candidate's
kernels, and the rule of Stage B to none of the 12, on stock and on the candidate.

Computed, the sum of these launches per token from the standalone timings of that record, in
microseconds; the plain Q4_K launches only; by the rule of the engine, then by the rule of
Stage B:

| model | stock | the candidate (two readings) | the candidate against stock | the rule of Stage B against the rule of the engine |
|---|---|---|---|---|
| 0.6B | 653.89, 508.59 | 646.13 and 632.06, 481.47 and 479.10 | -1.2 % and -3.3 % under the rule of the engine; -5.3 % and -5.8 % under the rule of Stage B | stock -22.2 %; the candidate -25.5 % and -24.2 % |
| 1.7B | 1135.14, 1090.22 | 1026.46 and 1023.74, 1005.71 and 1003.17 | -9.6 % and -9.8 %; -7.8 % and -8.0 % | stock -4.0 %; the candidate -2.0 % and -2.0 % |
| 4B | 2731.23, 2688.90 | 2600.03 and 2599.99, 2553.26 and 2552.92 | -4.8 % and -4.8 %; -5.0 % and -5.1 % | stock -1.5 %; the candidate -1.8 % and -1.8 % |

The stock sums of the first session (`../stage_c/tstar_hardening/shapes/`) are within 1.9 % of
these: 665.96 and 513.28, 1137.88 and 1094.60, 2730.89 and 2689.85. On the 0.6B the two
readings of the candidate under the rule of the engine differ because `4096x1024` with the
four-warp kernel is in the sum fourteen times.

These are sums of standalone launches. They are not the time of a decode step and they bound
nothing; what share of a decode step these launches take was not measured.

Measured, between the grid of this session and the sweep of the earlier one, on the six
shapes that both hold (`3072x1024`, `1024x2048`, `3072x2048`, `2048x2048`, `5120x2560`,
`2560x4096`): for one set of kernels the one-warp kernel moved by at most 2.1 %; the four-warp
kernel by 3.7 % to 6.0 % on `3072x2048`, `2048x2048` and `5120x2560` (the later session the
slower) and by at most 0.7 % on the other three. The candidate against stock for one kernel
repeats between the sessions within 1.4 points on these six shapes.
