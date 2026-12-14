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
