# uspex-sass-research

Offline research workspace for USPEX-inspired evolutionary optimization of Q4_K x Q8_1 `dp4a` SASS decode kernels targeting `alesha-pro/llm.asm` (`00-engine/kernels/sm86/dense/q4k/kernels_q4k_dp4a_sm86.asm`), keeping the upstream `llm.asm` clone completely unmodified.

**Relation to USPEX.** This is an independent project. Its search is *inspired by* the evolutionary method of USPEX (Glass, Oganov & Hansen, 2006, *USPEX — Evolutionary crystal structure prediction*, Computer Physics Communications) and implemented from scratch in Python (`search/`). It is not affiliated with, endorsed by, or derived from the code of the USPEX authors or their software. Throughout this repository, `uspex` and "USPEX-style search" name **our implementation**: the results about it, including the uninformative comparison of Stage C, say nothing about the USPEX program itself.

**License.** MIT (`LICENSE`). Parts derived from or built from [`llm.asm`](https://github.com/alesha-pro/llm.asm) remain under its MIT License; see `NOTICE.md`.

## Repository Layout

- `uspex-kernel-search-research.md`: Research task specification.
- `STAGE_A_FEASIBILITY.md`: Feasibility analysis, hardware/roofline characterization, search space, correctness oracle, and evaluation protocol.
- `scripts/`: Cross-platform offline verification tools and unit tests:
  - `paths.py`: OS-independent root/toolchain resolver (`LLM_ASM_DIR`, `NASM_EXE`, `NDISASM_EXE`, `NVDISASM_EXE`).
  - `inspect_kernel.py`: Assembles `dense/kernels_sm86.asm` (SM86 and SM120), extracts kernel slices, runs `nvdisasm`, `sass.py verify`, and `audit_sass.py`, and generates `artifacts/stage_a_static_audit.json`.
  - `check_fixed_latency.py` & `test_fixed_latency.py`: Fail-closed CFG fixed-latency GPR RAW + scoreboard wait-before-read checkers (SM86/SM120 + `SHFL` + `TENSOR`) and unit tests.
  - `emu_dp4a.py` & `test_emu_dp4a.py`: `sass_emu.py` extension adding `IDP.4A.S8.S8`, `160 B/block` planar Q4_K + paired Q8_1 packers, FP64 oracle, `256 B` (`0xDEADBEEF`) canary verification, negative control (`PRMT`), and SM86/SM120 parity tests.
  - `check_bench_sse2.py`: Verifies `SSE2=1` host assembly (`0` instructions beyond SSE2 across all 4 host objects via `ndisasm` + `scripts/check_isa.py`).
  - `check_harness_sse2.py`: Offline NASM assembly, `ndisasm` SSE2 gate, and ELF64 symbol-resolution check across all 6 objects for `harness/q81_bench.asm` and `harness/q81_checker_test.asm` (SM86 and SM120).
  - `test_bench_checker.py`: Linux x86-64 only. Links `q81_bench.o` with `harness/q81_checker_test.asm` and runs the harness's host-side parity checker on the CPU, asserting the verdict and the `reason` of seven cases (no GPU).
  - `test_kernels_set.py`: Assembles `dense/kernels_sm86.asm` and `harness/kernels_q81_set.asm` (SM86 and SM120) and requires the latter's image to be a 256-byte aligned block of the former, met once, with both kernels at the same offsets (needs nasm, no GPU).
  - `bench_stats.py`: Medians, bandwidth, A/A noise and run-to-run drift of `bench` records.
  - `bench_sweeps.py`: Linux GPU host. Sweeps `--iters`, `--l2-mb` and small `--shape`s and writes the medians as JSON: the fixed cost of a launch chain, the L2 bracket, and the per-launch turnaround.
  - `shape_sweep.py`: Linux GPU host. Times both kernels on a list of shapes and shows what the engine's choice between them (`4w` while `M <= 5120`) costs on each.
  - `reg_probe.py`: Linux GPU host. Adds one instruction that reads, or writes, a given register to both kernels of an emitted candidate and runs the parity under each count of registers per thread the launch asks for: on SM86 the last two registers of the count are not the kernel's.
  - `hw_pipelines.py`: Linux GPU host. Runs each pipeline mode of `search/` on the GPU with the rest of the genome at the baseline, next to the stock harness in the same session: whether it returns, passes parity and stress, and what it costs per shape. `--regs N` sets the count of registers per thread of the launch for both.
  - `search_trace_stats.py`: Reads the traces of a search run and counts what became of its evaluations: timed, rejected for registers, by the pipeline filter or the verifier, wrong in a small case or only at bench scale, or lost to a run that did not come back; per run and in all, next to the winner of each run.
  - `hw_candidate.py`: Linux GPU host. Emitted candidates end to end next to the stock harness in one session: parity at a shape on several seeds, compared line for line with the stock's, the stress run, and the shape table; `--regs N` as for `hw_pipelines.py`.
  - `split_header_load.py`: Rewrites an emitted `wx_xds` candidate of the form `search/` no longer emits, with its header in one 128-bit load into `R44:R47`, so that the header comes in as two 64-bit loads instead: the kernel then runs under the engine's launch of 48 registers, with the same bits. Kept for the records of `stage_b_candidates/refit/`.
  - `harden_candidate.py`: Linux GPU host. A candidate over the shapes of the harness table and of `stage_b_dispatch/` on several seeds, both kernels, next to the stock harness: every line of its output but `init` must be equal to the stock's; then long stress runs.
  - `gpu_telemetry.py`: Linux GPU host. The state of the GPU around each call of the harness: SM and memory clock, temperature, power, performance state and throttle reasons, read before and after the call through NVML, the driver's library, where that says what `nvidia-smi` says, else through `nvidia-smi`; one source for a whole run, named in its summary. Written with the timing; it never excludes, repeats or weighs one. sysfs is not a source: the open kernel module has no hwmon for the card, and the proprietary one has no clocks there.
  - `stage_c_phase0.py`: Linux GPU host. Phase 0 of `PREREG_STAGE_C.md`: `--test-only`, a check that stock is the upstream kernel (the two kernel images of the baseline genome byte for byte those of the upstream set), the A/A floor of 5 pairs of runs of 4 rounds, the exhaustive scan of the 864 macro combinations with stock timed after every 24, the re-timing of the 10 fastest, the default combination and stock, `E`, and gates A and B; the output states which gate decided. Every block of timings, the A/A floor, the scan and every re-timing pass, opens with one call of stock, recorded and in no median: the first call after the GPU has idled is slower than the rest. Around every call of the harness the GPU is read (`gpu_telemetry.py`), and the summary describes the readings. Stock is the baseline genome of the search, timed through the evaluator of `search/` like every candidate. `--mode mock` runs all of it on the analytical backend of `search/`, `--shakedown` on the GPU with the default combination and stock only. On the GPU the script takes the registered settings and refuses unless `PREREG_STAGE_C.md` is `FROZEN` at the recorded commit and the tree is clean.
  - `stage_c_confirm.py`: Linux GPU host. The confirmation pass: stock, `T_ref`, `T*` and every distinct winner binary of Phase 1 in 5 passes, each in a fresh shuffled order and opened by one call of stock; each winner's parity at the shape on data seeds 101, 202, 303, its lines compared with the stock's; 5000 chained launches on the best confirmed winner; the GPU read around every call. A winner that fails parity takes the `T_ref` of the same pass as the endpoint of each of its runs, and the runs stay in the sample.
  - `stage_c_analyze.py`: The verdict from the raw files: Phase 0 recomputed and compared with its summary, the exact one-sided Mann-Whitney, the rule of section 5 quoted verbatim, the secondary readouts and the kernel goal. Fewer than 8 runs with an endpoint in a compared method is `UNINFORMATIVE`. A run that is not registered is read as exploratory and exits with 2.
  - `test_stage_c.py`: The Stage C scripts against known answers, no GPU: the gates at their boundaries, the orders, the exact test with and without ties, the stock check, the endpoint rule, the call of stock that opens every block, what keeps a run registered, a reading of the GPU parsed and one refused, the refusals that leave no folder, a mock Phase 0, and an analysis that stops at a tampered file.
- `harness/`: Standalone zero-libc Stage B Linux benchmark/parity harness (`q81_bench.asm` + `Makefile`) linking the upstream SASS set, `nvrm.o`, `syscalls.o`, and `math.o` with `SSE2=1`: `160 B/blk` planar Q4_K, rotating L2-bypass buffers, `N=10` bit-exact repeat checks, ABBA rounds, and `--stress N` chained launch mode. The ten parity cases cover both kernels from `4x256` to bench scale and all-zero input, and a run that is going to time a shape gets a parity case at that shape for both kernels (the shape of `--shape`, or each table shape in a default run), because candidates of the search pass one bench-scale case and fail the other; each `parity` line names the check that failed in `reason` (`ok`, `canary`, `nan_inf`, `nonzero`, `tolerance`). The FP64 reference takes two rows at a time in packed SSE2, each row in its old order, and the staging buffer for uploads is cached; neither is in a timed region. `--seed <u64>` fixes the data (the `init` line echoes it), `--shape M K` times one shape instead of the table, `--regs N` sets the count of registers per thread the launch asks for (48 as the engine does; the `init` line echoes any other), a failed test means no timing and exit 1, and a stray argument or an option without its value stops the run with exit 2. `KERNELS_ASM=<file>` builds against a candidate SASS file instead of the whole upstream set; `kernels_q81_set.asm` is the upstream two kernels alone, 0.2 s to assemble against 1.4 s. `q81_checker_test.asm` is the host-only checker driver.
- `artifacts/`: Tracked baseline kernel `.bin`/`.dis` slices and static JSON audit reports (`stage_a_static_audit.json`, `stage_b_sse2_check.json`, `stage_b_harness_check.json`), and `stage_b_host_b/`: the raw NDJSON of the Stage B checks and sweeps on host B (RTX 3060) with its environment record; `stage_b_dispatch/`: what the engine's choice between the two kernels costs on the shapes it reaches for Qwen3. `stage_b_candidates/`: the pipelines of the search space on hardware, and `native/` in it: the two `wx_xds` pipelines as `search/` emits them now, at the engine's launch, hardened over every shape the engine reaches. `stage_b_search_pilot/`: the search on the GPU, three methods, three seeds and 60 evaluations a run on `5120x25600`: every evaluation, the winners, and their verification. `stage_b_search_fitted/`: the same with the two `wx_xds` pipelines runnable, every winner on one of them, and a run on the 1-warp kernel in `10240x5120`. `stage_b_search_native/`: the same straight through `search/`, every evaluation timed, with a control run. `stage_c/`: the outputs of Stage C as `PREREG_STAGE_C.md` registers it, each run in a folder named for its phase and never for what it found.

## Prerequisites

- Sibling checkout of `llm.asm` (or set environment variable `LLM_ASM_DIR=/path/to/llm.asm`).
- Python 3.10+ with `numpy`.
- `nasm` and `ndisasm` (`NASM_EXE` / `NDISASM_EXE` if not on `PATH`).
- CUDA `nvdisasm` (`NVDISASM_EXE` or `CUDA_PATH` if regenerating `.dis` slices via `inspect_kernel.py`).

## Exact Reproduction Commands

```bash
# Run all offline unit tests (fixed-latency RAW checker + SM86/SM120 dp4a emulator parity)
python -m unittest discover -s scripts -v

# Regenerate static audit JSON and baseline kernel .bin/.dis slices
python scripts/inspect_kernel.py

# Run offline SSE2/VEX host ISA audit for test_q4k_bench
python scripts/check_bench_sse2.py

# Run offline SM86 + SM120 assembly, SSE2, and ELF64 link check for standalone harness
python scripts/check_harness_sse2.py

# Build and run parity-only self-check on a Linux GPU host
make -C harness SSE2=1 test

# Build against the two upstream kernels alone, then against a candidate file (BUILD_DIR is relative to harness/)
make -C harness SSE2=1 KERNELS_ASM=$PWD/harness/kernels_q81_set.asm BUILD_DIR=build/minimal
make -C harness SSE2=1 KERNELS_ASM=$PWD/path/to/candidate.asm BUILD_DIR=build/candidate

# Time one shape with fixed data: the ten parity cases and two at that shape, then both kernels; exit 1 and no timing if a case fails
./harness/build/q81_bench --shape 17408 5120 --seed 1 --rounds 6

# Summaries behind artifacts/stage_b_host_b
python scripts/bench_stats.py artifacts/stage_b_host_b/step5_bench_run*.jsonl
python scripts/bench_sweeps.py harness/build/q81_bench sweeps.json
python scripts/shape_sweep.py harness/build/q81_bench --shapes 4096x4096,6144x4096,10240x5120
python scripts/hw_pipelines.py            # needs the search module: imports search.emitter and search.genome
# the search itself on the GPU: every pipeline runs at the engine's launch of 48 registers, and a run that does not come back rejects its candidate
python3 -m search.run_search --mode gpu --methods random,local,uspex --seeds 101,202,303 --budget 60 --shape 5120 25600 --variant 4w --out-dir harness/build/search_pilot
python3 -m search.run_search --mode gpu --methods random --seeds 101 --budget 60 --shape 5120 25600 --variant 4w --pipelines wx_xds_pp,wx_xds_pp_split --out-dir harness/build/search_wx
python scripts/search_trace_stats.py harness/build/search_pilot --markdown
python scripts/hw_candidate.py harness/build/search_pilot/*_seed*_best.asm --out harness/build/search_winners
python scripts/reg_probe.py artifacts/stage_b_candidates/x_pp/candidate_kernels.asm --probe 45,46,47 --counts 48,56
# the two wx_xds pipelines with R44:R47, as search/ emitted them at first, under a launch of 56 registers (sources: the pipeline directories, copied under the pipeline's name)
python scripts/hw_candidate.py <x_pp.asm> <wx_xds_pp.asm> <wx_xds_pp_split.asm> --regs 56 --out harness/build/rc56
# the same two with the header brought in as two 64-bit loads
python scripts/split_header_load.py artifacts/stage_b_candidates/wx_xds_pp/candidate_kernels.asm wx_xds_pp_refit.asm
python scripts/hw_candidate.py wx_xds_pp_refit.asm --out harness/build/refit
# the same candidate over every shape the engine reaches, on six seeds, then 50000 chained launches three times
python scripts/harden_candidate.py wx_xds_pp_refit.asm --out harness/build/refit/wx_xds_pp_refit
# the two as search/ emits them now, at the engine's 48, in one session with the stock harness; then one of them hardened
python scripts/hw_pipelines.py --out harness/build/native
python scripts/harden_candidate.py harness/build/native/wx_xds_pp/candidate_kernels.asm --out harness/build/native/wx_xds_pp

# Stage C, in this order, each after the one before passed; a GPU run takes the registered settings only.
# Before the freeze, once, by the owner's word: the GPU path of Phase 0 on the default combination and stock only
python scripts/stage_c_phase0.py --shakedown --require-clean --out-dir artifacts/stage_c/shakedown
python scripts/stage_c_phase0.py --require-clean --out-dir artifacts/stage_c/phase0
python3 -m search.run_search --mode gpu --methods random,local,uspex --seeds 101,202,303,404,505,606,707,808,909,1010 \
    --budget 300 --pipelines wx_xds_pp,wx_xds_pp_split --require-clean --out-dir artifacts/stage_c/phase1
python scripts/stage_c_confirm.py --phase0 artifacts/stage_c/phase0 --phase1 artifacts/stage_c/phase1 --out-dir artifacts/stage_c/confirmation
python scripts/stage_c_analyze.py --phase0 artifacts/stage_c/phase0 --phase1 artifacts/stage_c/phase1 \
    --confirm artifacts/stage_c/confirmation --out artifacts/stage_c/analysis.md --curves artifacts/stage_c/best_so_far.csv
# without a GPU: Phase 0 on the analytical backend of search/, never a registered result
python scripts/stage_c_phase0.py --mode mock --out-dir harness/build/stage_c_mock
python scripts/stage_c_analyze.py --phase0 harness/build/stage_c_mock --allow-unregistered
```
