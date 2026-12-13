# uspex-sass-research

Offline research workspace for USPEX-inspired evolutionary optimization of Q4_K x Q8_1 `dp4a` SASS decode kernels targeting `alesha-pro/llm.asm` (`00-engine/kernels/sm86/dense/q4k/kernels_q4k_dp4a_sm86.asm`), keeping the upstream `llm.asm` clone completely unmodified.

## Repository Layout

- `uspex-kernel-search-research.md`: Research task specification.
- `STAGE_A_FEASIBILITY.md`: Feasibility analysis, hardware/roofline characterization, search space, correctness oracle, and evaluation protocol.
- `scripts/`: Cross-platform offline verification tools and unit tests:
  - `paths.py`: OS-independent root/toolchain resolver (`LLM_ASM_DIR`, `NASM_EXE`, `NDISASM_EXE`, `NVDISASM_EXE`).
  - `inspect_kernel.py`: Assembles `dense/kernels_sm86.asm` (SM86 and SM120), extracts kernel slices, runs `nvdisasm`, `sass.py verify`, and `audit_sass.py`, and generates `artifacts/stage_a_static_audit.json`.
  - `check_fixed_latency.py` & `test_fixed_latency.py`: Fail-closed CFG fixed-latency GPR RAW checker (SM86/SM120 + `SHFL` + `TENSOR`) and unit tests.
  - `emu_dp4a.py` & `test_emu_dp4a.py`: `sass_emu.py` extension adding `IDP.4A.S8.S8`, `160 B/block` planar Q4_K + paired Q8_1 packers, FP64 oracle, `256 B` (`0xDEADBEEF`) canary verification, and SM86/SM120 parity tests.
  - `check_bench_sse2.py`: Verifies `SSE2=1` host assembly (`0` instructions beyond SSE2 across all 4 host objects via `ndisasm` + `scripts/check_isa.py`).
- `artifacts/`: Tracked baseline kernel `.bin`/`.dis` slices and static JSON audit reports (`stage_a_static_audit.json`, `stage_b_sse2_check.json`).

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
```
