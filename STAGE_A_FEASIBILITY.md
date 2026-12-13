# Stage A Feasibility Note (v3): USPEX-Inspired Evolutionary Kernel Optimization for `llm.asm`

- **Task specification:** [uspex-kernel-search-research.md](uspex-kernel-search-research.md)
- **Target repository:** `https://github.com/alesha-pro/llm.asm`
- **Baseline commit:** `b7b1cfe` (`main...origin/main`, unmodified working tree; `git status --short` empty)
- **Date:** 2026-12-13 (incorporating peer review round and project scope decisions, 2026-12-13)

---

## 1. Repository Discovery & Upstream Constraints (§1)

### 1.1 Baseline & Policy (`OBSERVED`)
- `HEAD` is `b7b1cfe` (`shared/net: add standalone network test boot image (make nettest) (#264)`), directly above `bf0e920` (`00-engine/qwen35-moe: SM120 decode kernels (D2-D8) and verification harnesses (#263)`).
- No `AGENTS.md` exists in the repository; contribution rules live in `CONTRIBUTING.md`:
  - **One PR = One focused feature, bug fix, or hardware slice.** No bundled PRs and no parallel research tracks in `main`.
  - **Zero runtime bloat:** Core binaries in `00-engine` must have zero dynamic libraries (`readelf -d` empty), zero `libc`, zero `libcuda.so`, and zero `nvcc`/`ptxas` at build or run time.
  - **Zero regressions on untouched targets:** SM120 additions must leave SM86 binaries untouched / byte-identical where required (`PORTING_SM120.md`).
  - **Hard verification:** Static ELF/SASS verification (`audit_sass.py`, `sass.py verify`, `nvdisasm`) plus reproducible parity and hardware benchmarks.

### 1.2 Open PR Overlap Check (`OBSERVED`)
Checked open pull requests on `alesha-pro/llm.asm`:
- `#262`: `00-engine/qwen35-moe: SM120 prefill kernels (P20-P23) and verification suite` — targets `qwen35-moe` prefill.
- `#261`: `00-engine/baremetal: GB202 M2 compute/copy channels...`
- `#267`: `docs(sm86): document indexed Q4_K/Q6_K scoreboard audit plan` — docs-only draft for indexed kernels.
- `#273`, `#272`, `#265`, `#168`: SM70, SM37, AMD RDNA2/Polaris backends.
- **Conclusion:** Zero overlap with `00-engine/kernels/sm86/dense/q4k/` `dp4a` decode kernels or `gpu_model.asm` dispatch.

### 1.3 Existing Optimizer & Reusable Machinery (`OBSERVED`)
- **`07-spec-sass/`:** Existing dual-GPU SM86 `.cubin` optimizer (`q4k_gemm_sm86.cu` compiled with `nvcc`) using 4 binary mutators (`M1` control words, `M2` 6-scoreboard barriers, `M3` DAG scheduling, `M4` BB-local `R % 4` swizzling) + 24-feature Potts/Ising ridge surrogate + 2,048-replica PT-MCMC. On RTX 3090 (`07-spec-sass/README.md:100-104`), it reports `+24.48%..+25.08%` vs conservative hand-scheduled SASS, `+14.75%..+15.24%` vs `ptxas -O1`, and `+1.76%..+2.30%` vs `nvcc 12.8 -O3` (`+0.48%..+0.65%` end-to-end; PT-MCMC adds `~0.2–0.5%` on top of structured calibration presets).
  - **Why not build directly on `07-spec-sass/`:** It depends on `nvcc`/`libspec_sass.so`/CUDA Driver `.cubin` (prohibited in `00-engine` by `CONTRIBUTING.md`) and hardcodes SM86 latency assumptions (`PORTING_SM120.md:350`).
- **Reusable in-tree verification & emulation machinery:**
  - `00-engine/kernels/sm86/dense/audit_sass.py` (XU collisions, late reads, SM120 13-cycle guard distance, stall/yield encoding check at lines `409–411`),
  - `00-engine/kernels/sm86/dense/sass_sm86.inc` (pure-NASM SM86/SM120 encoder, `PAD120`, `RB120`/`WB120`, `S_MOV_C0` at `:370-375`),
  - `00-engine/kernels/sm86/qwen35-moe/tests/sass_emu.py` (CPU SASS instruction emulator),
  - `00-engine/kernels/sm86/quant-lab/tile_oracle.py` (`120–198`, documenting `IDP.4A.S8.S8` packing/accumulation semantics),
  - `07-spec-sass/spec_sass/sass_mutator.py` (`8, 74, 88, 91-98, 150-183, 598-605`, documenting `ControlWord.reuse` encoding and SM86 silicon pipe latencies),
  - `scripts/check_isa.py` and `shared/sse2_compat.inc` (pure-SSE2 ISA gate and compatibility macros for pre-AVX2 CPUs),
  - `00-engine/kernels/sm86/dense/q4k/test_q4k_bench.asm` (`126–128`, `1155–1166` tolerance helpers & harness patterns).

---

## 2. Target Selection: `00-engine` Dense Q4_K `dp4a` Decode (`OBSERVED`)

Per project scope decisions (2026-12-13), we pin **ONE source copy** and **ONE production kernel pair**:

- **Pinned source file:** `00-engine/kernels/sm86/dense/q4k/kernels_q4k_dp4a_sm86.asm` (`50,689 B`).
  - *Three-copy clarification (`OBSERVED`):* Three distinct `kernels_q4k_dp4a_sm86.asm` copies exist in `llm.asm` (`dense/q4k/` is wired into production `dense/gpu_model.asm`, whereas `multi-arch` is listed in `UNPORTED_BINS` on GB20x). All Stage A/B work pins `dense/q4k/kernels_q4k_dp4a_sm86.asm` exclusively.
- **Primary kernel:** `k_matvec_q4_k_q8_1_4w` (`kernels_q4k_dp4a_sm86.asm:457-540`, 4-warp/row, `grid=(M,1,1)`, `block=128`, `regs=48`, `shmem=0x400`).
- **Companion kernel & dispatch boundary:** `k_matvec_q4_k_q8_1` (`kernels_q4k_dp4a_sm86.asm:385-450`, 1-warp/4-rows, `grid=((M+3)/4,1,1)`) and the production dispatch check `cmp r15d, 5120 / ja .q4k_1w` in `00-engine/kernels/sm86/dense/gpu_model.asm:960-973`.

### 2.1 Why This Target Is Scientifically & Engineering-Wise Strong (`OBSERVED`)
1. **Production decode hot path & standalone Stage B linkage:** `gpu_model.asm:960-973` dispatches `_q8_1_4w` / `_q8_1` from `dense/kernels_sm86.asm:1988`. By contrast, `dense/q4k/Makefile` builds `kernels_q4k_sm86.o` without `kernels_q4k_dp4a_sm86.asm`, and `test_q4k_bench.asm:56-70` links only the FP32-activation `k_matvec_q4_k*` kernels (no `_q8_1` externs). Stage B therefore uses a **standalone harness (`harness/q81_bench.asm`)** linking `dense/kernels_sm86.o + nvrm.o + math.o + syscalls.o` so `llm.asm` remains untouched.
2. **Untuned SM120 schedule:** `PORTING_SM120.md:236` states *"the schedules are SM86 schedules with only the pads they need to be correct"*.
3. **Dispatch archaeology (`03f76a0` vs `991a121`, `OBSERVED`):** Commit `03f76a0` (`2026-12-01 11:20:54 +0300`) predated `991a121` (`2026-12-01 22:08:21 +0300`), which rewrote `dp4a` and deliberately removed the older `K < 25600` check in `dense/gpu_model.asm`. Measuring `_q8_1` across `M_split` establishes the clean dispatch baseline before any schedule search.
4. **`cbuf0` ABI separation (`OBSERVED`):** `00-engine` reads kernel arguments from `c[0x0][0x160..0x18c]` (`q4k/ABI.md:20`, `gpu_model.asm:945-1035`), whereas `ptxas -arch=sm_120` uses `c[0x0][0x380]`. All GPU benchmarking must run natively via `00-engine`'s QMD path on Linux `/dev/nvidia*` (no `.cubin` launcher bridge).

### 2.2 Offline Static Profile (`OBSERVED`, `scripts/inspect_kernel.py` + `artifacts/stage_a_static_audit.json`)

Assembled `00-engine/kernels/sm86/dense/kernels_sm86.asm` with **NASM 3.02** (`-Werror -f elf64 -DSSE2=0`, SM86 and `-DSASS_SM120`), parsed ELF64 `.rodata` + `STB_GLOBAL` symbols in Python, and verified with CUDA 13.3 `nvdisasm`, `sass.py verify`, and `dense/audit_sass.py`:

| Metric | `k_matvec_q4_k_q8_1_4w` (SM86) | `k_matvec_q4_k_q8_1_4w` (SM120) | `k_matvec_q4_k_q8_1` (SM86) | `k_matvec_q4_k_q8_1` (SM120) |
|---|---:|---:|---:|---:|
| Instruction slots / bytes | `176` / `2816 B` | `176` / `2816 B` | `160` / `2560 B` | `160` / `2560 B` |
| `nvdisasm -raw` exit code | `0` | `0` | `0` | `0` |
| Static `stall` sum / mean | `517` / `2.9375` | `552` / `3.1364` | `430` / `2.6875` | `464` / `2.9000` |
| Slots with `stall > 1` | `80` | `101` | `67` | `86` |
| `yield=1` / `wait != 0` slots | `31` / `17` | `20` / `35` | `30` / `-` | `18` / `-` |
| `.reuse != 0` count | **`0`** | **`0`** | **`0`** | **`0`** |
| `LDC` / `NOP` count | `0` / `22` | `11` / `22` | `0` / `23` | `12` / `23` |
| Max named GPR in `.dis` | `R43` | `R43` (`+2` QMD = `45`+) | `-` | `-` |
| `audit_sass` XU collisions | `0` | `0` | `0` | `0` |
| `audit_sass --sm120` late reads / guards `<13` | n/a | `0` / `0` (`6` at `13`) | n/a | `0` / `0` (`5` at `13`) |
| `sass.py verify` (SM86) | `0` err, `3` warn, `4` notes | n/a | `0` err, `4` warn, `4` notes | n/a |

- **Full `.rodata` pack audit:** SM86 (`62` kernels, `16,048` slots, `256,768 B`, `0` XU collisions); SM120 (`65` kernels, `20,800` slots, `332,800 B`, `0` XU collisions, `0` late reads, `0` guards `< 13`, matching `PORTING_SM120.md:214`).
- **Observed optimization headroom & emitter requirements:**
  1. **`.reuse` bits (`ControlWord.reuse`, `0` set in baseline):** `07-spec-sass/spec_sass/sass_mutator.py:8,74,88,91-98,598-605` encodes `ControlWord.reuse` (`bits [20:17]`, i.e., `hi[61:58]`) and cross-verifies it against `00-engine/tools/sass-toolchain/codec.py`. Stock `00-engine` NASM macros do not expose `.reuse` hints (so baseline `reuse = 0`), making `.reuse` synthesis a real optimization axis requiring emitter/macro control-word encoding (not raw binary patching), particularly at the 4 same-bank sites (`[2, 36, 40]`, `[29, 39, 41]`).
  2. **`LDC` + `NOP` scoreboard waits:** Per `00-engine/kernels/sm86/dense/sass_sm86.inc:370-375`, SM120 `S_MOV_C0` expands to `LDC` on scoreboard 5 followed by a `NOP` waiting on scoreboard 5 so callers keep fixed-latency semantics (`11` pairs in `_4w`: 8 in prologue, 3 in epilogue). Any `LDC` hoisting must preserve scoreboard waits.
  3. **Targeted emulator coverage (`k_matvec_q4_k_q8_1_4w`):** Within `k_matvec_q4_k_q8_1_4w` (`22` total opcode families, `4` control-flow families `NOP/BRA/EXIT/BAR`), **`17/18`** computational opcode families were already implemented in `qwen35-moe/tests/sass_emu.py`, leaving only **`IDP`** (`IDP.4A.S8.S8`, `4` slots) missing; this `op_IDP` extension is now implemented and tested in `scripts/emu_dp4a.py` (§6). *(This 17/18 figure scopes strictly to `k_matvec_q4_k_q8_1_4w`, not global `llm.asm` opcode coverage.)*

> **Adaptation note (`OBSERVED`):** Scripts use pure-Python ELF64 parsing for offline inspection on any OS. Before any upstream PR, Linux CI checks (`make -C 00-engine verify-static verify-sass`) remain mandatory.

---

## 3. Target Hardware, `SSE2=1` Audit & Planar Roofline (§1, §5)

### 3.1 Target Hardware & Offline `SSE2=1` Host Audit (`OBSERVED`)

- **Host B — Primary Stage B/C Target (Dedicated SM86 Linux box, project decision 2026-12-13):**
  - **Host CPU/RAM:** Intel `i5-3570K` (Ivy Bridge, AVX1-only — **no AVX2, no FMA**, `32 GB` DDR3), PCIe x8 link. Because host CPU AVX1 decode load reaches ~95% and lacks FMA, **all FP64 reference validation must run outside the timed `DEPENDENT_QMD0` GPU window**.
  - **GPU:** `NVIDIA RTX 3060 12 GB LHR` (`GA106-302`, **SM86**, `10de:2504`, `28` SMs, `3,584` CUDA cores, 192-bit GDDR6, **360 GB/s** peak spec, `3 MiB` L2 cache, 170 W). Marked `PRODUCTION (verified bare-metal ...)` in `00-engine/targets/nvidia-ga10x.mk:4`; Linux `/dev/nvidia*` bring-up on `10de:2504` is unverified upstream and is the first Phase 1 risk. Benchmarks must start from a **cold power-off boot at stock clocks**.
  - **`SSE2=1` host ISA audit (`OBSERVED`, `scripts/check_bench_sse2.py` → `artifacts/stage_b_sse2_check.json`):** `dense/Makefile` supports `SSE2=1` for pre-AVX2 CPUs / `qemu-user`, whereas `dense/q4k/Makefile` omits `-DSSE2=...` and `test_q4k_bench.asm` emits AVX/VEX instructions unless compiled cleanly under SSE2:
    - **Positive control (`stock test_q4k_bench.asm`, `-DSSE2=0`):** `3,110` instructions, **`186` beyond SSE2** (`vmulsd`, `vaddsd`, `vcvttsd2si`, `vcvtsd2ss`, `vmovd`, etc.).
    - **With `-DSSE2=1` + 4 missing macros (`vmaxsd`, `vsqrtsd`, `vcvtss2si`, `vandpd`) in `shared/sse2_compat.inc` + 1-site rewrite at `test_q4k_bench.asm:1795` (`vsubsd xmm0, xmm1, xmm0` -> `vsubsd xmm1, xmm1, xmm0 ; vmovsd xmm0, xmm1`, avoiding upstream `__V3N` error on `d==b!=a`):**
      - `test_q4k_bench_sse2`: `3,116` instructions, **`0` beyond SSE2**;
      - `nvrm_sse2`: `1,359` instructions, **`0` beyond SSE2**;
      - `syscalls_sse2`: `253` instructions, **`0` beyond SSE2**;
      - `math_sse2`: `783` instructions, **`0` beyond SSE2**.
    - All new harness code (`harness/q81_bench.asm`) must similarly compile cleanly with `-DSSE2=1` and pass `scripts/check_isa.py --profile sse2`.
- **Host A — Secondary Optional SM120 Validation Window:**
  - **GPU:** `NVIDIA RTX PRO 4500 Blackwell` (`GB203GL`, **SM120**, `10de:2c31`, `82` SMs, `32,623 MiB` GDDR7 ECC, **896 GB/s** peak spec, **823.0 GB/s** measured read bandwidth, 200 W cap). `10de:2c31` is unverified in `00-engine` (`nvidia-gb20x.mk` only documents RTX 5090 `10de:2b85`), so any Host A live-USB window must start with a 10-minute `nvrm` bring-up test (`nvrm.asm:102-104`).

### 3.2 Weight Layout Clarification (`160 B/blk` vs `144 B/blk`) & Roofline (`OBSERVED` + `INFERRED`)

- **`dp4a` `160 B/block` planar device layout (`OBSERVED`):** `00-engine/kernels/sm86/dense/gguf_loader.asm:107,1051-1099` (`pack_q4k_row`) and `test_fusion.asm:75` (`Q4K_ROW_PER_BLK 160`) pack Q4_K weights into a **`160 B/block`** planar layout (`128 B` `qs` + `32 B` header groups), whereas `multi-arch/gguf_loader.asm:118` uses `144 B/block`. `gpu_model.asm` passes `row_stride = (K / 256) * 160` to `k_matvec_q4_k_q8_1*` (`S_MOV_C0 R4, 0x180`).
- **FP32 baseline comparison caveat (`OBSERVED`):** Published RTX 3090 FP32 `k_matvec_q4_k` results in `q4k/README.md:103-114` use **`144 B/block`** (`test_q4k_bench.asm:78`, `+11.1%` difference vs `160 B/block`). Whenever `% of roofline` is reported, the **`160 B/block` (`dp4a` planar)** byte basis must be stated explicitly alongside raw `144 B/block` figures if compared across kernels.

Minimum device bytes per call (`160 B/block` planar basis) = `M * (K // 256) * 160 + K + (K // 32) * 8 + M * 4`:

| Shape (`M x K`) | Model Role | Bytes (MiB, `160 B/blk`) | `grid_1w` / `grid_4w` | Min µs @ `823 GB/s` (SM120 meas) | Min µs @ `896 GB/s` (SM120 spec) | Min µs @ `360 GB/s` (SM86 spec) |
|---|---|---:|---:|---:|---:|---:|
| `4096 x 4096` | Qwen3-8B Q/O | 10.02 | 1024 / 4096 | 12.77 | 11.73 | 29.19 |
| `12288 x 4096` | Qwen3-8B Gate/Up | 30.05 | 3072 / 12288 | 38.29 | 35.17 | 87.53 |
| `4096 x 12288` | Qwen3-8B Down | 30.03 | 1024 / 4096 | 38.26 | 35.14 | 87.47 |
| `5120 x 5120` | Qwen3-14B/32B Q/O | 15.65 | 1280 / 5120 | 19.94 | 18.32 | 45.59 |
| `17408 x 5120` | Qwen3-14B Gate/Up | 53.20 | 4352 / 17408 | 67.78 | 62.26 | 154.95 |
| `5120 x 17408` | Qwen3-14B Down | 53.17 | 1280 / 5120 | 67.74 | 62.22 | 154.86 |
| `5120 x 25600` | Qwen3-32B Down | 78.18 | 1280 / 5120 | 99.60 | 91.49 | 227.70 |
| `1024 x 3072` | Qwen3-0.6B Gate/Up | 1.88 | 256 / 1024 | 2.40 | 2.20 | 5.48 |
| `2048 x 2048` | Qwen3-0.6B O | 2.51 | 512 / 2048 | 3.20 | 2.94 | 7.31 |

> **Per-Card L2 Buffer Rotation Rule (`OBSERVED` + `INFERRED`):**
> - **Host B (RTX 3060, `3 MiB` L2):** Only the two smallest shapes (`1024x3072` = `1.88 MiB`, `2048x2048` = `2.51 MiB`) fit inside L2; shapes `>= 10 MiB` (`7/9` shapes) naturally exceed L2.
> - **Host A (RTX PRO 4500 Blackwell):** Effective GPU L2 capacity is not yet measured on this card (`INFERRED` large Blackwell L2 class could cache most shapes up to `53–78 MiB`).
> - **Harness rule:** Enable multi-buffer weight rotation (`> 2x L2` total footprint, reusing dual weight slots `w1`/`w2` as on `test_q4k_bench` or a small rotating pool) **conditionally wherever `total_bytes <= 2 * target_L2`**, instead of unconditionally allocating redundant huge VRAM pools where not needed.

---

## 4. Related Work & Novelty (§2)

| System / Paper | Search Space & Representation | Evaluation / Surrogate | Transferability to `llm.asm` `00-engine` |
|---|---|---|---|
| **USPEX** (Glass et al. 2006; Lyakhov et al. 2013) | Population of valid configurations, domain variation, **local structure relaxation before fitness scoring**, fingerprint niching | Ab initio energy after local relaxation | **High structural fit:** "valid crystal" -> statically audited NASM SASS; "local relaxation" -> bounded greedy 1-ply stall/channel repair billed to total budget |
| **AutoTVM** (Chen et al. 2018) / **Ansor** (Zheng et al. 2020) | Loop-level schedule templates / hierarchical sketches | XGBoost / MLP cost model | Sketch decomposition transfers to unroll/dispatch, but **cannot** express 128-bit SASS scoreboards or `ISETP -> @P` 13-cycle guard rules |
| **OpenTuner** (Ansel et al. 2014) | Multi-method AUC-bandit over DE, Nelder-Mead, hill climbing | Direct measurement | Useful comparative framing; lacks SASS-legal structural operators |
| **STOKE** (Schkufza et al. 2013) | Stochastic MCMC over x86 instruction sequences + equivalence checking | Test-case + SMT verifier | Inspires legal permutation / register recoloring; we restrict strictly to DAG-preserving swaps + FP64/emulator checks |
| **`07-spec-sass`** (`llm.asm` internal) | 4 SM86 `.cubin` mutators (`M1`–`M4`) + Potts surrogate + PT-MCMC | CUDA Driver API `.cubin` | Proves `M1`–`M4` mutators work on NVIDIA SASS, including `.reuse`, but depends on `libspec_sass.so` and SM86-only latency tables |

### Sources
- Glass, Oganov, Hansen (2006), *USPEX—Evolutionary crystal structure prediction*: `https://uspex-team.org/static/file/CPC-USPEX-2006.pdf`
- Lyakhov et al. (2013), *New developments in evolutionary structure prediction algorithm USPEX*: `https://uspex-team.org/static/file/Lyakhov-CPC-2013.pdf`
- Chen et al. (2018), *Learning to Optimize Tensor Programs (AutoTVM)*: `https://arxiv.org/abs/1805.08166`
- Zheng et al. (2020), *Ansor: Generating High-Performance Tensor Programs for Deep Learning*: `https://arxiv.org/abs/2006.06762`
- Ansel et al. (2014), *OpenTuner: An Extensible Framework for Program Autotuning*: `https://groups.csail.mit.edu/commit/papers/2014/ansel-pact14-opentuner.pdf`
- Schkufza, Sharma, Aiken (2013), *Stochastic Superoptimization (STOKE)*: `https://dl.acm.org/doi/10.1145/2451116.2451150`
- Internal baseline: `07-spec-sass/README.md` (`https://github.com/alesha-pro/llm.asm`)

### Engineering Contribution vs. Algorithmic Novelty
- **Not claimed:** Novel evolutionary optimization theory or literal crystal physics transfer.
- **Claimed engineering contribution:** Adapting USPEX-style population variation, **bounded local relaxation (billed against total GPU budget)**, and SHA-256 fingerprint deduplication to **pure-NASM, statically audited SM86/SM120 SASS in `00-engine`**, evaluated fairly against Random Search and greedy Local Tuning under equal evaluation budgets and zero `nvcc`/`libcuda.so` dependencies.

---

## 5. Narrow Legal Search Space, Offline Static Gates & Baseline Separation (§3)

### 5.1 Dispatch Baseline Separation (`INFERRED` experimental control)
Before crediting any SASS schedule change, **separate 1D dispatch tuning from SASS search**:
- Measure `k_matvec_q4_k_q8_1` (`1w`) vs `k_matvec_q4_k_q8_1_4w` (`4w`) across all target `(M, K)` shapes on the target GPU to calibrate `M_split` (or `(M, K)` split boundary).
- Compare USPEX / Random / Local SASS candidates **against the dispatch-calibrated baseline**, so a simple threshold adjustment never masquerades as an evolutionary SASS speedup.

### 5.2 Candidate Genome Dimensions (`OBSERVED` constraints + emitter requirements)
All candidates are emitted by an external Python generator in `uspex-sass-research/` producing pure-NASM `.inc`/`.asm` snippets:
1. **Unroll factor (`U ∈ {1, 2, 4}`)** preserving or improving target SM warp occupancy (`k_matvec_q4_k_q8_1_4w` uses up to **`R43`** in SM86/SM120 `.dis`; with `+2` registers reserved by `gpu_qmd_to_v5` per `PORTING_SM120.md:100-107`, register pressure must stay within the baseline occupancy tier).
2. **`M1` Control-word fields (`stall`, `yield`, `.reuse`):**
   - `stall ∈ [0..15]`, bit 45 (`noyld = 1` no-yield / `0` yield per `sass_sm86.inc:202,220-223`),
   - `.reuse` operand hints (`hi[61:58]`, verified encoding in `07-spec-sass/spec_sass/sass_mutator.py:88,91-98`) via explicit custom control-word emission.
3. **`M2` 6-scoreboard channel assignment (`wr`, `rd`, `wait`):** Assigning independent `LDG` weight vs activation vs `SHFL` scoreboard channels across available barriers (respecting SM120 scoreboard 5 use on `LDC` per `sass_sm86.inc:370-375`).
4. **`M3` DAG-legal BB instruction reordering:** Topological swaps inside `EMIT_Q4K_DP4A_COMPUTE`, `EMIT_Q4K_DP4A_ADVANCE`, and prologue/epilogue `LDC` placement preserving all data, scoreboard, and predicate edges.
5. **`M4` Bijective register-bank swizzling (`R % 4`):** Modulo-4 bank permutation on temporary compute registers within `R36..R43` to resolve the 4 same-bank warnings in `sass.py verify`.
6. **SM120 L2 cache policy modifier (`SASS_SM120_L2POL`):** Only enabled via **explicit `WLDG`/`XLDG` kernel/emitter edits** (`sass_sm86.inc`), tested on SM120 separately from SM86.

### 5.3 Hard Offline Legality & Rare-Fault Gates
Every generated candidate must pass all static checks **before** touching GPU hardware:
1. `nasm -Werror -f elf64` cleanly assembles.
2. `nvdisasm -b SM86 -raw` / `-b SM120 -raw` disassembles all 128-bit slots (`0` errors).
3. **Stall / Yield legality rule (`OBSERVED`, `audit_sass.py:409-411` + `sass_sm86.inc:202`):** forbids `(stall >= 12 or sm120 and stall == 0) and ((high >> 45) & 1)`.
4. **SM120 structural guards (`audit_sass.py`):** 0 XU scoreboard collisions, 0 late decoupled reads, `>= 13` stall cycles between `ISETP` and `@P`/`@!P`.
5. **Fail-closed Fixed-Latency GPR RAW gate (`OBSERVED`, `scripts/check_fixed_latency.py` + `scripts/test_fixed_latency.py`):**
   - **Rule provenance & scope:**
     - *Verbatim `PORTING_SM120.md` §3.2 rules:* `FMA -> FMA = 4`, `FMA <-> ALU = 5`, `ALU -> ALU = 5 (SM120) / 4 (SM86)`, `IMAD.WIDE -> MEMORY = 5 (SM120)`, `(FMA|ALU) -> TENSOR (HMMA/IMMA) = 7 (SM120) / 6 (SM86)` (`max_req = 8`).
     - *Tightened SM86 floors matching baseline & `07-spec-sass/spec_sass/sass_mutator.py:150-183`:* `IMAD.WIDE -> * = 6 (SM86) / 5 (SM120)`, `(FMA|ALU) -> MEMORY = 6 (SM86) / 5 (SM120)`, `(FMA|ALU) -> SHFL = 6 (SM86) / 5 (SM120)`, `HADD2 -> * = 8 (SM86) / 5 (SM120)` (`8` to `TENSOR`), and `IDP` grouped with `FMA` conservatively pending microbenchmark measurement.
     - *Fail closed on unknown pipes:* Any fixed-latency producer/consumer pair hitting unmapped pipe `"OTHER"` fails closed (`UNKNOWN_PIPE:...`) rather than returning `0`.
   - **Scoreboard `check_wait_before_read` gate (`OBSERVED`, `scripts/check_fixed_latency.py`):** Verifies via full-path CFG BFS (without distance cap) that every scoreboard-tracked GPR write (`LATE_READER`, `S2R`, or `wr_bar < 7`) sets a valid write barrier (`MISSING_WR_BARRIER`) and reaches a matching `wait` mask before any unmasked consumer reads the destination register (`MISSING_WAIT`), stopping on unconditional overwrites and mutually exclusive `@P`/`@!P` guards.
   - **Verified test result (`10/10 PASS` in `test_fixed_latency.py`):** SM86 and SM120 baselines pass both `check_fixed_latency` (`0`) and `check_wait_before_read` (`0`); stripped `PAD120(4,1)` catches `3` violations on SM120; cut `FADD -> SHFL` catches all `4` violations; tightened SM86 `6`-cycle checks catch cut `IMAD.WIDE`, `FADD -> SHFL`, and `FADD -> STG` stalls; unknown `MUFU.RCP` fails closed (`UNKNOWN_PIPE`); barrier clear/mismatch/strip mutations are caught by `check_wait_before_read` on both SM86 and SM120; exclusive `@P2`/`@!P2` guards skip cleanly.
6. **(SM86) `sass.py verify`:** 0 errors; same-bank notes logged for `M4`/`.reuse` diagnostics.
7. **SMEM & occupancy cap:** `shmem <= 0x400`, warp occupancy >= baseline on target SM.
8. **Rare-fault stress gate & stall-floor caveat (`OBSERVED` in `PORTING_SM120.md:131-140`):** Upstream documented stochastic GPU faults under aggressive stall trimming (`2/2591` at stall floor 6; `4/986` on main loop at stall floor 11; and explicitly noted *"a fixed stall does not bound when the memory pipe serves a store... not proven"*). Consequently:
   - Search-phase evaluation budgets (e.g., `B ~ 120` evals) **cannot detect `~1/2000` hardware faults**.
   - Local relaxation stall trimming must keep conservative store-pipe buffers, and every final winning kernel MUST pass **1,000+ chained hardware launches** on target shapes before acceptance.

### 5.4 USPEX Search Hygiene (`INFERRED`)
- Canonical SHA-256 fingerprint cache over `(arch, kernel_bytes)` so duplicate genotypes consume 0 GPU evals.
- Budgeted **2-step greedy local relaxation** (bounded stall trimming + bank/`.reuse` refinement), with **every GPU evaluation during relaxation billed to the run's total evaluation budget**.
- Top-2 elitism + stall/order edit-distance niching + seeded RNGs (`101, 202, 303`) + full JSONL trace logging including rejected candidates.

---

## 6. Correctness Contract & CPU `dp4a` Emulator Gate (§4)

1. **Planar `160 B/block` Q4_K + Paired Q8_1 Specification (`OBSERVED`):**
   - `pack_q4_k_planar` matches `dense/gguf_loader.asm:1051-1099`; `pack_q8_1_paired` matches `Q8_PAIR_OFFSET`.
   - **FP64 Reference (`ref_matvec_q4_k_q8_1_fp64`):** Exact `float64` block-wise dot product + optional residual addition.
2. **Offline CPU SASS Emulator Gate (`scripts/emu_dp4a.py` + `scripts/test_emu_dp4a.py`):**
   - Extends `sass_emu.py` with `op_IDP` (`IDP.4A.S8.S8`) and runs directly on `nvdisasm` slices across **BOTH `sm86` and `sm120`** architectures.
   - **Verified result (`4/4 PASS` across both SM86 and SM120):**
     - `test_zeros_exact`: exact `0.0` output on all-zero inputs;
     - `test_unit_scale_strict_abs`: unit-scale inputs achieve both `max_abs <= 1e-4` and `rel_l2 <= 1e-5`;
     - `test_4w_partial_warps_and_multi_block` & `test_1w_partial_cta_tails_and_cancellation`: partial warp/CTA tails (`M=1,3,5`), `K=256/512/1024/2048`, cancellation, `add_res ∈ {0, 1}`, and **`256 B` (`0xDEADBEEF`) pre/post sentinel canaries** preserved bit-exact;
     - `test_broken_kernel_rejected`: negative control mutating a `PRMT` selector (`0x7652 -> 0x7653`) is caught cleanly (`rel_l2 > 1e-2`) on both SM86 and SM120.
3. **Hardware Tolerances, Repeatability & Stress Gates (`OBSERVED` + `INFERRED`):**
   - Upstream `test_q4k_bench.asm:126-128,1155-1166` checks `rel_l2 <= d_tol_gemv (1e-3)` (`d_tol_exact = 1e-5`, `d_tol_hmma = 5e-3`). We intentionally lock the stricter **`rel_l2 <= 1e-5`** gate for `_q8_1` (`0` `NaN`/`Inf`, `0` canary corruption), plus **`N >= 10` bit-exact deterministic repeats** per candidate and **`1,000+` chained stress runs** for final winners.
4. **Train vs. Held-out Shapes:**
   - **Train / Calibration:** `4096x4096`, `4096x12288`, `5120x17408`.
   - **Held-out:** `12288x4096`, `5120x5120`, `17408x5120`, `5120x25600`, `2048x2048`, plus real GGUF tensors on test host.

---

## 7. Evaluation Protocol, Budgets & Go/No-Go Gate (§5, §6)

- **Isolation:** Dedicated Linux `/dev/nvidia*` subprocess per evaluation (`5 s` timeout); **abort immediately on any NVRM/Xid error**.
- **Measurement hygiene:** Record GPU/driver/clocks/power/temp/commit/seed; warm-up + `DEPENDENT_QMD0` chained fence timing across per-card L2-bypass buffers (`§3.2`); **interleaved ABBA trials** reporting **median and IQR** (plus min/max); fresh-process re-verification on held-out shapes (FP64 oracle strictly outside timed loop).
- **Equal-budget comparison (`3` seeds `{101, 202, 303}` across all 3 search methods):**
  1. Dispatch-calibrated Baseline (`M_split` already tuned);
  2. Random Search (`3` seeds × budget `B`);
  3. Greedy Local Tuning (`3` seeds × budget `B`);
  4. USPEX Search (`3` seeds × budget `B`, counting every relaxation GPU evaluation inside `B`).
- **Pre-registered Go/No-Go threshold:** Measure 6-round `A/A` noise floor first; practical speedup requires `>= max(3 * AA_noise_floor_pct, 2.0%)` median latency reduction on held-out shapes with zero correctness, canary, repeatability, or 1,000-run stress failures. Otherwise report a clean **No-Go** and do **not** open a PR.

---

## 8. Approved Stage B/C Execution Roadmap (2026-12-13 Decisions)

1. **Completed offline (Windows/cross-platform Python, `llm.asm` untouched):**
   - Stage A static audit + SM86/SM120 disassembly (`scripts/inspect_kernel.py`);
   - Fail-closed CFG fixed-latency RAW gate (`scripts/check_fixed_latency.py`, `SHFL` + `TENSOR` + `max_req=8`, `7/7` tests PASS);
   - CPU `dp4a` SASS emulator (`scripts/emu_dp4a.py`, `4/4` tests PASS across both SM86 and SM120);
   - `SSE2=1` host ISA verification (`scripts/check_bench_sse2.py` -> `0` beyond SSE2 across all 4 host objects).
2. **Phase 1 GPU Execution — Host B (Ubuntu + DPC node, RTX 3060 12 GB SM86, `i5-3570K` `SSE2=1`, cold-boot stock):**
   - Build standalone harness `harness/q81_bench.asm` (`SSE2=1`) linking `dense/kernels_sm86.o + nvrm.o + math.o + syscalls.o` without modifying `llm.asm`.
   - Measure `M_split` dispatch baseline (`% of 360 GB/s` on `160 B/blk`), `A/A` noise floor, calibrated budget `B`, run the 3-seed USPEX vs Random vs Local comparison, and run Stage C end-to-end validation (`asm-llm-gpu` / `verify_gguf.py` on SM86 + `1,000+` launch stress test).
3. **Phase 2 Optional SM120 Validation — Host A (RTX PRO 4500 Blackwell `10de:2c31`, short Linux live-USB window):**
   - Begin with a 10-minute `nvrm` bring-up test on `10de:2c31`, then measure SM120 baseline (`823 GB/s`), held-out shapes, and Stage C (`verify_gguf.py`) parity/throughput before any conditional upstream PR. *(If Host A SM120 window is skipped, Stage C end-to-end conclusions apply strictly to SM86 and no unverified SM120 binary changes are submitted upstream.)*
