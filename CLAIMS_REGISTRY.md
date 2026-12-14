# Claims Registry and Measurement Epistemology (SM86 / USPEX / T_ef)

**Purpose:** Separate **Measured** facts, **Computed** derivations, and **Hypothesis** interpretations across Stage A–C and the upcoming end-to-end validation, and document the verified SM86 SASS `LDG.E` encoding and pre-registered E2E protocol rules.  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (SM86, GA106, `360.05 GB/s` theoretical DRAM peak, driver `595.112.07`)  
**Upstream Reference:** `llm.asm` at `f7b06d2ef3ce98a09e7fc4d4a598528214cc0bb6` (unmodified)  
**Policy Rules:** `PREREG_STAGE_C.md` (**FROZEN** at `72be84f`), `CHECKLIST.md` (in force)

---

## 1. Epistemic Classification Rules and Prohibited Substitutions

Every technical statement in reports, visualizations, tables, tooltips, and summaries must carry one of three explicit types:

1. **Measured:** Direct observation with metric name, numeric value, units, kernel/mode, shape/model, conditions, and raw artifact source.
2. **Computed:** Explicit mathematical transformation of named measured inputs (always stating formula, denominator, and omitted terms).
3. **Hypothesis:** Proposed microarchitectural or causal explanation not yet isolated by direct hardware counters or intervention; must state an experiment capable of testing or falsifying it.

### Prohibited Substitutions

- **Algorithmic useful-bytes / time** MUST NOT be labeled as **measured DRAM traffic** (`dram__bytes`).
- **Weight byte share across layers** MUST NOT be substituted for **time share `f` in Amdahl's Law**.
- **Synthetic sums of chained micro-benchmarks** MUST NOT be presented as **full decode latency** or guaranteed as an **upper bound** on in-engine kernel time share.
- **Observed wall-clock differences across cache policies** MUST NOT be presented as **proven cache-eviction or L2-bypass mechanisms** without hardware counter measurements.
- **Zero JS console errors** in a browser UI MUST NOT be claimed as verification of data consistency or interactive UI behavior.

### Percentage and Amdahl Conventions

For baseline time `t0` and candidate time `t1` on identical work:

- **Time reduction (%):** `(1 - t1 / t0) * 100%` (negative or explicitly labeled as "faster / time saved").
- **Throughput speedup (%):** `(t0 / t1 - 1) * 100%`.
- Every percentage must name its baseline (`stock`, `T_ref`, `T*`, `Arm A`) and direction.
- **Amdahl projection:** `S_total = 1 / ((1 - f) + f / s)`, where `f` is the **directly measured** time share of the target kernel in full decode (`0 < f < 1`, holding other kernels constant) and `s` is its speedup; weight byte fraction is only an uncalibrated heuristic until `f` or end-to-end `tok/s` is directly measured.

---

## 2. Claims Registry (`C01–C14`)

| claim_id | type | statement | commit / artifact | conditions | scope | next_test |
|---|---|---|---|---|---|---|
| `C01` | **Measured** | Registered Stage C Phase 0 verdict is `UNINFORMATIVE, decided by gate B`: A/A `noise = 0.027%`, `E = 1.000%`, `864/864` macro candidates timed (`0` rejected), `T* = 235.61 us`, `T_ref = 238.47 us`, `stock = 261.69 us`, Gate A `+1.203% >= 1.000%` (PASS), Gate B `q = 500/864 = 0.5787`, `P = 1.0000 >= 0.95` (FAIL). | `72be84f` / `b775258`, `artifacts/stage_c/phase0/summary.json`, `STAGE_C_REPORT.md` §2 | `--l2-mb 3 --iters 32 --rounds 4`, `regs=48`, NVML `977/977` timed calls in `P0`, desktop session running | `5120x25600`, `4w`, GA106, `registered: true` | Closed (Phase 1 skipped per Gate B). |
| `C02` | **Computed** | Algorithmic minimum weight bandwidth for `T*` (`235.61 us`) on `5120x25600` (`81.92 MB` useful weight data = `5120 * 100 * 160 B`) is `81.92 MB / 235.61 us = 347.7 GB/s` (`96.6%` of `360.05 GB/s` spec). This is useful bytes / time, NOT measured DRAM read/write traffic. | `b775258`, `artifacts/stage_c/phase0/summary.json`, `STAGE_C_REPORT.md` §4 | Chained harness micro-benchmark; excludes `X`/`Xds` reads and L2/DRAM amplification | `5120x25600 4w`, `registered: true` input | Collect actual DRAM read/write counters when profiling is unblocked (`C14`). |
| `C03` | **Measured** | In Phase 0 macro scan (`864` combinations), non-streaming weight policies (`plain`, `ltc128`, `ltc256`) degrade from `237.77–238.25 us` (`burst_top`) to `256.33–257.06 us` (`split_wx_mid` / `staggered_2x2`); all `450` streaming weight variants (`ef`, `ef_ltc128`, `ef_ltc256`, `na`, `na_ltc256`, `x != lu`) lie in `235.56–236.73 us` (median `235.97 us`); all `144` `x_cache_policy = lu` combinations degrade to `321.43–355.98 us` (median `325.05 us`). | `b775258`, `artifacts/stage_c/phase0/scan.jsonl` | Single scan timing per candidate (`--rounds 4 --iters 32 --l2-mb 3`), `5120x25600 4w` | `5120x25600 4w`, GA106 | Covered for `T_ef` across `31` shapes in `C08`. |
| `C04` | **Hypothesis** | Physical interpretation of `C03`: non-streaming weight loads contend with reused `X` activations in L1/L2 when moved in-loop; `.EF`/`.NA` hint eviction priority so `X` stays resident longer; `.LU` allows early eviction of reused `X`. **Unverified by hardware counters.** | `STAGE_C_REPORT.md` §4, `PREREG_STAGE_C.md` | Wall-clock timings only; no `dram__bytes` / L1 / L2 / stall counters | Explanatory hypothesis for SM86 microarchitecture | Run hardware performance counters distinguishing DRAM traffic and L1/L2 hit rates (`C14`). |
| `C05` | **Measured** | Hardening & 31-shape sweep of `T*` (`ef_ltc256 / el / u4`): `186/186` parity runs (`31` shapes x `6` seeds, `2,232` lines bit-equal to `stock`), `3 x 50,000` stress PASS; faster than `T_ref` on `29/31` dispatched shapes (`-0.7%` to `-10.1%`) and `stock` on `28/31` (`-0.7%` to `-13.17%`), but regresses on `K = 2560, 1w`: `+4.06%..+4.69%` vs `T_ref` (`+1.61%..+3.57%` vs `stock`) across `5120x2560`, `6144x2560`, `32768x2560`. | `a28b920`, `b470e50`, `artifacts/stage_c/tstar_hardening/{run,shapes}/summary.json` | Harness micro-benchmarks (`5` runs), clean tree, `registered: false` | `31` dense Qwen3 shapes, GA106 | Superseded by `T_ef` (`C08`). |
| `C06` | **Measured** | Selection-set gene ablation (`14` combinations x `6` shapes x `2` kernels): all `8` combinations carrying `.LTC128B` or `.LTC256B` on weight loads regress `+3.98%` to `+5.37%` vs `T_ref` on `K = 2560, 1w`; `plain / el / u1` is `+0.00%..+0.09%`; `plain / plain / u4` is `-0.18%..-1.29%`; `ef / el / u4` (`T_ef`) beats `T_ref` on all `12/12` cells (`-0.95%` to `-3.23%`) and `stock` on `12/12` (`-1.72%` to `-23.40%`). | `f86b338`, `artifacts/stage_c/tstar_hardening/which_gene/summary.json` | Harness micro-benchmarks (`5 runs x 6 rounds`), `registered: false`, selection dataset | `6` diagnostic shapes (`5120x2560`, `6144x2560`, `32768x2560`, `6144x4096`, `2560x9728`, `5120x25600`) | Independent validation completed in `C08`. |
| `C07` | **Hypothesis** | Microarchitectural cause of the `.LTC128B`/`.LTC256B` slowdown on `K = 2560, 1w` (`nb = 10`) is **unknown**. The simple hypothesis of weight row-stride `1600 B mod 256 != 0` is falsified by `2560x9728` (stride `6080 B`, `mod 256 = 192`) and `5120x25600` (stride `16000 B`, `mod 256 = 128`), where `.LTC*` does not regress. | `f86b338`, `STAGE_C_REPORT.md` §5.1–§5.2 | Derived by comparing `which_gene/` and `shapes/` timings | Short `K = 2560, 1w` on GA106 | Hardware L2 sector / stall profiling when profiler is available (`C14`). |
| `C08` | **Measured** | Independent validation of `T_ef` (`wx_xds_pp / ef / el / u4 / burst_top`): `186/186` parity runs (`2,232` lines bit-equal to `stock`), `3 x 50,000` stress PASS (`1w` & `4w`); faster than `T_ref` on all `62/62` `(shape, kernel)` cells (`-0.78%` to `-9.46%` time reduction); faster than `stock` by `> 0.5%` on `59/62` cells (up to `-23.97%`); beats `T*` on `6144x2560 1w` (`-6.58%`) and `32768x2560 1w` (`-5.04%`); `5120x25600 4w` = `236.19 us` (`236.20` repeat, `-9.70%` vs `stock` `261.57`, `+0.25%` vs `T*` `235.60`). Repeat agreement `<= 0.71%` on `60/62` cells (`-1.77%` on `4096x1024 1w`, `-6.26%` on `4096x1024 4w`). | `0e070b0`, `artifacts/stage_c/tstar_hardening/run_t_ef/summary.json`, `hardening.json` | Clean tree at `a51d950`, `registered: false`, `5` runs per cell, byte-identical `t_ef` timed twice | `31` dense Qwen3 shapes (`1w` & `4w`), GA106 | Direct paired end-to-end `00-engine` benchmark (`C13`). |
| `C09` | **Measured** | `4096x1024 4w` shows bimodal timing across harness runs (`~14.1–14.3 us` vs `~15.0–15.4 us`): `T_ef` read `15.09 us` vs `14.14 us` (`-6.26%`), `stock` read `14.30 us` in `run_t_ef/` vs `15.13 us` in `shapes/`, `T*` read `14.09 us` vs `15.02 us`, `T_ref` read `15.35 us` vs `15.36 us`. On `K = 1024, 4w`, neither `T*` nor `T_ef` is reliably distinguishable from `stock`. | `b470e50`, `0e070b0`, `run_t_ef/summary.json`, `shapes/summary.json` | Chained harness timing (`--rounds 4 --iters 32 --l2-mb 3`), `registered: false` | `4096x1024 4w` (Qwen3-0.6B QKV under current dispatch) | Measure `0.6B` end-to-end A/A variance in `00-engine` (`C13`). |
| `C10` | **Computed** | Synthetic per-model sums in `STAGE_C_REPORT.md` §5.3 (`per_model.txt`, `3b80e2a`: `T_ef` vs `stock` `0.6B` `1079` [`1052` 2nd] vs `1088`; `1.7B` `1976` vs `2114`; `4B` `4173` vs `4360`; `8B` `7194` vs `7397`; `14B` `12456` vs `12830`; `32B` `27541` vs `29592 us`) assume a **hypothetical all-`Q4_K` weight layout** and **do NOT describe actual `Q4_K_M` GGUF files**. Per direct layer audit (`7299597`, `artifacts/e2e_t_ef/plain_launches.txt`), `Q/K/O/Gate/Up` are `Q4_K` (`Gate+Up` via fused SwiGLU), tied `lm_head` is `Q6_K`, and `V/Down` are `Q6_K` in half the layers (`14/28` in `0.6B`/`1.7B`, `18/36` in `4B`) and `Q4_K` in the other half — yielding **`70 / 70 / 90` plain `Q4_K` launches/token** with `run_t_ef` sums `653.89 -> 646.13 (632.06)`, `1135.14 -> 1026.46`, `2731.23 -> 2600.03 us` (engine rule, `-1.2% [-3.3%] / -9.6% / -4.8%`) and `508.59 -> 481.47 (479.10)`, `1090.22 -> 1005.71`, `2688.90 -> 2553.26 us` (Stage B rule, `-5.3% [-5.8%] / -7.8% / -5.0%`). **Heuristic only: NOT full decode latency and NOT an upper bound on kernel time share.** | `3b80e2a` (`per_model.txt`), `7299597` (`plain_launches.txt`), `STAGE_C_REPORT.md` §5.3 Erratum | Isolated chained kernel sums weighted by verified layer/tensor counts, `registered: false`; all-`Q4_K` numbers never cited for `Q4_K_M` | Actual `Q4_K_M` layer counts (`0.6B`, `1.7B`, `4B`) vs hypothetical all-`Q4_K` | Measure actual E2E decode `tok/s` (`C13`) and optional `-DPROFILE_QMD` time share `f` (`C14`) once `00-engine` executes forward passes. |
| `C11` | **Measured** | Stage B `stock` 90-cell interleaved `(M, K)` crossover (`K in [1024..5120]`, `M in [512..32768]`) repeated in `f5bcafe` (`artifacts/e2e_t_ef/crossover/report.txt`, `registered: false`, `5 runs x 6 rounds x 32 iters`, medians only): Stage B rule (`4w iff K >= 4096 and M >= 1536`) trails the faster kernel by `+0.10%` mean / `+4.66%` max (`2560x3584`) on `stock` and **`+0.12%` mean / `+3.05%` max (`512x4096`) on `T_ef`** (vs `+6.44% / +50.11%` `stock` and **`+6.80% / +66.84%` `T_ef`** for `M <= 5120`). Against `stock` on the `90` cells, `T_ef` is faster on `90/90` (`-0.64%` to `-14.43%`, median `-5.33%`) for `1w`, and faster on `81/90` (up to `-15.23%`, median `-4.40%`, slower `>0.5%` on `6` cells at `K = 1024, M >= 3072`: `+0.53%..+0.84%`) for `4w`. Holds on `13/13` hold-out shapes from the `31`-shape sweep (`+0.00%` lost; note `K = 5120` margins `0.24–0.36%` are within noise). Between sessions on `6` shapes, `1w` moved `<= 2.1%` and `4w` moved `3.7–6.0%` on `3072x2048`, `2048x2048`, `5120x2560` (`T_ef` vs `stock` within `1.4 pp`). | `artifacts/stage_b_dispatch/crossover.json`, `f5bcafe` (`artifacts/e2e_t_ef/crossover/report.txt`), `artifacts/e2e_t_ef/README.md` | Interleaved `1w`/`4w` inside each round; clean tree `d5c98bc` | `90`-cell `(M, K)` grid + `13` hold-out dense Q4_K shapes on GA106 | Keep Stage B rule fixed without refitting to `T_ef`; optionally sample per-run spread inside the `6` `>0.5%` and `4` winner-flip cells (`2560x3072`, `1536x3584`, `2048x5120`, `3072x5120`); evaluate as separate Arm C in `C13`. |
| `C12` | **Measured** | Scope of Q4_K copies in `llm.asm` (`f7b06d2`): full files `dense/q4k/kernels_q4k_dp4a_sm86.asm` (`50,689 B`, `1,078` lines), `multi-arch/base_kernels/q4k/kernels_q4k_dp4a_sm86.asm` (`45,178 B`, `921` lines), and `qwen35-moe/base_kernels/kernels_q4k_dp4a_sm86.asm` (`45,563 B`, `929` lines) are three distinct blobs. The `k_matvec_q4_k_q8_1` + `_4w` slice is `199` lines (`sha256: 1edf14123c456640`) in `dense/q4k/` vs an identical `171`-line slice (`sha256: 9178c6dc66f25f13`) in `multi-arch/` and `qwen35-moe/`. | Direct hash of `llm.asm` at `f7b06d2` (`00-engine/kernels/sm86/`) | Static file inspection on clean tree | All three SM86 Q4_K kernel copies in `llm.asm` | Restrict candidate edits in Track A strictly to `00-engine/kernels/sm86/dense/`. |
| `C13` | **Measured** / Blocker | End-to-end `llm.asm` (`00-engine`) execution on host B is currently **blocked** (`ab41f21`, `artifacts/e2e_t_ef/README.md`): **(1)** default `make` (`AVX2/FMA`; `check_isa.py --profile avx1` flags `83` forms beyond AVX1 including `13` AVX2) terminated `66/66` `shakedown.py` calls (`3` models x `1+10` runs x `tg 128`/`512`) with `SIGILL` (signal `4`) after `0.74–1.36 s` on the host Ivy Bridge `i5-3570K` CPU (`AVX` + `F16C`, no `AVX2`/`FMA`); **(2)** `make -C kernels/sm86/dense BUILD=build/sse2 SSE2=1` (zero instructions beyond SSE2; identical `kernels_sm86.o` SHA-256) loads the model (`baked 271-QMD chained GPU graph`) and **hangs in the first forward (`CPU 100%, GPU 0%`)** across `--bench-pp 512 --bench-tg 128` (`~2 min`), `--pp-serial --bench-pp 2 --bench-tg 8` (`45 s`), `--kv-fp16` (`30 s`), and `--kv-fp32` (`30 s`), whereas `make test-hello` passes. E2E `tok/s` and parity of `T_ef` / dispatch are **NOT YET MEASURED**. | `ab41f21`, `artifacts/e2e_t_ef/{shakedown_tg128,shakedown_tg512,default_build}/`, `artifacts/e2e_t_ef/README.md` | Clean checkout of `llm.asm` at `f7b06d2` on `i5-3570K` + RTX 3060 (`595.112.07`) | Host B dense E2E track (`0.6B`, `1.7B`, `4B` `Q4_K_M`) | During `SSE2=1` hang: inspect `journalctl -k` / `dmesg` (`NVRM: Xid`) and `gdb -p PID` (`bt`/`rip` + `nm`), then `-DPROFILE_QMD` if needed; fallback is an AVX2+SM86 host or recording E2E as not conducted. |
| `C14` | **Measured** / Split Blocker | **(a) Hardware cache/DRAM counters (`ncu`/`nsys`) are architecturally blocked:** both `00-engine` (`nvrm.asm`) and the harness link `nvrm.o`, submitting directly via `/dev/nvidiactl` `ioctl`, GPFIFO, QMD, and doorbell with **zero `libcuda` / `cuLaunchKernel` calls** — `ncu`/`nsys` hook CUDA APIs and cannot see these kernel launches even with root/toolkit installed. **(b) In-engine kernel time share `f` IS measurable** (once the engine runs forward passes) via `llm.asm`'s built-in `-DPROFILE_QMD` + `00-engine/kernels/sm86/dense/profile_qmd.py` (`dense/ENGINEERING.md`); QMD timestamps add overhead, so `f` is taken from the profiled build while `tok/s` comes from the unprofiled build. | `73c5a85` (`README.md`), `00-engine/kernels/sm86/dense/nvrm.asm`, `dense/ENGINEERING.md` | Source inspection of `llm.asm` and harness linkage (`nvrm.o`) | Hardware mechanism attribution (`C04`, `C07`) vs E2E time-share `f` | Keep cache-counter blocker separate from E2E; run `-DPROFILE_QMD` for `f` only if `00-engine` (`SSE2=1` or AVX2 host) runs forward passes. |

---

## 3. Verified SM86 SASS `LDG.E` Instruction & Cache-Policy Encoding

Derived directly from `search/emitter.py` (`lines 245–300`) and verified against `nvdisasm -b SM86 -raw` (CUDA `13.3`, tested in `search/test_search.py` lines `147–410`):

- **Base 64-bit Global Load Upper Words (`_LDG_BASE_HI`):**
  - `hdr` (`LDG.E.64` -> `R6`): `0x0C1E1B00`
  - `qs` (`LDG.E` -> `R10`, weights): `0x0C1E1900`
  - `xq` (`LDG.E.64` -> `R8`, activations): `0x0C1E1B00`
  - `xds` (`LDG.E.128` -> `R12`, scales): `0x0C1E1D00`
- **Cache Eviction / Promotion Deltas Added to Upper Word (`_CACHE_POLICY_DELTA`):**

| Policy Key | Upper-Word Delta | SM86 SASS Modifier (`nvdisasm -b SM86 -raw`) | Verified Use in `t_ef.asm` (`S_LDG_HINT` upper words) |
|---|---:|---|---|
| `plain` | `+0x00000000` | *(none)* | — |
| `ef` | `-0x00100000` | `.EF` (evict-first) | `hdr`: `0x0C0E1B00`, `qs`: `0x0C0E1900` |
| `el` | `+0x00100000` | `.EL` (evict-last) | `xq`: `0x0C2E1B00`, `xds`: `0x0C2E1D00` |
| `lu` | `+0x00200000` | `.LU` (last-use) | *(tested in scan; `+37%` slower, median `325.05 us` vs `238.47 us` `T_ref`)* |
| `na` | `+0x00400000` | `.NA` (non-allocating) | *(tested in scan)* |
| `ltc128` | `+0x00000020` | `.LTC128B` (128B L2 promotion) | *(removed after `which_gene` ablation)* |
| `ltc256` | `+0x00000030` | `.LTC256B` (256B L2 promotion) | *(removed after `which_gene` ablation)* |

- **Semantics Caution:** Per NVIDIA PTX documentation (`cache-eviction-priority-hints`), `.EF` hints eviction priority among cached lines rather than asserting strict L2 bypass (`dram__bytes` untouched). All claims about physical L2 retention or DRAM bypass remain `Hypothesis` (`C04`) until hardware counters are collected.

---

## 4. Pre-Execution E2E Protocol Lock-In (`PREREG_E2E_T_EF.md`, Pending Engine Bring-Up & Shakedown)

Before running any confirmatory E2E comparison in `llm.asm` (`00-engine`, `dense/` scope only):

1. **Pre-Condition (Unblock Execution, `C13`):**
   - Resolve why `SSE2=1` hangs in the first forward (`dmesg`/`journalctl -k` `NVRM: Xid` + `gdb -p PID` `bt`/`rip` + `-DPROFILE_QMD`), OR move E2E execution to an AVX2 host with a supported GPU.
2. **Three Balanced Arms (`A`, `B`, `C`):**
   - **Arm A:** `stock` kernel + `stock` host dispatch (`M <= 5120 -> 4w`)
   - **Arm B:** `T_ef` kernel + `stock` host dispatch (`M <= 5120 -> 4w`)
   - **Arm C:** `T_ef` kernel + Stage B dispatch rule (`4w iff K >= 4096 and M >= 1536`, kept fixed without refitting per `C11`; applies to the `Q4_K` matvec branch only, while `Q6_K` and fused `Q4_K` SwiGLU launches keep their existing path)
   - **Round Balancing:** Rotate arm order systematically across rounds (`ABC, BCA, CAB` or fixed seeded random permutation per round) so position-in-round and thermal/clock drift do not confound arm comparisons.
3. **Pre-Freeze Inputs & Reporting:**
   - **A/A Shakedown:** `stock` vs `stock` on working engine across `Qwen3-0.6B`, `1.7B`, `4B` `Q4_K_M` at `--bench-tg 128` and `512` with NVML telemetry to measure E2E variance and fix repeat count `N` + minimum effect threshold before any `T_ef` E2E run.
   - **Optional In-Engine Share `f`:** Measure `f` using `-DPROFILE_QMD` (`profile_qmd.py`) in a separate profiled build (never mix profiled `tok/s` with unprofiled `tok/s`, and never compute `per_model / E2E` as an upper bound).
   - **Outputs:** Publish `decode tok/s` and `prefill tok/s` separately, verify exact `--tokens --seed` token parity, and store every raw observation in CSV/JSON.
