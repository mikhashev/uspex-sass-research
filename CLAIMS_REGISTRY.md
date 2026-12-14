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
| `C10` | **Computed** | Synthetic per-model sums (`per_model.txt`) sum `layers * (QKV + O + Down) + lm_head * (151936 / M_prefix)` (`T_ef` vs `stock`: `0.6B` `1079` [`1052` 2nd] vs `1088`; `1.7B` `1976` vs `2114`; `4B` `4173` vs `4360`; `8B` `7194` vs `7397`; `14B` `12456` vs `12830`; `32B` `27541` vs `29592 us`). Excludes `k_matvec_swiglu_q4_k_q8_1`, attention, norms, and launch overhead. **Heuristic only: NOT full decode latency and NOT a guaranteed upper bound on in-engine kernel time share.** | `3b80e2a`, `artifacts/stage_c/tstar_hardening/run_t_ef/per_model.txt`, `per_model.py` | Chained isolated kernel timings weighted by Qwen3 layer counts, `registered: false` | Exploratory per-model summary | Measure actual in-engine `tok/s` delta in `C13`; kernel time share `f` stays unknown unless timed directly inside the engine. |
| `C11` | **Measured** | Stage B `stock` 90-cell interleaved `(M, K)` crossover (`K in [1024..5120]`, `M in [512..32768]`): `4w iff K >= 4096 and M >= 1536` has `0.1%` mean oracle regret (`4.6%` max) vs `6.5%` mean (`50%` max) for `M <= 5120 -> 4w`. Also on `run_t_ef/` (`T_ef`), dispatching fastest per matrix saves `18.2%` (`1079 -> 882 us`) in the synthetic `0.6B` micro-sum (`0.0%..1.2%` on `1.7B..32B`). | `artifacts/stage_b_dispatch/crossover.json`, `3b80e2a` (`per_model.txt`) | `5 runs x 6 rounds x 2 slots`, interleaved `1w`/`4w` on `stock`; `per_model` on `T_ef` | Dense Q4_K shapes on GA106 | Repeat the 90-cell interleaved `(M, K)` sweep on **`T_ef`** (`~4 min`), pick stable rule above noise, test on held-out shapes, and measure separately as Arm C. |
| `C12` | **Measured** | Scope of Q4_K copies in `llm.asm` (`f7b06d2`): full files `dense/q4k/kernels_q4k_dp4a_sm86.asm` (`50,689 B`, `1,078` lines), `multi-arch/base_kernels/q4k/kernels_q4k_dp4a_sm86.asm` (`45,178 B`, `921` lines), and `qwen35-moe/base_kernels/kernels_q4k_dp4a_sm86.asm` (`45,563 B`, `929` lines) are three distinct blobs. The `k_matvec_q4_k_q8_1` + `_4w` slice is `199` lines (`sha256: 1edf14123c456640`) in `dense/q4k/` vs an identical `171`-line slice (`sha256: 9178c6dc66f25f13`) in `multi-arch/` and `qwen35-moe/`. | Direct hash of `llm.asm` at `f7b06d2` (`00-engine/kernels/sm86/`) | Static file inspection on clean tree | All three SM86 Q4_K kernel copies in `llm.asm` | Restrict candidate edits in Track A strictly to `00-engine/kernels/sm86/dense/`. |
| `C13` | **Measured** | End-to-end engine decode `tok/s`, prefill `tok/s`, and token parity of `T_ef` (`Arm B`) and `T_ef + dispatch` (`Arm C`) vs `stock` (`Arm A`) in `bin/asm-llm-gpu` (`00-engine`, default `make` build) are **NOT YET MEASURED**. | Pending (`PREREG_E2E_T_EF.md`) | Planned balanced 3-arm design (`ABC, BCA, CAB`), `--bench-pp`/`--bench-tg`, `--tokens --seed` parity | `Qwen3-0.6B`, `1.7B`, `4B` (`Q4_K_M`) in 12 GB VRAM, `dense` engine | Run A/A shakedown -> `T_ef` 90-cell `(M,K)` grid -> freeze registration -> run balanced A/B/C E2E test. |
| `C14` | **Hypothesis** / Blocker | Hardware profiler counter attribution (`dram__bytes`, L1/L2 hit rates, stall reasons) is **blocked** on the current GPU node: `ncu`, `nsys`, and CUDA toolkit are absent (`nvdisasm` only), non-root profiling permissions and kernel/launcher visibility under `ncu` are unverified, and driver/sys changes require owner authorization. | Host inventory verified on GPU node | Linux GPU host (host B), no root changes permitted during E2E track | Mechanism verification claims (`C04`, `C07`) | Separate profiling blocker from Track A; Track A measures direct user-facing E2E `tok/s` via engine telemetry. |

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

## 4. Pre-Execution E2E Protocol Lock-In (`PREREG_E2E_T_EF.md`, Pending Shakedown Inputs)

Before running the confirmatory E2E comparison in `llm.asm` (`00-engine`, default `make` build, `dense/` scope only):

1. **Three Balanced Arms (`A`, `B`, `C`):**
   - **Arm A:** `stock` kernel + `stock` host dispatch (`M <= 5120 -> 4w`)
   - **Arm B:** `T_ef` kernel + `stock` host dispatch (`M <= 5120 -> 4w`)
   - **Arm C:** `T_ef` kernel + candidate dispatch rule (derived from a fresh `90`-cell interleaved `(M, K)` grid on `T_ef` and checked on held-out shapes)
   - **Round Balancing:** Rotate arm order systematically across rounds (`ABC, BCA, CAB` or fixed seeded random permutation per round) so position-in-round and thermal/clock drift do not confound arm comparisons.
2. **Pre-Freeze Inputs Required:**
   - **A/A Shakedown:** `stock` vs `stock` on all three Set-1 models (`Qwen3-0.6B`, `1.7B`, `4B` `Q4_K_M`) at `--bench-tg 128` and `512` with NVML telemetry (`sm_clock`, `power`, `temp`, `pstate`, `throttle_reasons`) to measure empirical E2E noise and fix repeat count `N` + minimum effect bar before looking at `T_ef` E2E data.
   - **No Unverified Time-Share Bounds:** Do not compute `per_model / E2E` as an "upper bound" on kernel time share; report direct paired `decode tok/s` and `prefill tok/s` distributions separately, with exact `--tokens --seed` parity verification and every raw observation preserved in CSV/JSON.
