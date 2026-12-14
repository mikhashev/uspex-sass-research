# Stage C Report: Pre-Registered Phase 0 and Post-Hoc Engineering Validation

**Target Hardware:** NVIDIA GeForce RTX 3060 12 GB (SM86, GA106, `360.05 GB/s` theoretical peak, driver `595.112.07`)  
**Target Kernels:** `k_matvec_q4_k_q8_1` (`1w`) and `k_matvec_q4_k_q8_1_4w` (`4w`) (`160 B/block` planar Q4_K x paired Q8_1 `dp4a`, `regs=48`)  
**Primary Registered Shape:** `5120x25600` (`4w`, Qwen3-32B Down projection)  
**Upstream Reference:** `llm.asm` verified unmodified (`f7b06d2ef3ce98a09e7fc4d4a598528214cc0bb6`)  
**Pre-Registration:** `PREREG_STAGE_C.md` (**FROZEN**, unchanged since freezing commit `72be84f74580bf9ea80935d9b256fe48aba7b047`)  
**Measurement Checklist:** `CHECKLIST.md` (in force, unchanged since `72be84f74580bf9ea80935d9b256fe48aba7b047`)

---

## 1. Executive Summary

- **Registered Stage C Verdict:** **`UNINFORMATIVE, decided by gate B`** (`artifacts/stage_c/phase0/`, `git_head = 72be84f74580`, clean tree). Exhaustive Phase 0 macro scanning (`864/864` candidates timed, `0` rejected, `5120x25600`, `4w`) passed **Gate A** (signal `+1.203% >= 1.000%`) but failed **Gate B** (`q = 500/864 = 0.5787`, giving `P = 1 - (1 - q)^300 = 1.0000 >= 0.95`). Because uniform random sampling at the registered `300`-evaluation budget reaches within `E = 1.0%` of `T*` almost surely, Phase 1 was not run.
- **Search Methodology Finding:** Phase 1 was not run: under this macro-extended search space and single target shape (`5120x25600`, `4w`), Gate B predicts that uniform random search reaches the optimal region within the `300`-evaluation budget, so a comparison would not separate `random`, `local`, and `uspex` (note that Gate B ignores the micro axes and the direction of that approximation is not known, `PREREG_STAGE_C.md` §4.5). Furthermore, post-hoc multi-shape testing revealed that the single-shape optimum **`T*`** (`ef_ltc256 / el / u4`) regresses on two engine-dispatched shapes (`6144x2560 1w` and `32768x2560 1w`). That single-shape optimum failed to generalize across shapes, providing a direct empirical argument for a multi-shape fitness function rather than a conclusion against evolutionary search as a class.
- **Boundary Between Registered and Engineering Results (`CHECKLIST.md` Rules 1 & 3):** Nothing after `artifacts/stage_c/phase0/` modifies the registered Phase 0 verdict. All hardening, gene-ablation, multi-shape sweep, and per-model sum artifacts in Section 5 carry `registration.registered = false` and are reported strictly as non-registered engineering results.
- **Post-Hoc Engineering Candidate (`T_ef`):** Gene ablation (`which_gene/`) isolated `.LTC128B`/`.LTC256B` weight cache hints as the cause of the `K = 2560, 1w` regression. Removing the L2 hint yields **`T_ef`** (`wx_xds_pp`, weights `ef`, activations `el`, pointer stride `4`, loads `burst_top`, micro genes at baseline; `artifacts/stage_c/tstar_hardening/run_t_ef/t_ef.asm`). In an independent fresh clean-tree validation (`0e070b0`), `T_ef` passed `186/186` parity runs (`2,232` lines bit-equal to stock), `3 x 50,000` chained-launch stress runs (`1w` and `4w`), and outperformed `T_ref` on all **62/62** `(shape, kernel)` cells (`-0.78%` to `-9.46%`) while eliminating `T*`'s real Qwen3-4B QKV and `lm_head` regressions.
- **Upstream Boundary:** No edits were made to `llm.asm`. Any upstream integration or end-to-end model claim requires a separately registered end-to-end tokens/s measurement (`PREREG_STAGE_C.md` §7; `CHECKLIST.md` Rule 3).

---

## 2. Registered Phase 0 Results (`artifacts/stage_c/phase0/`)

Executed in a single clean session on GA106 at freezing commit `72be84f74580bf9ea80935d9b256fe48aba7b047` (`git_dirty: false`, `2026-12-14T09:27:39Z` to `09:39:59Z`, harness settings `--l2-mb 3 --iters 32 --rounds 4`, shape `5120x25600`, `4w`, desktop session running).

Reproducible from raw files via:

```bash
python scripts/stage_c_analyze.py --phase0 artifacts/stage_c/phase0
```

| Metric | Value | Gate / Status |
|---|---:|---|
| Block opening `stock` warm-ups (not in medians) | A/A `263.18 us`; scan `261.41 us`; retiming `261.75, 261.74, 261.69, 261.72, 261.78 us` | Recorded |
| A/A noise floor (`5` pairs x `4` rounds, median abs paired diff) | `0.027%` | Baseline |
| Effect threshold `E = max(3 x noise, 1.0%)` | `1.000%` | Fixed by reg |
| Combinations scanned / timed / rejected | `864 / 864 / 0` | Complete |
| `T*` (fastest re-timed 5-pass median) | `235.61 us` (`235.6067 us`) | `wx_xds_pp / ef_ltc256 / el / u4 / burst_top` |
| `T_ref` (default `wx_xds_pp / plain / plain / 1 / burst_top`) | `238.47 us` (`238.4745 us`) | Baseline |
| `stock` (`Genome.baseline()`, 5-pass re-timing median) | `261.69 us` (`261.6908 us`) | Reference |
| **Gate A (signal):** `G = (T_ref - T*) / T_ref >= E` | `+1.203% >= 1.000%` | **PASS** |
| **Gate B (power):** `q = 500/864` within `T* x (1 + E)` (`<= 237.96 us`) | `q = 0.5787`, `P = 1.0000 >= 0.95` | **FAIL -> UNINFORMATIVE** |
| NVML telemetry coverage | `978 / 978` calls (before & after) | SM `210-1935 MHz`, `31-67 C`, `4.2-82.6 W`, states `P0, P8` |

The top-10 re-timed candidates in `artifacts/stage_c/phase0/retiming.jsonl` span `235.61` to `235.62 us` (essentially a flat optimum). Across the macro scan, `500/864` combinations land within `1%` of `T*` and `533/864` beat `T_ref`.

---

## 3. Erratum and Clarifications to Frozen `PREREG_STAGE_C.md` §2 and `analysis.md`

Per Rule 1 of `CHECKLIST.md`, `PREREG_STAGE_C.md` remains frozen and unmodified since `72be84f74580bf9ea80935d9b256fe48aba7b047`. Two post-freeze observations clarify statements in §2 and `artifacts/stage_c/analysis.md`:

1. **Frequency of the `~264 us` slow state in warm `stock` calls (§2 erratum):**  
   `PREREG_STAGE_C.md` §2 attributes `"about 1 of 20 warm calls"` to the separate pre-freeze stock probe. That ratio belongs to pre-freeze shakedown pass 2 (`1/22` warm stock calls, `a8b961e`), whereas the pre-freeze stock probe itself observed `0/23` slow warm calls and `1/1` slow call after `6 s` of idle (its raw files were not committed, as noted in `artifacts/stage_c/README.md`). Across the raw-logged measurements on the exact same harness configuration:
   - `artifacts/stage_c/shakedown/` (pre-freeze Pass 2, `a8b961e`): `1/22` warm stock calls took `264.17 us`.
   - `artifacts/stage_c/phase0/` (`72be84f`): `0/57` warm stock calls across `aa_floor` (`10`), `scan` (`37`), and `retiming` (`10`) hit the slow state (`261.31–261.87 us`), while the initial cold warm-up call after process start read `263.18 us`.
   - `artifacts/stage_c/stock_rounds_check/run/` (post-Phase-0, `6c9f9da`, `registered: false`): dedicated check linking `stock` through the evaluator (`--rounds 4 --iters 32 --l2-mb 3`, `5120x25600`, `4w`). All `3/3` calls made after `6.0 s` of idle were slow (`263.93–264.07 us`; `46/48` timed samples slow; GPU read `210 MHz` in `P8`/`P5` before each call and `1777 MHz` `P0` after), whereas **`0/60` back-to-back warm calls** were slow (`lowest_median_us = 261.23 us`, `63/63` post-call readings in `P0`, `1777–1935 MHz`).

2. **Origin of `P8` / `210 MHz`, `977` recorded-timing calls, and pre/post NVML ranges (`artifacts/stage_c/analysis.md`):**  
   In `phase0/summary.json`, aggregate telemetry across all `978` harness invocations reports `SM clock 210-1935 MHz` and states `P0, P8`. Per-stage breakdown shows that the lone `210 MHz` / `P8` post-call reading came exclusively from the `1` non-timed `instrument_check` (`--test-only`) call (`210 MHz`, `31 C`, `4.22 W`, `P8`). The remaining **`977` calls with recorded timings** comprise `970` calls entering medians plus `7` warm-up calls (`1` A/A, `1` scan, `5` retiming). Across those `977` calls, all post-call NVML readings recorded by `summary.json` completed in **`P0` (`1777–1935 MHz`, `32–67 C`, `29.0–82.6 W`)**; across all **`1,954` before-and-after NVML readings** around those `977` calls, every reading is in **`P0` (`1777–1935 MHz`, `32–67 C`, `29.0–85.9 W`)**, with two pre-call `scan` readings exceeding `82.6 W` (`84.00 W` at `09:34:12Z` and `85.94 W` at `09:34:15Z`, the latter with SW power-cap throttle reason `0x0000000000000004`).

---

## 4. SM86 Macro Landscape Physics (`artifacts/stage_c/phase0/scan.jsonl`)

Grouping all `864` Phase 0 macro scan timings (`5120x25600`, `4w`) by `w_cache_policy`, `x_cache_policy`, and `load_placement` reveals a two-regime landscape driven by L2 cache pollution:

| `w_cache_policy` | Non-`lu` Median (`us`) | `burst_top` Median (`us`) | `in_loop` (`split_wx_mid`/`staggered_2x2`) Median (`us`) | Behavior on `5120x25600 4w` |
|---|---:|---:|---:|---|
| `plain` | `254.55` | `238.25` | `257.06` | Eviction thrash when loads move into loop (`+18.8 us`) |
| `ltc128` | `254.23` | `237.78` | `256.33` | Same cache-thrash cliff as `plain` (`~+8%` in loop) |
| `ltc256` | `254.11` | `237.77` | `256.45` | Same cache-thrash cliff as `plain` (`~+8%` in loop) |
| `ef` | `236.37` | `236.35` | `236.38` | Streaming weights immune to placement |
| `ef_ltc128` | `235.76` | `235.73` | `235.77` | Streaming + L2 sector promotion plateau |
| `ef_ltc256` | `235.77` | `235.72` | `235.78` | Streaming + L2 sector promotion plateau |
| `na` | `236.35` | `236.34` | `236.35` | Non-allocating streaming plateau |
| `na_ltc256` | `235.76` | `235.73` | `235.78` | Non-allocating + L2 hint plateau |

- **Streaming Weight Plateau:** Across all `450` streaming weight combinations (`ef`, `ef_ltc128`, `ef_ltc256`, `na`, `na_ltc256`) with `x_cache_policy != lu`, scan times span **`235.56–236.73 us`** (median **`235.97 us`**), largely insensitive to `load_placement` or `unroll_ptr_stride`. At `235.61 us` on `81.92 MB` of Q4_K weights (`5120 x 25600`, `160 B / 256` elements), effective weight bandwidth reaches **`347.7 GB/s`** (`96.6%` of the GA106 `360.05 GB/s` DRAM peak).
- **Activation Last-Use (`.LU`) Failure (`x_cache_policy = lu`):** All `144` combinations using `.LU` for activations degrade to **`321.43–355.98 us`** (median **`325.05 us`**, `~+37%`).
- **Interpretation Note:** Mechanism labels above (cache thrashing, L2 sector promotion, non-allocating streaming) are interpretations of the wall-clock timings, not hardware profiler counter measurements.

---

## 5. Non-Registered Post-Hoc Engineering Validation (`registered: false`)

All runs in this section carry `registration.registered = false` and were executed on clean trees outside the Phase 0 registration.

### 5.1 Hardening and 31-Shape Sweep of `T*` (`a28b920`, `b470e50`)

- **Hardening (`artifacts/stage_c/tstar_hardening/run/`):** `T*` (`ef_ltc256 / el / u4 / burst_top`) passed `186` parity runs (`31` engine shapes x `6` seeds, `2,232` output rows, `all_equal_to_stock: true`, `failed: []`) and `3 x 50,000` chained-launch stress runs (`1w` and `4w`, `pass: true`).
- **31-Shape Engine Sweep (`artifacts/stage_c/tstar_hardening/shapes/summary.json`):** On each shape's engine-dispatched kernel (`1w` or `4w`), `T*` beat `T_ref` on **`29/31`** shapes (`-0.7%` to `-10.1%`, unweighted mean `-2.11%`) and `stock` on **`28/31`** shapes (`-0.7%` to `-13.17%`, unweighted mean `-3.99%`).
- **Reproducible `K = 2560, 1w` Regression (`nb = 10`, `1600 B` weight row stride):**
  - `5120x2560` (`4w` dispatched): `1w` `26.54 vs 25.51 us (T_ref, +4.06%) / 26.12 us (stock, +1.61%)`; `4w` `27.71 vs 28.13 (-1.50%) / 28.40 us (-2.44%)`.
  - `6144x2560` (`1w` dispatched): `1w` `31.62 vs 30.20 us (T_ref, +4.69%) / 30.94 us (stock, +2.20%)`; `4w` `32.46 vs 33.31 (-2.56%) / 33.57 us (-3.32%)`.
  - `32768x2560` (`1w` dispatched): `1w` `158.52 vs 152.28 us (T_ref, +4.10%) / 153.06 us (stock, +3.57%)`; `4w` `162.43 vs 169.84 (-4.36%) / 168.70 us (-3.72%)`.
  - Meanwhile, on `2560x9728 1w` (`nb = 38`, also `nb mod 4 = 2`), `T*` beat `T_ref` by `-4.28%` (`-24.64%` vs `stock`), isolating the regression to short `K = 2560` under `1w`.

### 5.2 Gene Ablation (`artifacts/stage_c/tstar_hardening/which_gene/`, `f86b338` — Selection-Set Diagnostic)

> **Methodological Status (`CHECKLIST.md` Rule 3):** `which_gene/` (`14` combinations x `6` shapes x `2` kernels, `registered: false`) is a diagnostic / selection dataset used to identify `T_ef`. Its `6`-shape numbers are reported strictly as selection-set diagnostics, not independent validation (which follows in §5.3).

Selected `1w` deltas vs `T_ref` (`plain / plain / u1`) from `artifacts/stage_c/tstar_hardening/which_gene/summary.json`:

| Weights / Activations / Stride | `5120x2560` | `6144x2560` | `32768x2560` | `6144x4096` | `2560x9728` | `5120x25600` |
|---|---:|---:|---:|---:|---:|---:|
| `ef_ltc256 / plain / 1` (L2 hint only) | `+4.93%` | `+5.32%` | `+4.22%` | `-0.95%` | `-3.31%` | `-2.56%` |
| `ef_ltc128 / plain / 1` (L2 hint only) | `+5.11%` | `+5.37%` | `+4.21%` | `-0.90%` | `-3.23%` | `-2.53%` |
| `plain / el / 1` (`el` only) | `+0.08%` | `+0.01%` | `+0.01%` | `+0.05%` | `+0.09%` | `+0.02%` |
| `plain / plain / 4` (stride `4` only) | `-1.06%` | `-1.07%` | `-0.18%` | `-0.59%` | `-1.29%` | `-0.09%` |
| `ef_ltc256 / el / 4` (`T*`) | `+4.14%` | `+4.75%` | `+4.14%` | `-1.32%` | `-3.95%` | `-2.69%` |
| `ef_ltc128 / el / 4` | `+4.18%` | `+4.70%` | `+4.09%` | `-1.28%` | `-3.91%` | `-2.68%` |
| `na_ltc256 / el / 4` | `+4.21%` | `+4.73%` | `+3.98%` | `-1.30%` | `-3.82%` | `-2.70%` |
| `ef_ltc256 / plain / 4` | `+4.22%` | `+4.82%` | `+4.14%` | `-1.25%` | `-3.84%` | `-2.69%` |
| `ef_ltc256 / el / 1` | `+5.04%` | `+5.37%` | `+4.23%` | `-0.92%` | `-3.32%` | `-2.53%` |
| **`ef / el / 4` (`T_ef`, no L2 hint)** | **`-2.20%`** | **`-2.10%`** | **`-1.23%`** | **`-1.38%`** | **`-3.23%`** | **`-1.27%`** |

- **Root Cause:** Every one of the `8` combinations carrying `.LTC128B` or `.LTC256B` regresses `+3.98%` to `+5.37%` on `K = 2560, 1w`; `el` alone is neutral (`0.00%` to `+0.09%`), and `u4` alone speeds up (`-0.09%` to `-1.29%`). Removing the weight L2 hint (`ef / el / u4`) beats `T_ref` on all **`12/12`** cells (`-0.95%` to `-3.23%`) and `stock` on all **`12/12`** cells (`-1.72%` to `-23.40%`).
- **Unified vs Split `1w`/`4w` Policy:** On `4w`, none of the `8` `.LTC*` variants are slower than `T_ref`. However, splitting cache policies (`ef` on `1w`, `ef_ltc256` on `4w`) improves `5120x25600 4w` and `5120x2560 4w` by at most `0.26–0.3%` while losing `~0.6–0.7%` on `2560x9728 4w`. A single unified `ef / el / u4` genome is simpler and avoids shape-specific hint regressions.

### 5.3 Independent Hardening and 31-Shape Validation of `T_ef` (`0e070b0`, `artifacts/stage_c/tstar_hardening/run_t_ef/`)

Executed in a fresh clean-tree session (`git_head = a51d950`, `git_dirty: false`, `2026-12-14T11:11:19Z` to `11:17:01Z`, `registered: false`) timing `stock`, `T_ref`, `T*`, and two builds/timings of the same `T_ef` source (byte-identical binary timed twice as `t_ef` and `t_ef_again`) across all `31` engine-dispatched shapes (`1w` and `4w`, `5` runs each).

- **Correctness & Stress (`run_t_ef/hardening/hardening.json`):** `186` parity runs (`31` shapes x `6` seeds), `2,232` parity lines, **`all_equal_to_stock: true`**, `failed: []`. Stress: `3` series of **`50,000`** chained launches for both `1w` and `4w` (`pass: true`).
- **62-Cell Comparison (`run_t_ef/summary.json`):**
  - vs `T_ref`: `T_ef` is faster on **all `62/62` `(shape, kernel)` cells** (`-0.78%` to `-9.46%`).
  - vs `stock`: `T_ef` is faster by `> 0.5%` on **`59/62` cells** (up to `-23.97%`). The three exceptions are `131072x1024 4w` (`-0.14%`, not engine-dispatched), `3072x1024 4w` (`+0.54%`, `11.70 vs 11.64 us`), and the unstable `4096x1024 4w` cell below.
  - vs `T*` on the `31` engine-dispatched shapes: faster by `> 0.5%` on **`4` shapes** (`6144x2560 1w` `-6.58%`, `32768x2560 1w` `-5.04%`, `2560x9728 4w` `-0.56%`, `4096x4096 4w` `-0.52%`); within `+/-0.5%` on **`20` shapes** (including `5120x25600 4w`: `236.19` [`236.20` repeat] vs `235.60 us`, `+0.25%`); slower by `+0.51%` to `+0.82%` on **`6` `K = 1024/2048` `4w` shapes** (`1024x3072`, `2048x2048`, `3072x1024`, `1024x2048`, `4096x2048`, `3072x2048`); plus `4096x1024 4w` (unstable).
  - **Repeatability & Unstable Cell Caveat (`4096x1024`):** On `60/62` cells, `T_ef` and `T_ef_again` agree within **`0.71%`** (`<= 0.71%`). On `4096x1024 1w`, the two readings differ by `-1.77%` (`9.23` vs `9.07 us`, still `-9.96%` / `-11.55%` vs `stock` `10.25 us`). On **`4096x1024 4w`** (Qwen3-0.6B QKV under the current host dispatch rule), timing is bimodal (`~14.1–14.3 us` vs `~15.0–15.4 us`): `T_ef` read **`15.09 us`** (first) and **`14.14 us`** (second, `-6.26%`), `stock` read `14.30 us` (vs `15.13 us` in `shapes/`), `T*` read `14.09 us` (vs `15.02 us` in `shapes/`), and `T_ref` read `15.35 us`. **Because of this bimodal jitter, neither `T*` nor `T_ef` can be reliably distinguished from `stock` on `K = 1024, 4w`.**

#### Full 31-Shape Engine-Dispatched Table (`artifacts/stage_c/tstar_hardening/run_t_ef/summary.json`, `registered: false`)

| Shape (`M x K`) | Engine | Stock (`us`) | `T_ref` (`us`) | `T*` (`us`) | `T_ef` (`us`) | `T_ef` vs Stock | `T_ef` vs `T_ref` | `T_ef` vs `T*` | Repeat Diff |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096x4096` | `4w` | 32.39 | 31.91 | 31.50 | 31.34 | -3.24% | -1.79% | -0.52% | +0.69% |
| `12288x4096` | `1w` | 93.60 | 92.39 | 91.33 | 91.06 | -2.72% | -1.44% | -0.30% | +0.04% |
| `4096x12288` | `4w` | 93.25 | 91.94 | 91.04 | 91.06 | -2.34% | -0.95% | +0.02% | +0.07% |
| `5120x5120` | `4w` | 49.90 | 49.16 | 48.60 | 48.70 | -2.41% | -0.95% | +0.20% | +0.00% |
| `17408x5120` | `1w` | 165.43 | 162.02 | 160.22 | 160.29 | -3.11% | -1.07% | +0.04% | +0.01% |
| `5120x17408` | `4w` | 164.15 | 161.81 | 160.44 | 160.53 | -2.20% | -0.79% | +0.06% | +0.01% |
| `5120x25600` | `4w` | 261.57 | 238.48 | 235.60 | 236.19 | -9.70% | -0.96% | +0.25% | +0.01% |
| `1024x3072` | `4w` | 8.17 | 7.87 | 7.71 | 7.75 | -5.08% | -1.42% | +0.54% | +0.14% |
| `2048x2048` | `4w` | 10.82 | 10.33 | 9.30 | 9.36 | -13.55% | -9.46% | +0.60% | -0.06% |
| `4096x1024` (unstable) | `4w` | 14.30 | 15.35 | 14.09 | 15.09 | +5.50% | -1.69% | +7.13% | -6.26% |
| `3072x1024` | `4w` | 11.64 | 11.84 | 11.64 | 11.70 | +0.54% | -1.15% | +0.51% | -0.24% |
| `1024x2048` | `4w` | 6.30 | 6.25 | 5.76 | 5.80 | -7.84% | -7.20% | +0.82% | -0.37% |
| `131072x1024` | `1w` | 244.07 | 243.66 | 239.10 | 238.95 | -2.10% | -1.93% | -0.07% | -0.00% |
| `4096x2048` | `4w` | 18.84 | 18.67 | 17.04 | 17.14 | -9.00% | -8.18% | +0.60% | -0.03% |
| `3072x2048` | `4w` | 14.89 | 14.48 | 13.15 | 13.22 | -11.24% | -8.71% | +0.55% | -0.05% |
| `2048x6144` | `4w` | 25.70 | 25.02 | 24.19 | 24.24 | -5.68% | -3.09% | +0.23% | -0.71% |
| `65536x2048` | `1w` | 243.30 | 242.64 | 239.33 | 239.28 | -1.65% | -1.38% | -0.02% | +0.00% |
| **`6144x2560`** | **`1w`** | 30.93 | 30.16 | 31.60 | **29.52** | -4.55% | -2.11% | **-6.58%** | +0.01% |
| `5120x2560` | `4w` | 28.48 | 27.97 | 27.51 | 27.48 | -3.54% | -1.76% | -0.12% | +0.05% |
| `2560x4096` | `4w` | 21.87 | 21.03 | 20.35 | 20.40 | -6.68% | -2.99% | +0.25% | +0.04% |
| `2560x9728` | `4w` | 48.59 | 47.29 | 46.90 | 46.64 | -4.02% | -1.37% | -0.56% | -0.07% |
| **`32768x2560`** | **`1w`** | 153.05 | 152.19 | 158.26 | **150.28** | -1.81% | -1.25% | **-5.04%** | +0.01% |
| `6144x4096` | `1w` | 48.43 | 47.17 | 46.53 | 46.51 | -3.96% | -1.39% | -0.05% | +0.00% |
| `5120x4096` | `4w` | 39.81 | 39.30 | 38.67 | 38.70 | -2.81% | -1.54% | +0.08% | +0.01% |
| `32768x4096` | `1w` | 243.91 | 242.59 | 240.03 | 240.08 | -1.57% | -1.03% | +0.02% | -0.00% |
| `7168x5120` | `1w` | 70.96 | 68.23 | 67.25 | 67.36 | -5.08% | -1.28% | +0.16% | +0.01% |
| `6144x5120` | `1w` | 61.25 | 58.71 | 57.87 | 57.99 | -5.32% | -1.23% | +0.22% | -0.00% |
| `26214x5120` | `1w` | 246.64 | 242.58 | 240.07 | 240.32 | -2.56% | -0.93% | +0.10% | +0.00% |
| `10240x5120` | `1w` | 100.64 | 97.03 | 96.03 | 96.13 | -4.48% | -0.93% | +0.10% | +0.02% |
| `9216x5120` | `1w` | 90.60 | 87.44 | 86.41 | 86.55 | -4.47% | -1.02% | +0.16% | +0.05% |
| `5120x8192` | `4w` | 77.84 | 77.04 | 76.07 | 76.25 | -2.04% | -1.02% | +0.24% | -0.13% |

#### Exploratory Per-Model Micro-Benchmark Sums (`per_model.py` / `run_t_ef/per_model.txt`)

> **Important Readout Disclaimer (`CHECKLIST.md` Rule 3 & `PREREG_STAGE_C.md` §7):** The values below are synthetic sums of chained Q4_K x Q8_1 micro-benchmarks (`layers x (QKV + O + Down)` plus row-scaled `lm_head`, excluding SwiGLU, attention, and all inter-kernel traffic, following `artifacts/stage_b_dispatch/README.md`). They are **not** end-to-end model latency or tokens/s measurements and remain exploratory until measured end-to-end.

| Model | Stock (`us`) | `T_ref` (`us`) | `T*` (`us`) | `T_ef` (`us`) | `T_ef 2nd` (`us`) | `T_ef` vs Stock | `T_ef` vs `T_ref` | `T_ef` vs `T*` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.6B` (*) | 1088 | 1108 | 1049 | 1079 | 1052 | -0.9% | -2.6% | +2.9% |
| `1.7B` | 2114 | 2075 | 1970 | 1976 | 1970 | -6.6% | -4.8% | +0.3% |
| `4B` | 4360 | 4251 | 4293 | **4173** | **4172** | **-4.3%** | -1.8% | **-2.8%** |
| `8B` | 7397 | 7281 | 7200 | 7194 | 7204 | -2.7% | -1.2% | -0.1% |
| `14B` | 12830 | 12574 | 12443 | 12456 | 12457 | -2.9% | -0.9% | +0.1% |
| `32B` | 29592 | 27809 | 27484 | 27541 | 27537 | -6.9% | -1.0% | +0.2% |

(*) **`0.6B` sensitivity to `4096x1024 4w` bimodal jitter:** Using the second reading of `T_ef` (`14.14 us` instead of `15.09 us`), the `0.6B` sum is **`1052 us`** (`-3.3%` vs `stock` `1088 us` and `+0.3%` vs `T*` `1049 us`).

> **Erratum (`Q4_K_M` Mixed-Quant Layer Audit, `7299597`):** The exploratory table above (`per_model.txt`) assumes a **hypothetical all-`Q4_K` weight layout** (`QKV + O + Down + lm_head` all `Q4_K`) and does **not** describe the actual `Q4_K_M` GGUF files (`artifacts/e2e_t_ef/plain_launches.txt`). Per direct GGUF tensor inspection of `Qwen3-0.6B-Q4_K_M`, `Qwen3-1.7B-Q4_K_M`, and `Qwen3-4B-Q4_K_M`, `Q`, `K`, `O`, `Gate`, and `Up` are `Q4_K` in every layer (`Gate + Up` use fused `k_matvec_swiglu_q4_k_q8_1`), tied `lm_head` is always `Q6_K`, and `V` + `Down` are `Q6_K` in half the layers (`14/28` in `0.6B`/`1.7B` at layers `0,1,2,5,8,11,14,17,20,23..27`; `18/36` in `4B` at layers `0,1,2,3,6,9,12,15,18,21,24,27,30..35`) and `Q4_K` in the remaining half. Thus, plain `Q4_K` matvec (changed by `T_ef`) runs **`70`** (`0.6B`), **`70`** (`1.7B`), and **`90`** (`4B`) times per decode token (excluding `lm_head`). Standalone `run_t_ef` session sums (`us`/token, still neither full decode latency nor a bound on kernel time share):

| Model (`Q4_K_M`) | Plain `Q4_K` Launches / Token | Engine Dispatch: Stock -> `T_ef` (`2nd`) | Engine Delta | Stage B Dispatch: Stock -> `T_ef` (`2nd`) | Stage B Delta |
|---|---:|---|---:|---|---:|
| `0.6B` | `70` (`28 O`, `14 Q+K`, `14 QKV`, `14 Down`) | `653.89 -> 646.13 (632.06) us` | `-1.2%` (`-3.3%`) | `508.59 -> 481.47 (479.10) us` | `-5.3%` (`-5.8%`) |
| `1.7B` | `70` (`28 O`, `14 Q+K`, `14 QKV`, `14 Down`) | `1135.14 -> 1026.46 (1023.74) us` | `-9.6%` (`-9.8%`) | `1090.22 -> 1005.71 (1003.17) us` | `-7.8%` (`-8.0%`) |
| `4B` | `90` (`36 O`, `18 Q+K`, `18 QKV`, `18 Down`) | `2731.23 -> 2600.03 (2599.99) us` | `-4.8%` (`-4.8%`) | `2688.90 -> 2553.26 (2552.92) us` | `-5.0%` (`-5.0%`) |

### 5.4 Engineering Recommendation and Host Dispatch Note

1. **Recommended Engineering Kernel (`T_ef` over `T*`):**  
   `T_ef` (`artifacts/stage_c/tstar_hardening/run_t_ef/t_ef.asm`: `wx_xds_pp`, weights `ef`, activations `el`, pointer stride `4`, loads `burst_top`, baseline micro genes) is recommended over `T*` as the single-genome engineering candidate for any future end-to-end integration test. Unlike `T*`, `T_ef` never trails `T_ref` across all `62/62` `(shape, kernel)` cells, removes `T*`'s regressions vs both `T_ref` and `stock` on real Qwen3-4B shapes (`6144x2560 1w`, `32768x2560 1w`, `-2.8%` on the `4B` sum), and matches `T*` within `0.3%` on `1.7B`, `8B`, `14B`, and `32B` sums; on `0.6B`, `T*` reads `2.9%` faster under the first reading of the unstable `4096x1024 4w` cell (`1079` vs `1049 us`) and `0.3%` faster under the second reading (`1052` vs `1049 us`).
2. **Requirement Before Upstream `llm.asm` Proposal:**  
   In line with `PREREG_STAGE_C.md` §7 and `CHECKLIST.md` Rule 3, cache-policy improvements measured on chained launches of a single kernel must be validated in-engine with inter-kernel traffic present via a separate, pre-registered end-to-end tokens/s benchmark in `llm.asm` (currently untouched at `f7b06d2`).
3. **Separate Host Dispatch Observation (`M <= 5120 -> 4w`, informational only):**  
   Under the current `llm.asm` dispatch rule, two `4w`-dispatched shapes in `run_t_ef/` run substantially faster under `T_ef` `1w`:
   - `5120x2560`: `1w` takes `24.88 us` vs `4w` `27.48 us` (`+10.44%` slower in `run_t_ef/`, and `+10.89%` in `which_gene/ef_el_u4.json`);
   - `4096x1024`: `1w` takes `9.23` (`9.07`) `us` vs `4w` `15.09` (`14.14`) `us` (`1w` is **`28.3%` to `38.8%` faster** across `stock`, `T_ref`, `T*`, and both `T_ef` reads).

---

## 6. Artifact Index and Provenance

| Artifact Path | Driver Commit | Output Commit | Registered | Purpose |
|---|---|---|---|---|
| `PREREG_STAGE_C.md`, `CHECKLIST.md` | `72be84f` | `72be84f` | Frozen / Active | Stage C pre-registration and experiment rules |
| `artifacts/stage_c/shakedown/` | `a8b961e` | `b465961` | `false` (calib) | Post-fix shakedown Pass 2 with NVML telemetry |
| `artifacts/stage_c/phase0/` | `72be84f` | `b775258` | **`true`** | Registered Phase 0 (A/A floor, `864` scan, retiming, Gate A/B) |
| `artifacts/stage_c/stock_rounds_check/run/` | `f58dcb1` | `6c9f9da` | `false` | Stock post-idle (`3/3` slow) vs back-to-back (`0/60` slow) check |
| `artifacts/stage_c/tstar_hardening/run/` | `92e4932` | `a28b920` | `false` | `T*` `186`-run parity + `3x50,000` stress + 9-shape comparison |
| `artifacts/stage_c/tstar_hardening/shapes/` | `1d8385b` | `b470e50` | `false` | `T*` vs `T_ref` vs `stock` across `31` engine shapes |
| `artifacts/stage_c/tstar_hardening/which_gene/` | `713eb59` | `f86b338` | `false` | `14`-combo x `6`-shape gene ablation isolating `.LTC128B`/`.LTC256B` |
| `artifacts/stage_c/tstar_hardening/run_t_ef/` | `a51d950` | `0e070b0` | `false` | Independent `T_ef` `186`-run parity, `3x50,000` stress, `31`-shape sweep, `per_model.txt` |
