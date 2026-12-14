# Stage B/C Hardware Evaluation Report and Go/No-Go Verdict

**Target Hardware:** NVIDIA RTX 3060 12 GB (SM86, GA106, `360.05 GB/s` spec, `344.6 GB/s` empirical peak)  
**Target Kernels:** `k_matvec_q4_k_q8_1` (`1w`) and `k_matvec_q4_k_q8_1_4w` (`4w`) (`160 B/block` planar Q4_K x paired Q8_1 `dp4a`)  
**Primary Scheduling Shape:** `5120x25600` (`4w`, Qwen3-32B Down projection; stock kernel-only efficiency `87.5%` after `1.60 us` launch turnaround)  
**Upstream Reference:** `llm.asm` verified unmodified (`f7b06d2`)

---

## 1. Executive Go/No-Go Verdict

| Track | Verdict | Summary |
|---|---|---|
| **Kernel Optimization Goal** | **STRONG GO (PASS)** | Native `wx_xds_pp` (`artifacts/stage_b_candidates/native/wx_xds_pp/candidate_kernels.asm`, zero host/QMD changes, `regs=48`, max GPR `R43`) reduces `5120x25600` (`4w`) latency by **-8.8%** (`261.54 us -> ~238.5 us`, `4.4x` above the `2.0%` target bar), cuts `1w` long-K shapes by **-12.9% to -18.5%**, and reduces total matvec + `lm_head` per-token time on **Qwen3-32B by -6.0%** while remaining **100% bit-equal to stock** across all 2,232 hardening parity rows and `3 x 50,000` stress runs. |
| **USPEX vs. Random/Local Hypothesis** | **NEGATIVE / NUANCED IN CURRENT SEARCH SPACE** | Across **1,080** native hardware evaluations (`budget=60`, 3 seeds x 3 methods on `5120x25600 4w` and `10240x5120 1w`, 0 rejections), `random`, `local`, and `uspex` tie within measurement noise (`+9.75% / +9.81% / +9.77%` on `4w`; `+3.73% / +3.95% / +3.87%` on `1w`). The SM86 memory-bound landscape is step-dominated by macro pipeline structure (`baseline_w_pp < x_pp < wx_xds_pp`), whereas the six micro-scheduling genome dimensions shift `5120x25600` latency by `<= 0.3%` around the pipeline median (and up to `~1.5 pp` only on small shapes such as `2048x2048`). |
| **Host Dispatch Policy (`1w`/`4w`)** | **SEPARATE HIGH-IMPACT FINDING** | The existing host rule (`4w` while `M <= 5120`) mis-selects on `K` rather than `M`, incurring `6.5%` mean oracle regret across 90 grid cells (up to `50%`), **-15.9%** on Qwen3-0.6B, and **-1.6% to -4.3%** on fused QKV of 8B/14B/32B. Switching to `4w iff K >= 4096 and M >= 1536` reduces mean oracle regret from `6.5%` to `0.1%`. |

---

## 2. Kernel Pipeline Comparison on Hardware (`regs=48`)

All pipelines below run under the exact engine QMD configuration (`regs=48`, same-session comparisons against stock `q81_bench`, medians of `5 runs x 6 rounds x 2 samples`, `artifacts/stage_b_candidates/native/summary.json`):

| Shape (`M x K`) | Stock `1w` (`us`) | Stock `4w` (`us`) | `x_pp` `1w / 4w` | Native `wx_xds_pp` `1w / 4w` | Native `wx_xds_pp_split` `1w / 4w` |
|---|---:|---:|---:|---:|---:|
| `2048x2048` | 10.10 | 10.81 | -3.2% / -0.4% | -6.1% / -4.1% | -6.0% / -4.4% |
| `1024x3072` | 7.38 | 8.17 | -1.5% / -0.6% | -1.7% / -2.9% | -1.6% / -2.8% |
| `4096x4096` | 33.20 | 32.39 | -1.6% / -0.9% | -3.4% / -1.5% | -3.4% / -1.6% |
| `12288x4096` | 93.56 | 92.14 | -0.5% / -0.3% | -1.3% / -0.5% | -1.3% / -0.5% |
| `5120x5120` | 51.37 | 49.87 | -1.2% / -0.8% | -3.8% / -1.4% | -3.9% / -1.5% |
| `17408x5120` | 165.25 | 161.84 | -1.1% / -0.2% | -2.0% / -0.4% | -2.0% / -0.4% |
| `4096x12288` | 107.39 | 93.20 | -7.4% / -0.4% | **-12.9%** / -1.4% | -12.9% / -1.4% |
| `5120x17408` | 202.70 | 164.15 | -8.3% / -0.7% | **-18.5%** / -1.5% | -18.6% / -1.5% |
| **`5120x25600`** | **291.92** | **261.54** | -7.0% / **-5.6%** | **-14.6%** / **-8.8%** | -14.6% / **-8.8%** |

**Key structural observations (`artifacts/stage_b_candidates/README.md`):**
- Native `wx_xds_pp` double-buffers weights (`W`), quantized activations (`X`), and activation scale pairs (`Xds`) inside the 48-register budget by placing Stage B header loads in dead prologue/epilogue pair `R14:R15` and keeping a single `S_LDG_E_128 R24, R12, 0` (`max GPR = R43`, leaving `R44:R45` free).
- Comparing native single-`LDG.E.128` against the two-`LDG.E.64` split-header refit (`artifacts/stage_b_candidates/native/versus_split/`) shows identical wall-clock performance within `0.05 us` (`0.15%`) across all 9 shapes: execution is strictly memory-latency bound, not issue-slot bound.
- Across all 31 Qwen3 engine shapes (`artifacts/stage_b_candidates/refit/engine_shapes.json`), `wx_xds_pp` is faster on 29 of 31 shapes, including `-3.4% to -4.8%` on `6144..10240 x 5120` (`1w`), `-1.0% to -2.0%` on mid/large cells, and `-8.8%` on `5120x25600` (`4w`). Model-level per-token `matvec + lm_head` deltas:
  - **Qwen3-32B:** `-6.0%` (`29,586 -> 27,816 us`)
  - **Qwen3-4B:** `-2.4%` (`4,359 -> 4,254 us`)
  - **Qwen3-14B:** `-2.0%` (`12,827 -> 12,574 us`)
  - **Qwen3-1.7B:** `-1.9%` (`2,122 -> 2,082 us`)
  - **Qwen3-8B:** `-1.5%` (`7,407 -> 7,293 us`)
  - **Qwen3-0.6B:** `+0.4%` (`1,112 -> 1,117 us`; small-K QKV `4096x1024` is `+2.9%` slower)

---

## 3. Native Search Comparison (`search.run_search` Directly on RTX 3060)

Results from `artifacts/stage_b_search_native/README.md` (540 evaluations per kernel family + 60-eval control run = 1,140 evaluations total, `budget=60`, seeds `101, 202, 303`):

### A. Primary Target `5120x25600` (`4w`, `search` baseline = `264.33 us`, session stock = `261.46 us`)

| Method | Timed / Total | Parity / Timeout Rejects | Median Winner Speedup (vs Search Baseline) | Best Latency (`us`) | Same-Session Gain vs Stock |
|---|---:|---:|---:|---:|---:|
| `random` | 180 / 180 | 0 / 0 | +9.75% | 238.54 - 238.60 | **-8.7%** |
| `local` | 180 / 180 | 0 / 0 | +9.81% | 238.33 - 238.44 | **-8.8%** |
| `uspex` | 180 / 180 | 0 / 0 | +9.77% | 238.42 - 238.61 | **-8.7% to -8.8%** |

Pipeline breakdown across all 540 `4w` evaluations:
- `baseline_w_pp` (`n=116`): `+0.35%` to `+1.18%` (median `+0.85%`)
- `x_pp` (`n=120`): `+5.78%` to `+6.75%` (median `+6.26%`)
- `wx_xds_pp` (`n=193`): `+9.56%` to `+9.84%` (median **`+9.71%`**)
- `wx_xds_pp_split` (`n=111`): `+9.56%` to `+9.80%` (median **`+9.69%`**)

### B. `1w` Engine Cell `10240x5120` (Qwen3-32B QKV, `search` baseline = `101.30 us`, session stock = `100.59 us`)

| Method | Timed / Total | Rejects | Winner Speedup (vs Search Baseline) | Same-Session Gain vs Stock (`1w`) |
|---|---:|---:|---:|---:|
| `random` | 180 / 180 | 0 | +3.66% to +3.76% | **-3.4%** |
| `local` | 180 / 180 | 0 | +3.93% to +4.00% | **-3.6%** |
| `uspex` | 180 / 180 | 0 | +3.84% to +3.88% | **-3.5% to -3.6%** |

---

## 4. SM86 Hardware Invariants Discovered During Stage B

Two previously undocumented SM86 hardware failure modes were isolated, proven on silicon, and codified as hard gates in `search/emitter.py` (`REG_CAP` and `BAR_VISIBILITY`):

1. **QMD `REGISTER_COUNT n` Reserves `R(n-2)` and `R(n-1)` on SM86 (`scripts/reg_probe.py`):**
   - Launching with `REGISTER_COUNT=48` exposes only `R0..R45`. Reading or writing `R46` or `R47` (even inside a predicated-off block or single prologue `MOV`) hangs the launch indefinitely until host timeout. Raising `REGISTER_COUNT=56` unlocks `R46..R47`, at a `-7.5%` throughput cost on long `1w` shapes (`-26%` on `1024x3072`).
   - Enforced statically via `R < 46` in `verify_ir_static`, with all 4 pipeline modes fitting inside `R0..R43`.

2. **Scoreboard Barrier Visibility Stall (`stall >= 2` Before `WAIT`):**
   - Pre-fix GPU pilots (`artifacts/stage_b_search_fitted/`) suffered **197 / 1,080 (`18%`)** parity failures exclusively at bench scales (`128x12288` or `5120x17408`), while passing all fixed cases up to `5x1024` and CPU `emu_dp4a`.
   - Forensic analysis showed `TP=197, FP=0, FN=0, TN=883`: every failing genome placed an `LDG` setting `rd_bar=0` with `stall=1` directly before `S_IMAD_WIDE ... CTRL_WAIT(1, 1)` in pointer-advance code (`4w` skips multi-iteration loop execution at `K=1024`). Enforcing `stall >= 2` on the final load preceding `_emit_advance` (`ensure_bar_ready=True`) and checking `BAR_VISIBILITY` in `verify_ir_static` eliminated all bench-scale parity rejections (`0 / 1,140` in native runs).

---

## 5. Known Caveats & Operational Notes

- **Small-shape regression:** `3072x1024` (`+3.4%`) and `4096x1024` (`+2.9%`) regress slightly under `wx_xds_pp`, giving `+0.4%` net on Qwen3-0.6B matvec + `lm_head`. Keep existing pipeline on ultra-small shapes if 0.6B latency is critical, or combine with the `K`-axis dispatch fix (which recovers `-15.9%` on 0.6B overall).
- **Single-sample transient:** 1 of 1,140 evaluations (`random_seed101` eval 17 on `10240x5120 1w`) read `112.49 us` during search vs `97.30 us` upon isolated re-timing; isolated candidate validation (`hw_candidate.py`) and hardening (`harden_candidate.py`) are mandatory before promotion.
- **Within-process baseline offset:** Search's standalone self-baseline read `264.33 us` during pilot loops vs `261.41 - 261.85 us` in standalone/same-session table runs; always cite same-session stock deltas (`-8.8%`) as the primary metric.
- **No upstream changes applied:** `llm.asm` remains clean at `f7b06d2`. Upstream integration and dispatcher updates await repository-owner review.

---

## 6. Verification & Reproduction

- Offline suite: `python -m unittest discover -s search -v` (`9/9 OK`, verifying byte-exact baseline matching, static IR gates, `nvdisasm -b SM86 -raw`, `check_fixed_latency`, `check_wait_before_read`, `audit_sass`, `emu_dp4a`, timeout recovery, and CLI mock search) and `python -m unittest discover -s scripts -v` (`17 OK`, 1 Linux-only skip on Windows).
- Hardware pipeline & hardening commands (run on RTX 3060 host):
  - `python3 scripts/hw_pipelines.py --out harness/build/native`
  - `python3 scripts/harden_candidate.py artifacts/stage_b_candidates/native/wx_xds_pp/candidate_kernels.asm --out harness/build/native/wx_xds_pp`
  - `python3 -m search.run_search --mode gpu --methods random,local,uspex --seeds 101,202,303 --budget 60 --shape 5120 25600 --variant 4w --out-dir harness/build/search_native`
