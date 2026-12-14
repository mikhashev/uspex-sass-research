# Confirmatory End-to-End Report: `T_ef` Kernels and Stage B Dispatch Rule (`llm.asm` Dense SM86)

**Registration:** `PREREG_E2E_T_EF.md` (`FROZEN` at `6a8ebd9`; originally frozen at `5e8c9b8`)  
**Driver & Analysis:** `artifacts/e2e_t_ef/three_arms.py` (`5688db0`), `artifacts/e2e_t_ef/e2e_analyze.py` (`5e8c9b8`)  
**Run Commit (`git_head`):** `6cfd264` (`git_dirty: false`) | **Output Commit:** `8f6bf7f` (`artifacts/e2e_t_ef/main_run/`)  
**Execution Window:** `2026-12-14T16:56:38Z` to `2026-12-14T17:18:08Z` (`21.5 min`)  
**Host & GPU:** Linux GPU host (host B) — NVIDIA GeForce RTX 3060 12 GB (SM86, GA106, `170 W` power limit, unlocked clocks), driver `595.112.07`, i5-3570K CPU (no AVX2/FMA), desktop display on integrated Intel HD 4000 (`i915`, `HDMI-A-3`), all RTX 3060 outputs disconnected (`X` holds `4 MiB` on the NVIDIA device without rendering).  
**Baseline Code:** `llm.asm` `00-engine/kernels/sm86/dense/` at `f7b06d2`, built with `SSE2=1` and `count 34` for both `Q6_K` embedding kernels (`artifacts/e2e_t_ef/arms/count_34.diff`, uniform across all four arms).

---

## 1. Executive Summary & Confirmatory Verdicts (`MDE = 1.0 %`, `16` Blocks)

Under the pre-registered `2x2` factorial comparison (`--bench-pp 512 --bench-tg 512`, `16` Williams-square blocks = `192` timed calls across `Qwen3-0.6B`, `1.7B`, `4B` `Q4_K_M`, Bonferroni-corrected `[r_(3), r_(14)]` `99.58 %` sign-test intervals):

1. **Stage B dispatch rule (`Arm C` vs `Arm A`, `4w` iff `K >= 4096 and M >= 1536` on SM86 `Q4_K`):**
   - **`FASTER` on `Qwen3-0.6B-Q4_K_M`**: `-6.457 %` (`[-6.825, -6.408]`), `369.56 -> 394.26 tok/s` (`+6.686 %` speedup).
   - **`FASTER` on `Qwen3-1.7B-Q4_K_M`**: `-1.802 %` (`[-1.935, -1.618]`), `205.17 -> 208.95 tok/s` (`+1.841 %` speedup).
   - **`BELOW MDE` on `Qwen3-4B-Q4_K_M`**: `-0.535 %` (`[-0.595, -0.455]`), `101.39 -> 101.91 tok/s` (`+0.513 %` speedup; non-zero reduction with interval below `0`).
2. **Candidate kernels `T_ef` (`Arm B` vs `Arm A`):**
   - **`NO EFFECT OF MDE OR MORE` on `Qwen3-0.6B-Q4_K_M`**: `+0.025 %` (`[-0.013, +0.112]`), `369.56 -> 369.14 tok/s`.
   - **`BELOW MDE` on `Qwen3-1.7B-Q4_K_M`**: `-0.898 %` (`[-1.082, -0.779]`), `205.17 -> 207.04 tok/s` (`+0.912 %`).
   - **`BELOW MDE` on `Qwen3-4B-Q4_K_M`**: `-0.650 %` (`[-0.713, -0.588]`), `101.39 -> 102.04 tok/s` (`+0.646 %`).
3. **Secondary contrasts (`[r_(4), r_(13)]` `97.87 %` intervals; no verdict carried into upstream recommendation):**
   - Combined (`D` vs `A`): `-6.919 %` (`+7.057 % tok/s`), `-2.365 %` (`+2.403 %`), `-1.157 %` (`+1.151 %`).
   - Kernel under Stage B rule (`D` vs `C`): `-0.445 %`, `-0.613 %`, `-0.628 %`.
   - Stage B rule under `T_ef` (`D` vs `B`): `-6.988 %`, `-1.481 %`, `-0.503 %`.
   - Interaction `r_j(D, C) - r_j(B, A)`: `-0.493 pp` (`[-0.666, -0.165]`), `+0.350 pp` (`[+0.118, +0.491]`), `+0.047 pp` (`[-0.071, +0.089]`).

By the registration's verdicts (`FASTER` on `0.6B` and `1.7B`), the Stage B dispatch rule was submitted as upstream PR `alesha-pro/llm.asm#349` (`e0f706d` on `80a76a9`; `20/20` upstream CI checks passing; differs from the checked diff only in comments and `ENGINEERING.md` SM89 wording, with byte-identical `gpu_model.o` across all four build flavours per `artifacts/e2e_t_ef/arms/dispatch_pr_ci_checks.txt` §7, `a142fd2`), whereas `T_ef` did not clear the pre-registered `1.0 %` MDE threshold and is **not** submitted as a standalone kernel PR.

---

## 2. Pre-Run Bring-Up, Calibration, Step 0, and First-Start Incident

1. **Host bring-up & register ceiling fix (`19a3987`, `edd98c1`):** Default `AVX2` build failed with `SIGILL` on the host i5-3570K CPU; `SSE2=1` build hung on `NVRM: Xid 13: Out Of Range Register` in `k_embed_q6_k` (`R30` at register count `32`). Raising register count `32 -> 34` on both `Q6_K` embedding kernels (`arms/count_34.diff`) across all four arms resolved the hang (`0` Xid on `--pp-serial` and batched `--bench-pp 512`; `k_gemm_q4_k_hmma_sm86` at `R127/128` runs cleanly). Arm A gave the expected answer on a fixed question under `--tokens --seed 42` (`sanity_arm_a/`, `7–9` tokens; GGUF vocabulary/BPE round-trip was not tested separately).
2. **A/A Shakedown (`849ee3c`, `shakedown_a_report.txt`):** `66` calls on Arm A (`3` models x `(1 + 10)` runs x `tg 128/512`, `0` Xid). At `--bench-tg 512`, consecutive decode diffs had median `0.07 % / 0.08 % / 0.02 %`, range `0.45 % / 0.34 % / 0.08 %`, and consecutive log-ratio SD `0.233 % / 0.125 % / 0.028 %` (`4B` reached `170 W` power cap). One `+5.0 %` spike on `0.6B tg 128` had a `68 W` prior GPU reading of unknown cause.
3. **Step 0 pre-prereg checks (`8213f25`, `0` Xid):**
   - `9`-call sanity parity (`sanity_arm_{b,c,d}/`, `sanity_compare_step0.txt`, fixed natural question, `--tokens --seed 42 -n 48`): `B == A` (`9/9`, `7/7`, `9/9`) and `D == C` strict PASS; `C vs A` and `D vs B` matched `9/9`, `7/7`, `9/9` until EOS.
   - `q81_bench --pair-bitwise` (`pair_bitwise/report.txt`, `24/24` exit `0`, `0` canary errors): `4w` vs `1w` differed in `0..1,143` words across `22/24` cases (max abs diff `7.629e-06..6.104e-05`), and `<= 3.052e-05` across `0..195` words on the `8` decode shapes switched by the Stage B rule (`K < 4096 and M <= 5120`), with identical differing-word counts and maxima on `stock` and `T_ef` packs.
4. **First-start stop before timed calls (`aebfe4f`, `main_run_first_start/`):** Stopped after `11 s` on the four `0.6B` parity calls (`0` warm-up calls, `0` timed calls, `0` Xid) because `three_arms.py` read token IDs from `stdout` rather than `Gen token IDs:` on `stderr`. Fixed in `5688db0`, verified on a `1.6 s` Arm A synthetic-prompt parity capture (`6cfd264`, `parity_setting_a/`: `512` prompt IDs + `128` gen IDs + perf block), and re-frozen at `6a8ebd9` before any timed call.

---

## 3. Confirmatory Run Records (`main_run/`, `8f6bf7f`)

- **Run integrity:** `e2e_analyze.py` exits `0` (`analysable: true`, `problems: []`); `207` calls in `calls.jsonl` (`12` parity, `3` Arm A warm-up, `192` timed across `16` Williams-square blocks `ABDC / BCAD / CDBA / DACB`, all exit `0`, all with perf blocks); `stopped: null`; `kernel_log.txt` has `5,315` lines, `0` Xid, `0` unparsed lines; NVML telemetry across timed calls ranged `42..63 C`, `119.0..170.0 W`, SM clock `1860..1927 MHz`, throttle reasons `0x0` and `0x4` (`SW_POWER_CAP`).

### 3.1 `Qwen3-0.6B-Q4_K_M.gguf` (`sha256: ac2d97712095a558...`)

| Contrast | Estimate (`r_med`) | Interval | Coverage | Verdict |
|---|---:|---|---:|---|
| `kernel`: B vs A (primary) | `+0.025 %` | `[-0.013, +0.112]` | `0.9958` | **NO EFFECT OF MDE OR MORE** |
| `rule`: C vs A (primary) | `-6.457 %` | `[-6.825, -6.408]` | `0.9958` | **FASTER** |
| `both`: D vs A (secondary) | `-6.919 %` | `[-7.078, -6.771]` | `0.9787` | `-` |
| `kernel under new rule`: D vs C (secondary) | `-0.445 %` | `[-0.571, -0.276]` | `0.9787` | `-` |
| `rule under new kernel`: D vs B (secondary) | `-6.988 %` | `[-7.135, -6.901]` | `0.9787` | `-` |
| `interaction`: `r(D,C) - r(B,A)` (secondary) | `-0.493 %` | `[-0.666, -0.165]` | `0.9787` | `-` |

| Arm | Decode ms median (min..max) | Prefill ms median | Decode tok/s | Time reduction vs A | Speed-up vs A |
|---|---:|---:|---:|---:|---:|
| A | `1385.45` (`1381.72..1390.73`) | `28.570` | `369.56` | `-` | `-` |
| B | `1387.01` (`1380.98..1392.37`) | `28.590` | `369.14` | `-0.113 %` | `-0.113 %` |
| C | `1298.62` (`1291.91..1302.60`) | `28.580` | `394.26` | `+6.267 %` | `+6.686 %` |
| D | `1294.12` (`1286.02..1298.38`) | `28.570` | `395.63` | `+6.591 %` | `+7.057 %` |

- **Prefill control (PASS):** B vs A `+0.000 [-0.210, +0.280]`; C vs A `+0.053 [-0.106, +0.279]`; D vs A `+0.000 [-0.176, +0.175]`.
- **Parity (`128` tokens, `--seed 42`):** `B = A` (`128`), `D = C` (`128`), `C = A` (`128`), `D = B` (`128`).

### 3.2 `Qwen3-1.7B-Q4_K_M.gguf` (`sha256: b139949c5bd74937...`)

| Contrast | Estimate (`r_med`) | Interval | Coverage | Verdict |
|---|---:|---|---:|---|
| `kernel`: B vs A (primary) | `-0.898 %` | `[-1.082, -0.779]` | `0.9958` | **BELOW MDE** |
| `rule`: C vs A (primary) | `-1.802 %` | `[-1.935, -1.618]` | `0.9958` | **FASTER** |
| `both`: D vs A (secondary) | `-2.365 %` | `[-2.517, -2.288]` | `0.9787` | `-` |
| `kernel under new rule`: D vs C (secondary) | `-0.613 %` | `[-0.680, -0.459]` | `0.9787` | `-` |
| `rule under new kernel`: D vs B (secondary) | `-1.481 %` | `[-1.597, -1.379]` | `0.9787` | `-` |
| `interaction`: `r(D,C) - r(B,A)` (secondary) | `+0.350 %` | `[+0.118, +0.491]` | `0.9787` | `-` |

| Arm | Decode ms median (min..max) | Prefill ms median | Decode tok/s | Time reduction vs A | Speed-up vs A |
|---|---:|---:|---:|---:|---:|
| A | `2495.49` (`2487.83..2497.77`) | `76.550` | `205.17` | `-` | `-` |
| B | `2472.93` (`2466.62..2476.38`) | `76.575` | `207.04` | `+0.904 %` | `+0.912 %` |
| C | `2450.39` (`2444.01..2454.68`) | `76.555` | `208.95` | `+1.808 %` | `+1.841 %` |
| D | `2436.94` (`2430.77..2438.43`) | `76.560` | `210.10` | `+2.346 %` | `+2.403 %` |

- **Prefill control (PASS):** B vs A `+0.020 [-0.026, +0.052]`; C vs A `-0.013 [-0.052, +0.026]`; D vs A `+0.020 [-0.091, +0.052]`.
- **Parity (`128` tokens, `--seed 42`):** `B = A` (`128`), `D = C` (`128`), `C = A` (`128`), `D = B` (`128`).

### 3.3 `Qwen3-4B-Q4_K_M.gguf` (`sha256: 7485fe6f11af2943...`)

| Contrast | Estimate (`r_med`) | Interval | Coverage | Verdict |
|---|---:|---|---:|---|
| `kernel`: B vs A (primary) | `-0.650 %` | `[-0.713, -0.588]` | `0.9958` | **BELOW MDE** |
| `rule`: C vs A (primary) | `-0.535 %` | `[-0.595, -0.455]` | `0.9958` | **BELOW MDE** |
| `both`: D vs A (secondary) | `-1.157 %` | `[-1.183, -1.131]` | `0.9787` | `-` |
| `kernel under new rule`: D vs C (secondary) | `-0.628 %` | `[-0.645, -0.596]` | `0.9787` | `-` |
| `rule under new kernel`: D vs B (secondary) | `-0.503 %` | `[-0.558, -0.461]` | `0.9787` | `-` |
| `interaction`: `r(D,C) - r(B,A)` (secondary) | `+0.047 %` | `[-0.071, +0.089]` | `0.9787` | `-` |

| Arm | Decode ms median (min..max) | Prefill ms median | Decode tok/s | Time reduction vs A | Speed-up vs A |
|---|---:|---:|---:|---:|---:|
| A | `5049.86` (`5045.63..5053.51`) | `183.025` | `101.39` | `-` | `-` |
| B | `5017.48` (`5012.95..5020.40`) | `182.725` | `102.04` | `+0.641 %` | `+0.646 %` |
| C | `5024.10` (`5019.04..5026.48`) | `182.985` | `101.91` | `+0.510 %` | `+0.513 %` |
| D | `4992.39` (`4988.50..4996.02`) | `183.035` | `102.56` | `+1.138 %` | `+1.151 %` |

- **Prefill control (PASS):** B vs A `-0.098 [-1.741, +0.055]`; C vs A `+0.027 [-2.597, +1.575]`; D vs A `-0.003 [-0.044, +1.909]`.
- **Parity (`128` tokens, `--seed 42`):** `B = A` (`128`), `D = C` (`128`), `C = A` (`128`), `D = B` (`128`).

---

## 4. Interpretation, Mandatory PR Caveats, and Next Track

1. **`BELOW MDE` vs Zero & Interaction Effects:** On `1.7B` and `4B`, `T_ef` (`-0.898 %`, `-0.650 %`) and `4B` Stage B rule (`-0.535 %`) exclude `0` at `99.58 %` coverage, meaning they reflect real decode speedups below the pre-registered `1.0 %` threshold. Interaction on `0.6B` (`-0.493 pp`) and `1.7B` (`+0.350 pp`) is non-zero: on `0.6B`, `T_ef` helps only under Stage B dispatch (`D vs C = -0.445 %`, where `1w` runs on `K = 1024, 2048, 3072`) and not under engine dispatch (`B vs A = +0.025 %`, `4w` on `K = 1024, 2048, 3072`).
2. **Pre-Freeze Launch Arithmetic vs Measured E2E:** Isolated launch sums in `PREREG_E2E_T_EF.md` §4 (`T_ef`: `-0.3 / -2.2 / -1.3 %`; rule: `-5.4 / -0.9 / -0.4 %`) did not match measured E2E effects: the `T_ef` heuristic missed both magnitude and `0.6B` sign (`+0.025 %` measured vs `-0.3 %` predicted, and smaller magnitudes `-0.898 / -0.650 %` on `1.7B / 4B`), while the Stage B rule agreed in sign across all three models but underestimated all three (`-6.457 / -1.802 / -0.535 %` measured), confirming isolated kernel sums are neither an upper nor a lower bound.
3. **Mandatory Disclaimers for the Upstream Stage B PR:**
   - **Architecture transfer & non-SM120 targets:** Measured on GA106 (`28` SMs); upstream primary SM86 target GA102 (`RTX 3090` / `A40` / `A6000`) may have a different `1w`/`4w` crossover. Because `%ifndef SASS_SM120` is the only architectural guard, the new branch is also compiled into `nvidia-ad10x` (SM89, runtime Ada detection) and `asm-llm-gpu-os` (legacy boot ISO), neither measured here. Submitted as `alesha-pro/llm.asm#349` (`e0f706d` on `80a76a9`; `20/20` upstream CI checks green); clean build/static verification (including byte-identical SM120 `75/75`, SM70 `17/17`, and bare-metal `64/64` files, plus `verify-static verify-sass`, `sass-toolchain`, and `gpu_model.o` equivalence on `e0f706d`) is recorded in `artifacts/e2e_t_ef/arms/dispatch_pr_ci_checks.txt` (§7, `a142fd2`).
   - **Parity strength:** On `--bench-pp 512 --tokens --seed 42 -n 128`, the synthetic prompt degenerates into repeating one or two tokens from token 2 or 3 (`0.6B`: 3-token cycle `197 197 322` from token 2; `1.7B`: `198 220` then `195`; `4B`: `307 84` then `198`; `parity_setting_a/`), so `128/128` synthetic parity is weaker evidence than Step 0 natural-question parity (`7–9` tokens to EOS, `sanity_compare_step0.txt`). Additionally, `1w` and `4w` differ in FP accumulation order (`<= 3.052e-05` on the `8` shapes switched by the rule, `<= 6.104e-05` across all `12`).
   - **Build conditions & base:** Measured on `SSE2=1` with host-local `count 34` (`Q6_K` embed) on `f7b06d2` (`dense/gpu_model.asm` changed only inside `SASS_SM120` blocks up to `80a76a9`).
4. **Decode Profiling & Next Target (`artifacts/e2e_t_ef/profile_decode/`, `f71d1f8`):** Paired `-DPROFILE_QMD` `SSE2=1` runs on Arms `A` vs `C` (`12` calls, `254` decode steps per engine/model, `0` Xid) match the confirmatory pattern: plain `Q4_K` matvec time drops `701.76 -> 526.71 us` (`-24.9 %`, `-6.9 %` of Arm A step) on `0.6B`, `1189.75 -> 1101.21 us` (`-7.4 %`, `-1.9 %` of step) on `1.7B`, and `2797.91 -> 2748.81 us` (`-1.8 %`, `-0.5 %` of step) on `4B`. On Arm `C`, the largest remaining kernels are fused `k_matvec_swiglu_q4_k_q8_1` (`16.54 / 29.21 / 34.74 %` of decode step across `0.6B / 1.7B / 4B`), `k_fused_qk_rope_gqa` (`25.30 / 13.04 / 9.74 %`), plain `Q4_K` (`22.28 / 23.80 / 28.83 %`), and `Q6_K` (`lm_head` `16.10 / 16.03 / 9.70 %` + `4w` `9.91 / 12.54 / 13.57 %`). Because QMD chain sequencing carries a `~1.6–2.3 us`/launch floor (`~400 us` out of `2550 us` on `0.6B`, `~500 us` out of `9587 us` on `4B`), kernel shares are upper bounds; fused `k_matvec_swiglu_q4_k_q8_1` is the top next optimization candidate (especially on `1.7B`/`4B`).
