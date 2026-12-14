# Pre-registration: Stage C method comparison on the macro-extended search space

**Status:** DRAFT, written 2026-12-14 against commit `cc3bedb`. It becomes binding when the
owner accepts the text and a commit sets this line to `FROZEN`. Every Stage C run must have the
freezing commit as an ancestor of its recorded `git_head`, and the report quotes that commit.
Changing anything below after the first Stage C GPU run makes the result exploratory
(`CHECKLIST.md`, rule 1 and rule 3).

## 1. Question

The task hypothesis: at an **equal evaluation budget**, a USPEX-style search (diverse initial
population, bounded local relaxation, niching, crossover) finds a faster correct kernel than
(1) uniform random search and (2) greedy local tuning.

The Stage B pilots could not test this: their dominant axis (`pipeline_mode`, four values) is
found by any method within a budget of 60. Stage C adds four macro axes
(`w_cache_policy`, `x_cache_policy`, `unroll_ptr_stride`, `load_placement`) and restricts the
pipeline to the two `wx_xds` variants, so that the space is large enough for the methods to
differ, *if* the new axes carry a detectable speed signal. Section 4 decides that before any
method runs.

## 2. Declared calibration (known before this registration)

- Harness A/A noise on host B (GA106): per-cell median 0.02-0.33 %; isolated single-sample
  transients up to 2.7x exist, so only medians are used.
- Cost of one evaluation through `search/`: 0.71-0.78 s.
- Stage B pilots (budget 60, three seeds per method): random, local and USPEX tied; the six
  micro axes move latency by at most about 0.35 % around the pipeline median on `5120x25600`.
- `wx_xds_pp` with all other genes at baseline: -8.8 % against stock on `5120x25600`, `4w`.
- To the author's knowledge no GPU timing of any non-default macro combination exists before
  the freeze; the shakedowns below timed only stock and the default combination.
- Shakedown, accepted by the owner, not registered: the Phase 0 GPU path (`--shakedown`) run
  twice on host B with `--require-clean`, timing only stock and the default combination, both
  declared above. Raw files are committed; the numbers below were recomputed from them.
  - First pass, code `4a1daf2`, `artifacts/stage_c/shakedown_first_pass/`: noise 0.035 %, its
    first A/A call cold (264.14 us); stock 261.41 us and default combination 238.46 us, medians
    of 5 passes. No GPU readings around the A/A calls, a recording defect fixed in `3b2dd7a`.
  - Second pass, code `a8b961e`, `artifacts/stage_c/shakedown/`: the warm-up call before the
    A/A floor took the cold time (264.15 us); noise 0.028 %, so `E` = 1.0 %; stock 261.50 us
    and default combination 238.44 us, medians of 5 passes; GPU readings around 30 of 30
    calls, source NVML.
  - Observed in the second pass: one warm stock call, right after a warm-up call, read
    264.17 us, the same time as the cold calls. A separate check on stock alone (about 25 s of
    GPU; reported, raw files not committed) found that time in about 1 of 20 warm calls and in
    every call after 6 s of idle. It has not been seen for the default combination (12 calls in
    the shakedowns, 193 evaluations of `wx_xds_pp` in Stage B). A median of 5 passes absorbs a
    single such call; the procedure is not changed for it.

## 3. Search space and fixed settings

- Space: the genome at the freezing commit, with `--pipelines wx_xds_pp,wx_xds_pp_split`.
  Macro part: 2 x 8 x 6 x 3 x 3 = 864 combinations; micro axes as defined in
  `search/genome.py` at the freezing commit.
- Primary shape and kernel: `5120x25600`, `4w`. (Chosen after the Stage B baseline was seen:
  declared, not confirmatory of the choice.)
- Harness settings for every timing in this registration: `--l2-mb 3 --iters 32 --rounds 4`,
  `regs=48`, `llm.asm` at `f7b06d2`, desktop session left running (the noise it adds is part of
  the measured A/A floor).
- Warm-up: every block of timings (the A/A floor, the scan, each re-timing pass, each
  confirmation pass) starts with one call of stock. Its timing and GPU readings are recorded
  and enter nothing. (The shakedown showed the first call after the GPU has idled is about 1 %
  slower, as large as `E`; only the first call of a block follows a non-timing step. The same
  slow time was also seen once in a warm stock call, section 2.)
- Stock is `Genome.baseline()`, built and timed through the same evaluator as every candidate.
  The upstream-built harness is used only for `--test-only`.
- GPU state (SM and memory clock, temperature, power, performance state, throttle reasons) is
  read through NVML or `nvidia-smi` before and after each harness call, outside every timed
  region, and recorded. (The open kernel module on host B exposes no GPU sensors in sysfs.) It
  is recorded only, never used to exclude, repeat or weigh a timing. The reads happen the same
  way in every phase, the A/A floor and the shakedown included, so the pause they add between
  harness calls is the same for every timing that is compared.
- Method hyperparameters as in `search/algorithms.py` at the freezing commit (USPEX: population
  8, elites 2, relaxation steps 2, niching distance 0.12; local: 8 neighbours + 4 mutations).
  They are not tuned after any Stage C data exist.
- Starting point, the same for every method: the first billed evaluation of every run is the
  default combination (the `T_ref` genome). Stock is the reference timing only; it is never a
  population member, a neighbourhood centre or a crossover parent, and no method starts from a
  genome outside the registered space.
- Budget: 300 billed evaluations per run, billed as `BudgetedEvaluator` bills at the freezing
  commit (static rejections are billed; repeated genomes and repeated binaries are not).

## 4. Phase 0: instrument checks and the informativeness gate

Run in one session, before any method run.

1. `--test-only` passes. The two kernel slices of the stock genome as built by `search/` are
   byte-identical to `artifacts/k_matvec_q4_k_q8_1_sm86.bin` and
   `artifacts/k_matvec_q4_k_q8_1_4w_sm86.bin`; otherwise Phase 0 stops. A/A floor: stock against
   stock, interleaved, 5 runs x 4 rounds (the same `--rounds 4` as every other timing).
   `noise` = the median absolute paired difference, in percent.
2. **Exhaustive macro scan.** All 864 macro combinations, micro genes at baseline values, each
   timed once, in an order shuffled with seed 20261214; stock timed after every 24 candidates.
   Then the 10 fastest, the default combination
   (`plain`, `plain`, `1`, `burst_top` on `wx_xds_pp`) and stock are re-timed in 5 shuffled
   passes. `T*` = the fastest re-timed median; `T_ref` = the default combination's re-timed
   median.
3. **Effect threshold:** `E = max(3 x noise, 1.0 %)`. (1.0 % is a choice for the owner to
   accept or change before the freeze.)
4. **Gate A (signal):** `G = (T_ref - T*) / T_ref`. If `G < E`, the macro axes carry no
   detectable signal on this shape: the comparison is **UNINFORMATIVE**, Phase 1 is not run, and
   the report says so.
5. **Gate B (power):** `q` = the fraction of the 864 scanned combinations whose scan time is
   at most `T* x (1 + E)`;
   `P = 1 - (1 - q)^300`. If `P >= 0.95`, uniform random search reaches the optimal region
   almost surely within the budget: the comparison is **UNINFORMATIVE**, Phase 1 is not run.
   (This ignores the micro axes, which random search also varies with the macro genes; random
   micro values can slow a combination or speed it up, so the direction of this approximation
   is not known. It is stated here so that it is not discovered later.)

The scan is also the positive control of Phase 1: it gives the optimum that each method's
winner is measured against.

## 5. Phase 1: the comparison (only if both gates pass)

- Methods: `random`, `local`, `uspex`. Seeds: 101, 202, 303, 404, 505, 606, 707, 808, 909,
  1010 (ten per method, thirty runs).
- **Run order: seed-outer, method order rotated per seed** (seed i runs the methods in rotation
  i mod 3), so that drift during the session does not line up with a method. The current
  `run_search.py` runs method-outer; this changes before the freeze (section 8).
- **Confirmation pass** (after all thirty runs, separate process): stock, `T_ref`, `T*` and
  every distinct winner binary, 5 passes, each pass in a fresh shuffled order. Each winner also
  passes parity at the target shape on data seeds 101, 202, 303.
- **Endpoint per run:** the winner's confirmation median `T_w`, never its search-time minimum
  (a minimum over 300 noisy timings is biased downward).
- **A winner that fails parity in the confirmation pass:** its run's endpoint is `T_ref` (the
  common start, correct by construction: the run found nothing correct better than its start).
  The run stays in the sample, so a method pays for wrong winners instead of losing those runs;
  the number of such runs per method is reported.
- **Primary test:** USPEX against random on the ten `T_w` values per method; exact one-sided
  Mann-Whitney U, alternative "USPEX is faster", `p < 0.05`.
- **Primary rule:**
  - **SUPPORTED** if `p < 0.05` and `median(T_w random) - median(T_w uspex) >= E x T_ref`
    (the same base as gate A).
  - **NOT SUPPORTED** otherwise, with both gates passed.
  - **UNINFORMATIVE** if either of the two compared methods has fewer than 8 runs with an
    endpoint (the exact test cannot reach `p < 0.05` on very small samples; only a second device
    fault under section 6 removes a run).
  - If random is faster by the same rule, report it as such.
- **Secondary, reported, not part of the verdict:** local against random, same test; regret
  `(T_w - T*) / T*` per run; the curve of best-so-far against billed evaluations per method.
- **Kernel goal (separate verdict):** the best confirmed winner against stock in the same
  confirmation pass, threshold 2.0 % (task rule `max(3 x noise, 2.0 %)`); stress 5000 on it.

## 6. Failures and exclusions

- A rejected candidate (static, parity, timeout) is billed and stays in the trace.
- A run that aborts on a device fault is repeated once with the same seed; a second abort is
  recorded and the run is excluded, and the report counts it.
- No run is repeated, dropped or re-timed because its result looks wrong. Single samples are
  never used; medians only.

## 7. Threats to validity, stated in advance

- Cache-policy gains measured in chained launches of one kernel may not transfer to the engine,
  where other kernels run between matrix-vector products and change cache state. No claim about
  model speed is made from Stage C; an upstream proposal requires an end-to-end tokens-per-second
  measurement of the final candidate, registered separately.
- One shape, one kernel, one GPU: the verdict holds for `5120x25600`, `4w`, GA106 only.
- The display server shares the GPU; its effect is inside the measured noise floor.

## 8. Changes required before the freeze

1. `search/run_search.py`: seed-outer run order with rotated methods, recorded in the summary;
   `run.log` that captures stdout and stderr and records the real exit status, also after an
   exception; the device-fault retry of section 6.
2. `search/algorithms.py`: `local` and `uspex` currently start from `Genome.baseline()`
   (pipeline `baseline_w_pp`) even when that pipeline is excluded, so they spend evaluations and
   draw crossover parents outside the space; start every method as section 3 says.
3. `search/evaluator.py`: the multi-seed parity check runs at the target shape.
4. A Phase 0 script (A/A floor, exhaustive macro scan, re-timing, both gates), whose output
   states which gate decided.
5. A confirmation-pass script as in section 5.
6. The analysis script that prints the verdict, with the rule text of section 5 quoted verbatim.

## 9. Time estimate (host B)

Phase 0: about 20-30 minutes (864 x about 0.75 s, plus stock interleaving and re-timing).
Phase 1: about 2 hours (30 runs x 300 x about 0.75 s). Confirmation: about 15 minutes.
