# Pre-registration: end-to-end decode check of the candidate kernels and the dispatch rule

**Status:** FROZEN, 2026-12-14 (re-frozen before any timed call after driver parser fix; owner accepted `MDE = 1 %` and 16 blocks; driver at `5688db0`). Every timed call of this check must have
the freezing commit as an ancestor of the recorded `git_head`. Changing anything below after the
first timed call makes the result exploratory (`CHECKLIST.md`, rules 1 and 3).

## 1. Question

In the `llm.asm` dense SM86 engine, on this host, does decode get faster end to end:

- **(kernel)** when the two plain `Q4_K` matvec kernels are replaced by those of `T_ef`
  (`wx_xds_pp / ef / el / u4 / burst_top`, `STAGE_C_REPORT.md` §5.4), and
- **(rule)** when the engine's `Q4_K` dispatch rule (`4w` when `M <= 5120`) is replaced by the rule
  of Stage B (`4w` when `K >= 4096 and M >= 1536`, otherwise `1w`)?

Each by at least the minimum effect in §4, on three models. Nothing here is about kernel
mechanisms, cache behaviour, or models and hosts not listed in §2.

## 2. What is fixed

**Host.** The Ubuntu node: RTX 3060 12 GB (GA106, SM86), driver `595.112.07` (open kernel
module), default power limit 170 W, clocks not locked; CPU i5-3570K (no AVX2/FMA). The display
is attached to the integrated Intel HD 4000 (`i915`, `HDMI-A-3`); all RTX 3060 outputs are
disconnected (the X server holds 4 MiB on the NVIDIA device without rendering the display on it).
Nobody uses the desktop during the run (shared CPU/RAM), and the GPU readings around every call
are recorded (`gpu_telemetry`, recorded only, never used to drop a call).

**Engine builds.** All four from the engine at `f7b06d2` in a separate clone, built with
`make -C 00-engine/kernels/sm86/dense BUILD=build/sse2 SSE2=1`, all with the same host change:
register count 34 for the two `Q6_K` embedding kernels (`artifacts/e2e_t_ef/arms/count_34.diff`;
without it the engine stops on this host with Xid 13, `artifacts/e2e_t_ef/hang/`). Binaries
and kernel packs by sha256, from `artifacts/e2e_t_ef/arms/builds.txt`:

| arm | kernels | dispatch rule | `asm-llm-gpu` sha256 | `kernels_sm86.o` sha256 |
|---|---|---|---|---|
| A | stock | engine | `8110490182dea34b…` | `8e954896c39cdac3…` |
| B | `T_ef` | engine | `7a1eeb5dcf268977…` | `5c6abbb12fe288bb…` |
| C | stock | Stage B | `f2d354e7fe67bdb5…` | `8e954896c39cdac3…` |
| D | `T_ef` | Stage B | `0867468972056dba…` | `5c6abbb12fe288bb…` |

The `T_ef` kernels in B and D are byte-equal to the harness objects (`builds.txt`, graft
check). A build whose hash differs from this table is not this registration.

**Models.** Three files, all `Q4_K_M`, by sha256:

| file | source | sha256 |
|---|---|---|
| `Qwen3-0.6B-Q4_K_M.gguf` | `unsloth/Qwen3-0.6B-GGUF` @ `50968a4468ef` | `ac2d97712095a558…` |
| `Qwen3-1.7B-Q4_K_M.gguf` | `unsloth/Qwen3-1.7B-GGUF` @ `d7f544eead69` | `b139949c5bd74937…` |
| `Qwen3-4B-Q4_K_M.gguf` | `Qwen/Qwen3-4B-GGUF` @ `bc640142c66e` | `7485fe6f11af2943…` |

In these files the plain `Q4_K` kernel runs 70, 70 and 90 times per decode token (Q+K or Q+K+V,
O, and Down in the layers where V and Down are `Q4_K`; `artifacts/e2e_t_ef/plain_launches.txt`
@ `7299597`). The head is `Q6_K` and does not use it.

**What one timed call is.** `asm-llm-gpu -m <model> --gpu 0 --bench-pp 512 --bench-tg 512`.
The engine times, with its own clock (`sys_clock_ns`, `main.asm` at `f7b06d2`):
- *prefill*: the batched prefill of 512 synthesized prompt tokens, including the logits and
  argmax of the first generated token;
- *decode*: the loop of 512 single-token forwards after it, greedy, not stopping at EOS.

Model loading and graph baking are outside both. The driver reads both from the perf block on
stderr.

## 3. Procedure

Driver: `artifacts/e2e_t_ef/three_arms.py` with the changes of §6, run once:

```
three_arms.py --arm A=<A> --arm B=<B> --arm C=<C> --arm D=<D> --models <dir>
              --names Qwen3-0.6B-Q4_K_M.gguf,Qwen3-1.7B-Q4_K_M.gguf,Qwen3-4B-Q4_K_M.gguf
              --blocks 16 --bench-pp 512 --bench-tg 512 --parity-tokens 128 --parity-seed 42
              --gpu 0 --require-clean --out-dir artifacts/e2e_t_ef/main_run
```

Per model, smallest first:

1. **Parity.** One call of each arm outside the bench, on the bench's synthesized prompt,
   `--tokens --seed 42 -n 128`. The criterion was written before any arm but A was called
   (`artifacts/e2e_t_ef/README.md` @ `c34e856`):
   - **held:** B equal to A and D equal to C, token for token. Otherwise the run stops (§5);
   - **recorded, not held:** the common prefix of C against A and of D against B. The rule
     moves shapes from the four-warp kernel to the one-warp kernel, which sum in another
     order.
2. **Warm-up.** One timed call of arm A, recorded and in no table.
3. **Sixteen blocks.** One timed call of each arm per block. The order turns through the
   Williams square ABDC, BCAD, CDBA, DACB: each arm once in each place, and each ordered pair of
   neighbours once per four blocks, four times over. The driver refuses to start if the orders are not balanced.

Every call is recorded with its exit code, wall time, perf block and GPU readings in
`calls.jsonl`, failed calls included. The kernel log (`journalctl -k`) is recorded from before
the first call to after the last. Expected GPU time: about 23 minutes (shakedown: 2.6, 5.2 and
10.9 s a call at these settings).

## 4. Analysis (`artifacts/e2e_t_ef/e2e_analyze.py`, committed before the run)

Per model and block `j`, for arm X against arm Y:
`r_j = 100 * ln(decode_ms[X, j] / decode_ms[Y, j])`, about the percent difference in decode
time. The estimate is the median of the 16 `r_j`. The interval is distribution-free, from the
order statistics of the 16 values (sign-test interval):
- **primary**, `[r_(3), r_(14)]`, coverage 99.58 %. That is at least `1 - 0.05/6`: Bonferroni
  over the six primary contrasts;
- **secondary**, `[r_(4), r_(13)]`, coverage 97.87 %.

**Primary contrasts, six:** per model, *kernel* = B against A, and *rule* = C against A.

**Secondary, reported, no verdict carried into a recommendation:** D against A (both
together); D against C (kernel under the new rule); D against B (rule under the new kernel);
the interaction, the median over blocks of `r_j(D, C) - r_j(B, A)`, with the secondary interval.

**Minimum effect `MDE = 1 %` of decode time,** chosen by the owner.

**Verdict of a primary contrast:**

| verdict | condition |
|---|---|
| FASTER | interval entirely below 0 and estimate `<= -MDE` |
| SLOWER | interval entirely above 0 and estimate `>= +MDE` |
| BELOW MDE | interval excludes 0, and the estimate is within `(-MDE, +MDE)` |
| NO EFFECT OF MDE OR MORE | interval holds 0 and lies inside `(-MDE, +MDE)` |
| INCONCLUSIVE | anything else |

The five rows are exclusive and are applied in this order.

**Negative control: prefill.** Per the engine's source (`artifacts/e2e_t_ef/README.md`), the
batched prefill launches neither the plain `Q4_K` kernel nor the dispatcher that B, C and D
change. For B, C and D against A, the same statistic on `prefill_ms` is computed. If its
secondary interval excludes 0 and its estimate is beyond ±1 %, that model's decode verdicts are
reported as **COMPROMISED** (still reported, not dropped).

**Reported for every contrast, whatever the verdict:**
- all 16 `r_j`;
- the time reduction `(1 - t1/t0) * 100 %` and the speed-up `(t0/t1 - 1) * 100 %`, from the
  median times;
- tokens per second;
- the GPU readings.

No call is dropped for its value.

**Can the test give the answer it is looking for (rule 5).** Two questions.

*Can the noise hide an effect of `MDE`?* The A/A shakedown on arm A at these settings
(`shakedown_a_tg512/`, `849ee3c`) gives a standard deviation of the difference of consecutive
calls of 0.23 %, 0.13 % and 0.03 % of decode time on the three models. An effect of 1 % is more
than four of those on every model, so sixteen blocks with a sign-test interval can place it on
one side of 0. An effect of 0 can land inside ±1 % on every model.

*Can the effect reach `MDE` at all?* The plain `Q4_K` launches of a decode token, timed one by
one in the harness (`plain_launches.txt` @ `7299597`), set against the measured decode time per
token of arm A (1385.95, 2494.89 and 5047.90 ms for 512 tokens: 2707, 4873 and 9859 µs):

| contrast | 0.6B | 1.7B | 4B |
|---|---:|---:|---:|
| kernel, B against A (654 → 646, 1135 → 1026, 2731 → 2600 µs) | −0.3 % | −2.2 % | −1.3 % |
| rule, C against A (654 → 509, 1135 → 1090, 2731 → 2689 µs) | −5.4 % | −0.9 % | −0.4 % |

That is arithmetic on launches timed alone, as if their whole difference carried into decode.
It is not a bound in either direction, and nothing below depends on it. It is written here so
that a verdict of BELOW MDE or NO EFFECT on the contrasts whose arithmetic is under 1 % is not
read as a surprise. FASTER is within reach of the arithmetic for the kernel on 1.7B and 4B and
for the rule on 0.6B only.

## 5. Stops and failures

- **Parity held criterion fails** (B ≠ A or D ≠ C): stop before the timed blocks of that model,
  report, no timing verdict for any model after it.
- **Any Xid line** in the kernel log during the run, **or any call that exits non-zero or prints
  no perf block:** stop. The run is invalid. Report what was recorded; no retry under this
  registration.
- **A block cannot be completed:** the run is invalid; there is no partial-block analysis.

## 6. Before the freeze

1. **Step 0, done** (`5c5548a`, `8213f25`; 0 Xid lines in its window):
   - nine parity calls on the fixed question: B equal to A and D equal to C on all three models,
     as held. C against A and D against B also gave the same ids, 7 to 9 tokens on one
     question;
   - the harness pair mode: within one kernel pack, the four-warp and the one-warp kernel
     give different output words on 22 of 24 cases (12 shapes x `add_res` 0/1), by at most
     6.1e-5 absolute (the magnitudes of the words were not recorded); the stock and the `T_ef`
     packs give the same counts and maxima in all 24. So C against A and D against B stay recorded, not held (§3).
2. **`three_arms.py` at `5688db0`** has the stops of §5, keeps the kernel log, orders the models
   smallest-first regardless of `--names` order, parses only `Gen token IDs:` from `stderr`
   (storing `prompt_ids` and saving `parity_<arm>_<model>.stderr.txt`), takes `--require-clean`
   (refusing unless this registration reads `FROZEN` and every arm's binary and `kernels_sm86.o`
   sha256 prefixes match the table in §2), and defaults `--bench-tg` to 512. It is covered by
   `test_three_arms.py` (10 tests on real Step 0 `stderr` records and a stand-in engine), and its
   records are the format `e2e_analyze.py` reads (`kind`, `model`, `block`, `arm`, `returncode`,
   `perf`; `token_ids` for parity; `stopped` in `summary.json`).
3. The analysis script implementing §4: `artifacts/e2e_t_ef/e2e_analyze.py`, with tests on
   synthetic runs of known effect (`test_e2e_analyze.py`: the interval ranks for 12 and 16 blocks, every
   verdict, one wild call, the prefill control, the interaction, a failed call, the held parity,
   timed calls without parity, a stop of the driver).
   The report quotes its output; reviewers check it before the freeze.
4. The owner accepts the text. `MDE = 1 %` and sixteen blocks were chosen by the owner on
   2026-12-14, before any timed call of B, C or D.
5. **First start before timed calls** (`aebfe4f`, `artifacts/e2e_t_ef/main_run_first_start/`):
   started on `5e8c9b8`, stopped by the driver after 11 s during the four 0.6B parity calls
   (0 warm-up calls, 0 timed calls, 0 Xid lines) because `three_arms.py` read token IDs from
   `stdout` instead of `Gen token IDs:` on `stderr`. Fixed in `5688db0` without changing any
   measurement, `MDE`, block count, or analysis rule.

## 7. What this does not show

- **Other hosts or builds.** The default AVX2 build of the engine does not run on this CPU. The
  SSE2 build with the count-34 change is not the engine's release build. GA106 is not in the
  engine's list of tested GPUs. Absolute tokens per second are not comparable to the engine's
  published numbers.
- **Other models, quantisations, contexts or prompts.** Decode here is from context 512 to 1024
  on a synthesized prompt.
- **The share of decode time spent in the changed kernel.** It is not measured here; the
  engine's `PROFILE_QMD` build could measure it, separately. No Amdahl prediction is checked.
- **Why any difference occurs.** Cache and mechanism claims stay hypotheses
  (`CLAIMS_REGISTRY.md`).
- **Correctness beyond parity.** Correctness beyond the parity calls and the Stage C hardening
  is not tested. A PR to the engine also needs the four load forms in the gate's table
  (`artifacts/e2e_t_ef/graft/`).
