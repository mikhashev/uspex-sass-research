## Summary

On SM86, pick the Q4_K decode matvec by K and M: the four-warp kernel (`k_matvec_q4_k_q8_1_4w`) when `K >= 4096 and M >= 1536`, the one-warp kernel otherwise. Until now it was four warps whenever `M <= 5120`. One branch of `bake_decode_matvec` in `dense/gpu_model.asm` changes, plus the sentence in `ENGINEERING.md` that describes it. Neither kernel changes. Q6_K and Q8_0 selection stay as they are. SM120 keeps the current rule under `%ifdef SASS_SM120`, since nothing was measured there.

Both kernels were timed interleaved inside every round on a grid of 90 `(M, K)` shapes: K 1024–5120, M 512–32768, 5 runs × 6 rounds × 32 iterations, median per cell. The table shows how far behind the faster of the two kernels each rule leaves a cell:

| rule | mean | worst cell |
|---|---:|---:|
| current (`4w` if `M <= 5120`) | +6.44 % | +50.11 % |
| this PR (`4w` if `K >= 4096 and M >= 1536`) | +0.10 % | +4.66 % (`2560x3584`) |

## Policy Check (`One PR = One Feature`)

PRs that bundle multiple unrelated features, include parallel research tracks, or duplicate existing directories instead of reusing shared files will be closed without merge.

- [x] **Single scope:** This PR implements one focused feature, fix, or target slice.
- [x] **Linear history:** Rebased cleanly onto latest `main` (no merge commits).
- [x] **No bloat / duplication:** No new runtime dependencies (`libc`/`libcuda`/etc.), no research tracks, and no copy-pasted directory trees.
- [x] **Untouched targets preserved:** Default builds and untouched architectures/OS paths are unaffected.

## Verification

```bash
make -C 00-engine verify-static verify-sass
python3 -B -m unittest discover -s 00-engine/tools/sass-toolchain
# SM120 host object, before and after this commit (from 00-engine/kernels/sm86/dense)
nasm -Werror -f elf64 -I. -I../../../runtime/http-server -I../../../../shared -DSASS_SM120 -DSSE2=0 -o gm.o gpu_model.asm
# end to end, per model and per build
bin/asm-llm-gpu -m "$MODEL" --gpu 0 --bench-pp 512 --bench-tg 512
bin/asm-llm-gpu -m "$MODEL" --gpu 0 --bench-pp 512 --tokens --seed 42 -n 128
```

`verify-static verify-sass` and the sass-toolchain tests: RESULTS TO BE PASTED.

**Untouched targets.** With `-DSASS_SM120`, `gpu_model.o` is byte-identical before and after this commit, with `SSE2=0` and with `SSE2=1`. Without the define the object differs, as intended.

**Speed.** RTX 3060 12 GB (GA106), driver 595.112.07, power limit 170 W, clocks not locked.
- Models:

  | model | source | SHA256 |
  |---|---|---|
  | Qwen3-0.6B-Q4_K_M | unsloth | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
  | Qwen3-1.7B-Q4_K_M | unsloth | `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897` |
  | Qwen3-4B-Q4_K_M | Qwen | `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` |

- The two builds differed only in this branch.
- Calls per model: one warm-up call, then 16 balanced blocks. These were part of a four-build run (Williams-square order): the other two builds tested a kernel change that is not in this PR.
- Statistic: the median per-block ratio of decode time, with a sign-test interval (99.6 %).
- The design and a 1 % threshold were fixed before the first timed call.

| model | decode tok/s, `main` → this PR | decode time, median [interval] |
|---|---|---|
| Qwen3-0.6B-Q4_K_M | 369.6 → 394.3 | −6.46 % [−6.83, −6.41] |
| Qwen3-1.7B-Q4_K_M | 205.2 → 209.0 | −1.80 % [−1.94, −1.62] |
| Qwen3-4B-Q4_K_M | 101.4 → 101.9 | −0.54 % [−0.60, −0.46] |

- Prefill does not use this path; it moved by at most 0.05 %, and no interval excluded 0.
- Every call exited 0, with no Xid lines.

No other hardware or model speed claim. In particular, this is **not measured on GA102** (RTX 3090 / A40 / A6000), where the crossover may sit elsewhere.

**Output.** The two kernels sum in a different order. On the 12 decode shapes of these models, 22 of 24 cases (each shape with the residual add on and off) gave different output words for the same inputs, by at most 6.1e-5 absolute. On the 8 of those shapes whose kernel this PR switches, the maximum is 3.1e-5, with 0 to 195 differing words per case. Greedy IDs matched on all three models in two checks:
- 128 of 128 on the bench prompt, whose continuation is repetitive;
- 7 to 9 of 7 to 9 until EOS on a 19-token chat question.

**Conditions of the measurement.**
- **Host build.** The host CPU (i5-3570K) has no AVX2, so the end-to-end runs used an `SSE2=1` build.
- **A host-local change in both builds.** On this host the two Q6_K embedding kernels raise Xid 13 (Out Of Range Register) at register count 32, so both builds used count 34 for them. That is a separate issue and not part of this PR.
- **Older base.** The runs were on `f7b06d2`. Since then, `gpu_model.asm` changed only inside `SASS_SM120` blocks.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
