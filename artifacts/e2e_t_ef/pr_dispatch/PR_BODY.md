## Summary

An opt-in choice of the Q4_K decode matvec by K and M. Building with `-DQ4K_DISPATCH_BY_K` (for example `make -C 00-engine/kernels/sm86/dense SASS_DEFINES=-DQ4K_DISPATCH_BY_K`) uses the four-warp kernel (`k_matvec_q4_k_q8_1_4w`) when `K >= 4096 and M >= 1536`, and the one-warp kernel otherwise. Without the define, nothing changes: the current rule stays (four warps whenever `M <= 5120`) and every build is byte-identical to `main`.

It is opt-in because it was measured on GA106 (RTX 3060) only. The crossover between the two kernels can sit elsewhere on GA102 or Ada, so the default should change only after someone measures there. The raw grid is in a comment below.

One branch of `bake_decode_matvec` in `dense/gpu_model.asm` changes, plus the sentence in `ENGINEERING.md` that describes it. Neither kernel changes, and Q6_K and Q8_0 selection are untouched.

Both kernels were timed interleaved inside every round on a grid of 90 `(M, K)` shapes: K 1024–5120, M 512–32768, 5 runs × 6 rounds × 32 iterations, median per cell, RTX 3060. The table shows how far behind the faster of the two kernels each rule leaves a cell:

| rule | mean | worst cell |
|---|---:|---:|
| default (`4w` if `M <= 5120`) | +6.44 % | +50.11 % |
| `-DQ4K_DISPATCH_BY_K` (`4w` if `K >= 4096 and M >= 1536`) | +0.10 % | +4.66 % (`2560x3584`) |

## Policy Check (`One PR = One Feature`)

PRs that bundle multiple unrelated features, include parallel research tracks, or duplicate existing directories instead of reusing shared files will be closed without merge.

- [x] **Single scope:** This PR implements one focused feature, fix, or target slice.
- [x] **Linear history:** Rebased cleanly onto latest `main` (no merge commits).
- [x] **No bloat / duplication:** No new runtime dependencies (`libc`/`libcuda`/etc.), no research tracks, and no copy-pasted directory trees.
- [x] **Untouched targets preserved:** Default builds and untouched architectures/OS paths are unaffected.

## Verification

**Default builds unchanged.** From `00-engine/kernels/sm86/dense`, `gpu_model.o` assembled without the define is byte-identical to `main` in all four flavours: default, `SSE2=1`, `-DSASS_SM120`, and `-DSASS_SM120 SSE2=1`. No other source changes, so no default build output changes.

```bash
nasm -Werror -f elf64 -I. -I../../../runtime/http-server -I../../../../shared [-DSASS_SM120] -DSSE2={0,1} -o gm.o gpu_model.asm
```

**The opt-in build.** With `-DQ4K_DISPATCH_BY_K`, `gpu_model.o` is byte-identical (`SSE2=0` and `SSE2=1`) to the object of this PR's first revision, which applied the rule unconditionally outside SM120. The checks below were run on that revision. They therefore cover the opt-in SM86 build. The run was on Linux x86-64 (i5-3570K, no AVX2; NASM 2.16.01, GNU ld 2.42, Python 3.12.3), without a GPU, from clean trees at `80a76a9` with and without the change, and every built file was hashed after each build:

```
make -C 00-engine verify-static verify-sass
  exit 0; 6 binaries checked
  {'arch': 'SM86', 'images': 2, 'host_objects': 0, 'kernels': 189, 'slots': 42689, 'errors': 0, 'warnings': 1348, 'notes': 768}
python3 -B -m unittest discover -s 00-engine/tools/sass-toolchain
  Ran 61 tests in 3.9s, OK (skipped=10)
make -C 00-engine/kernels/sm86/dense verify-sse2
  9511 instructions, 0 beyond SSE2
```

- Of the 75 files of that build, only `gpu_model.o` and the two binaries linked from it differed. In `gpu_model.o` only `bake_decode_matvec` differed: 94 instructions before, 96 after.
- The engine's CI passed on that revision: 20 of 20 checks.

**Speed of the opt-in rule.** RTX 3060 12 GB (GA106), driver 595.112.07, power limit 170 W, clocks not locked.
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

| model | decode tok/s, default → opt-in | decode time, median [interval] |
|---|---|---|
| Qwen3-0.6B-Q4_K_M | 369.6 → 394.3 | −6.46 % [−6.83, −6.41] |
| Qwen3-1.7B-Q4_K_M | 205.2 → 209.0 | −1.80 % [−1.94, −1.62] |
| Qwen3-4B-Q4_K_M | 101.4 → 101.9 | −0.54 % [−0.60, −0.46] |

- Prefill does not use this path; it moved by at most 0.05 %, and no interval excluded 0.
- Every call exited 0, with no Xid lines.

The threshold fixed before the run was 1 %. The 4B file is below it and is not claimed as a speed-up.

No other hardware or model speed claim. In particular, this is **not measured on GA102** (RTX 3090 / A40 / A6000) **or on Ada** (RTX 4090 / L40S).

**Output.** The two kernels sum in a different order. On the 12 decode shapes of these models, 22 of 24 cases (each shape with the residual add on and off) gave different output words for the same inputs, by at most 6.1e-5 absolute. On the 8 of those shapes whose kernel the opt-in rule switches, the maximum is 3.1e-5, with 0 to 195 differing words per case. Greedy IDs matched on all three models in two checks:
- 128 of 128 on the bench prompt, whose continuation is repetitive;
- 7 to 9 of 7 to 9 until EOS on a 19-token chat question.

**Conditions of the measurement.**
- **Host build.** The host CPU (i5-3570K) has no AVX2, so the end-to-end runs used an `SSE2=1` build.
- **A host-local change in both builds.** On this host the two Q6_K embedding kernels raise Xid 13 (Out Of Range Register) at register count 32, so both builds used count 34 for them. That is a separate issue and not part of this PR.
- **Older base.** The runs were on `f7b06d2`. Since then, `gpu_model.asm` changed only inside `SASS_SM120` blocks.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
