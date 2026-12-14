# sm86/dense: choose the Q4_K decode matvec by K and M

## What changes

One branch of `bake_decode_matvec` in `00-engine/kernels/sm86/dense/gpu_model.asm`, and the
sentence in `ENGINEERING.md` that describes it.

- **SM86, `Q4_K` decode matvec:** the four-warp kernel (`k_matvec_q4_k_q8_1_4w`) is used when
  `K >= 4096 and M >= 1536`; otherwise the one-warp kernel (`k_matvec_q4_k_q8_1`). Before:
  four warps whenever `M <= 5120`.
- **Unchanged:** SM120 keeps the previous rule, and its host object is byte-identical (checked
  below). `Q6_K` and `Q8_0` selection are unchanged. Neither kernel is changed, and no fused
  Gate/Up path is affected.

## Why

The two kernels were timed on a grid of 90 `(M, K)` shapes, `K` from 1024 to 5120 and `M` from
512 to 32768. Both kernels were interleaved inside every round: 5 runs × 6 rounds × 32
iterations, median per cell, RTX 3060. The rule is the one chosen on an earlier grid of the
same shapes; it was not refitted to this one. The table gives how far each rule leaves a cell
behind the faster of the two kernels:

| rule | mean | worst cell |
|---|---:|---:|
| previous (`4w` if `M <= 5120`) | +6.44 % | +50.11 % |
| this PR (`4w` if `K >= 4096 and M >= 1536`) | +0.10 % | +4.66 % (`2560x3584`) |


## End-to-end measurement

The measurement was registered in advance. Design, minimum effect and analysis were fixed in a
frozen document before the first timed call, and nothing was changed after it.

- **Comparison:** stock engine against stock + this rule. Both builds were identical except for
  this branch.
- **Models:** `Qwen3-0.6B`, `Qwen3-1.7B` and `Qwen3-4B`, all `Q4_K_M`.
- **Command:** `asm-llm-gpu -m <model> --gpu 0 --bench-pp 512 --bench-tg 512`.
- **Calls:** 16 blocks per model, with the call order balanced across blocks (Williams square,
  carried over from a four-arm design). There was one warm-up call per model, and no call was
  dropped.
- **Statistic:** per block, `r = 100 ln(t_rule / t_stock)` of decode time; the median, with a
  distribution-free sign-test interval at 99.6 % coverage (Bonferroni over six primary tests).
- **Decision rule:** fixed beforehand. **FASTER** means the interval lies below 0 and the
  estimate is at least 1 % (the pre-chosen minimum effect).

| model | decode tok/s, stock → this rule | r, median [interval] | verdict |
|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 369.6 → 394.3 (+6.7 %) | −6.46 [−6.83, −6.41] | FASTER |
| Qwen3-1.7B-Q4_K_M | 205.2 → 209.0 (+1.8 %) | −1.80 [−1.94, −1.62] | FASTER |
| Qwen3-4B-Q4_K_M | 101.4 → 101.9 (+0.5 %) | −0.54 [−0.60, −0.46] | below 1 % |

On 4B the effect is nonzero but smaller than the threshold chosen before the run.

- **Negative control:** batched prefill does not use this path. Prefill moved by at most 0.05 %
  (median), and no interval excluded 0.
- **Run health:** all calls exited 0, and the kernel log shows no Xid lines.

## Numerics

The two kernels sum in a different order. On the 12 shapes these three models use, the same
inputs gave different output words in 22 of 24 cases (12 shapes × residual add on/off). The
largest absolute difference was 6.1e-5; the magnitudes of the outputs were not recorded.

Greedy `--tokens --seed 42` output was identical with and without this rule on all three
models in both checks:
- a 19-token chat question: 7 to 9 tokens until EOS;
- the synthetic bench prompt: 128 of 128 tokens. Its continuation is repetitive, so this is the
  weaker of the two checks.

Longer, real prompts may diverge after near-ties, as the porting notes already describe for
other summation-order changes.

## Limits: please re-measure on your hardware

- **One GPU only:** RTX 3060 12 GB (GA106, 28 SMs), driver 595.112.07, power limit 170 W,
  clocks not locked. **Not measured on GA102** (RTX 3090 / 3080 Ti / A40 / A6000), where the
  crossover between the two kernels may sit elsewhere.
- **Not the default build.** The host CPU (i5-3570K) has no AVX2, so the end-to-end runs used
  an `SSE2=1` build.
- **A host-local change in all measured builds.** On this host the two `Q6_K` embedding kernels
  raise Xid 13 (Out Of Range Register) at register count 32, so all measured builds used count
  34 for them. That is a separate issue and is **not** part of this PR. It was identical across
  the compared builds.
- **Older base.** The measurements were made on `f7b06d2`. Between that commit and this
  branch's base, `gpu_model.asm` changed only inside `SASS_SM120` blocks.

## Verification

SM120 host object unchanged, by assembling `gpu_model.asm` before and after this commit:

```
nasm -Werror -f elf64 -I. -I../../../runtime/http-server -I../../../../shared -DSASS_SM120 -DSSE2={0,1} gpu_model.asm
before/after: identical (SSE2=0 and SSE2=1); without -DSASS_SM120 the objects differ, as intended
```

Repository checks (to be filled in from the run before opening):

```
make -C 00-engine verify-static verify-sass
python3 -B -m unittest discover -s 00-engine/tools/sass-toolchain
```
