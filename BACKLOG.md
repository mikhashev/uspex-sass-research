# Backlog

Work agreed on but not started. Each item says where it came from and what would close it.
Nothing here runs on the GPU without the owner's word.

## 1. Automated test of the dispatcher boundaries, with and without `-DQ4K_DISPATCH_BY_K`

- **Source:** outside review of alesha-pro/llm.asm#349 on 2026-12-15: no blocking findings,
  "a useful addition for the future". The owner decided it goes in a separate PR after #349.
- **What:** a test that `bake_decode_matvec` in `00-engine/kernels/sm86/dense/gpu_model.asm`
  picks `k_matvec_q4_k_q8_1_4w` or `k_matvec_q4_k_q8_1` as each rule states, at and around every
  boundary:
  - default build: `M = 5120` against `5121`;
  - opt-in build: `K = 4095` against `4096`, and `M = 1535` against `1536`, crossed with each
    other.
  The reviewer checked 49 such combinations by hand on an extracted copy of the function; the
  test would make that part of the engine's CI.
- **Open before starting:** how llm.asm tests host-side assembly today: whether an existing
  harness can call `bake_decode_matvec`, or the kernel it selected can be read back from the
  baked QMD. Not checked yet.
- **Done when:** the test fails on a deliberately broken boundary and passes on both builds, and
  the PR is opened from the fork. (#349 was merged on 2026-12-14, so this can start.)

## 2. Report the register-count stop of the `Q6_K` embedding kernels upstream

- **Source:** `artifacts/e2e_t_ef/hang/` and `arms/count_34.diff`. On the RTX 3060 (GA106),
  driver 595.112.07 (open kernel module), `k_embed_q6_k` and `k_embed_batch_q6_k` at register
  count 32 raise Xid 13 (Out Of Range Register); count 34 runs. The same top-two-registers stop
  was measured on the harness at count 48. It was not seen at count 128.
- **What:** an issue on alesha-pro/llm.asm with the kernel log lines, the host, and the two-line
  change. It is not a PR: why this host withholds the top two registers is not known.
- **Done when:** the owner has said yes and the issue is filed.

## 3. Measure the opt-in dispatch rule on GA102 and Ada

- **Source:** the limits stated in alesha-pro/llm.asm#349. The rule was measured on GA106 only.
  The PR was approved and merged as opt-in on 2026-12-14 (`808e899` upstream). The maintainer's
  condition for making it the default: RTX 3090 `--bench-tg` numbers for `K >= 4096 and M > 5120`,
  the region where the two rules disagree in the other direction (the default takes one warp
  there, the opt-in rule four).
- **What:** the 90-cell grid (`artifacts/e2e_t_ef/crossover_t_ef.py`) on an RTX 3090-class card
  and on an Ada card. Then, if the rule holds there, the same registered end-to-end check.
- **Open:** no such card on our hosts.
