# The fastest combination of the registered Phase 0, hardened

An engineering run outside the registration: nothing here is a registered run, and the
verdict of Phase 0 stands as it is. Phase 0 stopped Stage C at its second gate; what is
left is the engineering result, the fastest combination of the scan, and this is the check
it gets before anyone proposes it for the engine.

- `harden.py` takes the genome that `../phase0/summary.json` names as `T*` (`wx_xds_pp`,
  weights `ef_ltc256`, activations `el`, pointer stride 4, loads `burst_top`) and the default
  combination `T_ref` beside it, and runs them through the two checks a kernel gets before it
  is proposed for the engine, next to the stock harness, from a clean tree.
- `run/` is that run, on a clean tree at the commit its `run.log` names:
  - the shape table over the nine shapes of the harness, five runs, both kernels: `T*` is
    faster than the stock harness on all eighteen pairs of shape and kernel, by 1.2 % to
    20.7 %, and faster than `T_ref` on all eighteen, by 0.8 % to 10.0 %. On `5120x25600`,
    `4w`, it takes 235.65 us against 238.54 us and 261.64 us; on `2048x2048`, `4w`, 9.40 us
    against 10.44 us and 10.81 us;
  - the parity at `5120x25600` on seeds 1, 101 and 202: every line of the output of both
    candidates equal to the stock harness's;
  - 5000 chained launches per kernel, for each of the three, passed;
  - `T*` alone on the thirty-one shapes the engine reaches, six seeds each: 186 runs and 2232
    parity lines, all equal to the stock harness's; then three runs of 50000 chained launches
    per kernel, passed.

- `shapes.py` and `shapes/` time the stock harness, `T_ref` and `T*` on the thirty-one shapes
  the engine reaches, both kernels, five runs each, with `scripts/shape_sweep.py`, on a clean
  tree at the commit its `run.log` names. `T*` is built and timed twice: the two readings
  differ by at most 1.0 % on any shape and kernel, and by 0.1 % on most.
  - On the kernel the engine gives each shape to, `T*` is faster than `T_ref` on 29 of the 31
    shapes, by 0.7 % to 10.1 %, and faster than the stock harness on 28, by 0.7 % to 13.2 %.
    Unweighted over the 31: 2.1 % against `T_ref` and 4.0 % against the stock harness.
  - The exceptions are the two shapes with K 2560 that the engine gives to the one-warp
    kernel. There `T*` is slower than `T_ref`, by 4.7 % on `6144x2560` and 4.1 % on
    `32768x2560`, and slower than the stock harness, by 2.2 % and 3.6 %. On `5120x2560` with
    the one-warp kernel, which the engine does not use, `T*` is slower than `T_ref` by 4.1 %
    as well. So `T*` is not faster on every shape, and the scan of Phase 0 saw one shape only.
  - `T_ref` is slower than the stock harness on the two shapes with K 1024 that the engine
    gives to the four-warp kernel, by 1.5 % on `4096x1024` and 2.1 % on `3072x1024`. `T*` is
    within 1 % of the stock harness on both, 0.7 % faster and 0.4 % slower.
  - A first attempt of this sweep built both candidates into one folder, which made them one
    executable, and timed `T*` under the name of `T_ref` as well. It was caught before
    anything of it was committed; the driver builds each into a folder of its own now.

- `which_gene.py` and `which_gene/` take that loss apart. `T*` is `T_ref` and three genes
  more: the weights are read with `ef_ltc256` instead of `plain`, the activations with `el`
  instead of `plain`, and the pointers stride four blocks instead of one. The three are
  timed in all eight combinations, with `ef_ltc128`, `na_ltc256` and `ef` for the weights
  beside them and the two ends at a stride of two: fourteen combinations and the stock
  harness, both kernels, on six shapes, the three with K 2560, `6144x4096`, `2560x9728`
  and `5120x25600`, five runs each, on a clean tree at the commit its `run.log` names.
  - The loss at K 2560 is the L2 hint on the loads of the weights, `.LTC128B` or
    `.LTC256B`. On the one-warp kernel of `5120x2560`, `6144x2560` and `32768x2560`,
    against `T_ref`: the weights with `ef_ltc256` and nothing else, 4.2 % to 5.3 %
    slower; with `ef_ltc128` and nothing else, 4.2 % to 5.4 %; every one of the eight
    combinations with one of the two hints, 4.0 % to 5.4 % slower. The activations with
    `el` and nothing else, 0.0 % to 0.1 % slower; the stride of four and nothing else,
    0.2 % to 1.1 % faster; `ef` for the weights without the hint, with `el` and the
    stride of four, 1.2 % to 2.2 % faster. `ltc128` and `ltc256` without `ef` or `na`
    were not timed.
  - `ef` for the weights, `el` for the activations and the stride of four is behind
    `T_ref` on none of the twelve pairs of shape and kernel, by 0.9 % to 3.2 %, and
    behind the stock harness on none, by 1.7 % to 23.4 %. Against `T*`, on the kernel
    the engine gives each shape: 6.5 % and 5.2 % faster on the two shapes with K 2560
    that go to the one-warp kernel, 0.6 % faster on `2560x9728`, within 0.1 % on
    `6144x4096`, and 0.3 % slower on `5120x2560` and on `5120x25600`, the one shape the
    scan of Phase 0 saw. It has been timed on these six shapes only: it has not had the
    thirty-one shapes, the parity on six seeds or the stress that `T*` had in `run/`.

- `harden_t_ef.py` and `run_t_ef/` are that check, in another session, on a clean tree at
  the commit its `run.log` names. `T_ef` is `T*` with the weights read with `ef` instead
  of `ef_ltc256`, everything else the same.
  - `T_ef` on the thirty-one shapes, six seeds each: 186 runs and 2232 parity lines, all
    equal to the stock harness's; three runs of 50000 chained launches per kernel,
    passed.
  - The stock harness, `T_ref`, `T*` and `T_ef` on the thirty-one shapes, both kernels,
    five runs each. `T_ef` is built and timed twice.
  - Against `T_ref`, `T_ef` is faster on all sixty-two pairs of shape and kernel, by
    0.8 % to 9.5 %.
  - Against the stock harness, faster by more than 0.5 % on 59 of the 62, by up to
    24.0 %. The two pairs the engine uses on which it is not are `3072x1024` with the
    four-warp kernel, 0.5 % behind, and `4096x1024` with the four-warp kernel, below.
  - Against `T*`, on the kernel the engine gives each shape: 6.6 % and 5.0 % faster on
    `6144x2560` and `32768x2560`, 0.5 % and 0.6 % faster on `4096x4096` and `2560x9728`,
    within 0.5 % on twenty shapes, among them `5120x25600`, 0.3 % behind, and 0.5 % to
    0.8 % slower on the six shapes with K 1024 and K 2048 that go to the four-warp
    kernel.
  - `4096x1024` with the four-warp kernel is not stable. The two readings of `T_ef`
    differ by 6.3 %, 15.09 us and 14.14 us; the stock harness read 15.13 us in
    `shapes/` and 14.30 us here, `T*` 15.02 us and 14.09 us, while `T_ref` read
    15.36 us and 15.35 us. Nothing is said on that pair. On the other sixty the two
    readings of `T_ef` differ by at most 0.7 %.
  - `per_model.py` sums the sweep per model, over QKV, O, Down and `lm_head` on the
    kernel the engine gives each, by the rule of `artifacts/stage_b_dispatch/README.md`
    (`per_model.txt`). Against the stock harness `T_ef` is 2.7 % to 6.9 % faster on the
    1.7B, 4B, 8B, 14B and 32B models, and on the 0.6B 0.9 % with the first reading of
    `4096x1024` and 3.3 % with the second. Against `T*` it is 2.8 % faster on the 4B,
    within 0.3 % on the 1.7B, 8B, 14B and 32B, and on the 0.6B 2.9 % slower with the
    first reading and 0.3 % with the second.
  - The second table of `per_model.txt` sums `T_ef` once more on the faster kernel of
    each matvec: the most that a perfect choice between the two kernels would be worth
    on the shapes of the table. Against `T_ef` on the kernel the engine gives each it is
    18.2 % of a token on the 0.6B, whose three matvecs the engine gives to the
    four-warp kernel, 1.2 % on the 1.7B, and 0.3 % or less on the other four.
  - Both tables take every weight of a model as Q4_K. The files of the first model
    set are not so: in them the head is Q6_K, and V and Down are Q6_K in half of the
    layers. The plain Q4_K matvec is launched for O in every layer, for Q and K in
    half of them, and for Q, K, V and Down in the other half. The sums for the
    files as they are: `artifacts/e2e_t_ef/plain_launches.txt`.

```bash
python3 artifacts/stage_c/tstar_hardening/harden.py --out-dir artifacts/stage_c/tstar_hardening/run
python3 artifacts/stage_c/tstar_hardening/shapes.py --out-dir artifacts/stage_c/tstar_hardening/shapes
python3 artifacts/stage_c/tstar_hardening/which_gene.py --out-dir artifacts/stage_c/tstar_hardening/which_gene
python3 artifacts/stage_c/tstar_hardening/harden_t_ef.py --out-dir artifacts/stage_c/tstar_hardening/run_t_ef
python3 artifacts/stage_c/tstar_hardening/per_model.py
```
