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

```bash
python3 artifacts/stage_c/tstar_hardening/harden.py --out-dir artifacts/stage_c/tstar_hardening/run
python3 artifacts/stage_c/tstar_hardening/shapes.py --out-dir artifacts/stage_c/tstar_hardening/shapes
```
