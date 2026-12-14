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

```bash
python3 artifacts/stage_c/tstar_hardening/harden.py --out-dir artifacts/stage_c/tstar_hardening/run
```
