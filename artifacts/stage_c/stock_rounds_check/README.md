# The rounds inside calls of the stock kernel

A check on the stock kernel alone, made after the registered Phase 0. Section 2 of the
registration describes an earlier probe of the same kind as reported without its raw files;
this is the probe with them. No candidate is timed, and nothing here is a registered run.

- `rounds_check.py` links the stock kernel into the harness as the evaluator links a
  candidate and runs it on `5120x25600`, `4w`, with `--rounds 4 --iters 32 --l2-mb 3`: some
  calls, each after a pause, then many back to back. Every timed sample of every call and
  the readings of the GPU around it are kept.
- `run/` is three calls after six seconds of idleness and then sixty back to back, on a clean
  tree at the commit its `run.log` names. All three calls after idleness were slow, 263.9 to
  264.1 us against 261.2 to 261.8 us, and slow in 46 of their 48 timed samples; the GPU read
  210 MHz, in P8 or P5, before each of them and 1777 MHz after each. None of the sixty calls
  back to back was slow. The readings are around all 63 calls.

```bash
python3 artifacts/stage_c/stock_rounds_check/rounds_check.py --out-dir artifacts/stage_c/stock_rounds_check/run
```
