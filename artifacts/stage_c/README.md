# Stage C

The outputs of Stage C, as `PREREG_STAGE_C.md` registers it. Every run is in a folder named
for what it is, never for what it found.

- `shakedown_first_pass/`: the first pass of the shakedown of Phase 0 on the GPU, the stock
  kernel and the default combination only, taken before the freeze on a clean tree at the
  commit its `run.log` names. The run went through every step and ended with exit code 0, and
  it showed a defect in the record: the ten calls of the A/A floor were timed without the
  readings of the GPU, and the summary left out the readings around the stock of the scan, so
  the readings were written around 12 of the 23 calls. The timings are as the registration has
  them, the record was not. The defect was removed before the second pass, and a test now runs
  Phase 0 as on the GPU, on a backend that needs none, and requires two readings on every row
  and the count of every call in the summary. The folder was created as `shakedown/`, as its
  `run.log` says, and renamed when the second pass took that name.
- `shakedown/`: the second pass, on the code as the registration has it since its warm-up
  rule: every block of timings opens with one call of stock, and the readings of the GPU are
  around all 30 calls. Its first call, that of stock before the A/A floor, took the time the
  first call of the first pass took, 264.15 against 261.4 us for every call of stock after it;
  the five pairs of the floor are within 0.07 % of each other. One call of the warm part of
  the run took that time too: the stock item of the third re-timing pass, 264.17 us, right
  after a call of stock that took 261.60. In a run of the stock kernel made to see where a
  slow call is slow, the call after six seconds of idleness was slow in all eight of its
  samples, and the 23 calls after it took 261.3 to 261.8 us. No call of the default
  combination has taken such a time: neither the twelve of the two passes, nor any of the 193
  evaluations of `wx_xds_pp` in `stage_b_search_native/`, which lie between 238.33 and
  239.06 us.
