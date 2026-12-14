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
