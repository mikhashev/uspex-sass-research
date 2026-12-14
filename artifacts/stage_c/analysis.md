# Stage C analysis

Phase 0: `artifacts/stage_c/phase0`

Registered: every run FROZEN at freezing commit `72be84f74580`, clean trees.

## Phase 0

Shape 5120x25600, kernel `4w`, `--l2-mb 3 --iters 32 --rounds 4`; A/A floor 5 pairs of runs of 4 rounds.

| quantity | value |
|---|---|
| the call of stock that begins each block, in no median | A/A 263.18 us; scan 261.41 us; re-timing, per pass: 261.75, 261.74, 261.69, 261.72, 261.78 us |
| noise, median absolute paired difference | 0.027 % |
| E = max(3 x noise, 1.0 %) | 1.000 % |
| combinations scanned / timed / rejected | 864 / 864 / 0 |
| T*, the fastest re-timed median | 235.61 us |
| T_ref, the default combination | 238.47 us |
| stock | 261.69 us |
| gate A (signal): G = (T_ref - T*) / T_ref against E | +1.203 % against 1.000 %: pass |
| gate B (power): q, P = 1 - (1 - q)^300 against 0.95 | 0.5787, 1.0000: FAIL |

GPU after each call, read through nvml and recorded, not weighed: SM clock 210-1935 MHz, 31-67 degrees C, 4.2-82.6 W (after 978 of 978 calls); performance states P0, P8; throttle reasons 0x0000000000000000, 0x0000000000000004.

Every number above was recomputed from `aa_floor.jsonl`, `scan.jsonl` and `retiming.jsonl` and matches the summary.

**Phase 0 verdict: UNINFORMATIVE, decided by gate B.** Phase 1 is not run: the comparison could not tell the methods apart on this shape.

