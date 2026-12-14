#!/usr/bin/env python3
"""A stand-in for the engine, for dry-runs of the drivers. Nothing here touches a GPU.

It prints what the engine prints, on the streams the engine prints it on, as the records of
step 0 and the engine's source have it: on stderr the ids of the prompt and of the generated
tokens under their headers once the generation is over, and the perf block; on stdout the
decoded text only. A stand-in that printed the ids on stdout hid a reader that looked for them
there, and the first start of the main run stopped on it; so this one is held to the engine's
format, and `test_three_arms.py` holds the reader to the records of step 0.

FAKE_ARM names the arm, A to D, and with it the decode time: a fixed share away from A's, and a
little that depends on the process, so that blocks differ as they do on a card. With
FAKE_ARM_THAT_DIFFERS set to the arm's name, the stand-in prints one other generated id in the
middle of the sequence.

Usage: a wrapper per arm, `FAKE_ARM=A exec python3 stand_in_engine.py "$@"`, given to a driver
in place of the engine's binary.
"""

from __future__ import annotations

import os
import sys

BIAS = {"A": 0.0, "B": -0.02, "C": -0.005, "D": -0.025}


def main(argv: list[str]) -> int:
    arm = os.environ.get("FAKE_ARM", "A")
    if "--tokens" in argv:
        n = int(argv[argv.index("-n") + 1]) if "-n" in argv else 64
        if "--bench-pp" in argv:
            prompt = [(i + 100) & 0x3FFF for i in range(int(argv[argv.index("--bench-pp") + 1]))]
        else:
            prompt = [151644, 872, 198]
        ids = list(range(5000, 5000 + n))
        if arm == os.environ.get("FAKE_ARM_THAT_DIFFERS"):
            ids[len(ids) // 2] = 9
        sys.stderr.write("=== a stand-in for the engine ===\n[OK] Loaded model into VRAM + baked 271-QMD chained GPU graph (1178.14 ms)\n")
        sys.stderr.write(f"Prompt token IDs: {' '.join(map(str, prompt))} \n[..] Prompt tokens: {len(prompt)}\n--- Output ---\n")
        # the decoded pieces of a synthesized prompt are anything; stdout is not where ids are looked for
        sys.stdout.write("".join(chr(0x4E00 + (i % 200)) for i in ids) + "\n")
        sys.stderr.write(f"\nGen token IDs: {' '.join(map(str, ids))} \n\n--- Perf (a stand-in) ---\n")
        sys.stderr.write(f"Prefill: {len(prompt)} tok in 12.34 ms (4151.12 tok/s)\nDecode:  {n} tok in 25.00 ms ({n * 40:.2f} tok/s)\n")
        return 0
    pp, tg = (int(argv[argv.index(option) + 1]) for option in ("--bench-pp", "--bench-tg"))
    decode = 1000.0 * (1 + BIAS[arm]) * (1 + 0.001 * ((os.getpid() % 7) - 3))
    sys.stderr.write(f"--- Perf (a stand-in) ---\nPrefill: {pp} tok in 12.34 ms (4151.12 tok/s)\nDecode:  {tg} tok in {decode:.2f} ms ({tg * 1000 / decode:.2f} tok/s)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
