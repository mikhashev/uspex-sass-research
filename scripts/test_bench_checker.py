#!/usr/bin/env python3
"""Runs the parity checker of harness/q81_bench.asm on the CPU (Linux x86-64, no GPU).

check_parity_strict is host code. check_harness_sse2.py assembles it and
test_emu_dp4a.py compares the SASS against a Python reference, so nothing
offline executed the checker before the first GPU run. There it read its
zero_mode flag from rcx after a call that leaves rcx = CANARY_WORDS, held every
case to the all-zero contract and failed each non-zero one before the metrics
were computed. This links q81_bench.o with harness/q81_checker_test.asm, which
calls the checker on known buffers, and asserts the verdict, the reason and, on
an early exit, a zeroed rel_l2 of each case. The NVRM entry points are linked
and never called.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from paths import DENSE_DIR, REPO_ROOT, SHARED_DIR  # noqa: E402

try:
    import check_harness_sse2 as harness_build  # noqa: E402  (needs nasm and llm.asm)
except (FileNotFoundError, ImportError):
    harness_build = None

HARNESS_DIR = REPO_ROOT / "harness"
LD = shutil.which("ld")

# harness/q81_checker_test.asm exits with the number of the first case that did
# not give the expected verdict and reason.
CASES = {
    1: "non-zero y equal to the reference with zero_mode = 0 did not pass",
    2: "all-zero y with zero_mode = 1 did not pass",
    3: "y = 2 * reference was not rejected with reason 'tolerance' and rel_l2 = 1",
    4: "a non-zero y under zero_mode = 1 was not rejected with reason 'nonzero' and rel_l2 = 0",
    5: "a NaN in y was not rejected with reason 'nan_inf' and rel_l2 = 0",
    6: "a +Inf in y was not rejected with reason 'nan_inf' and rel_l2 = 0",
    7: "a broken canary was not rejected with reason 'canary' and rel_l2 = 0",
}


@unittest.skipUnless(
    sys.platform.startswith("linux") and platform.machine() == "x86_64" and harness_build and LD,
    "needs Linux x86-64 with nasm and ld: the harness objects are ELF64",
)
class BenchCheckerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="q81_checker_test_")
        cls.addClassCleanup(tmp.cleanup)
        out = Path(tmp.name)
        objs = []
        for name, src in (
            ("q81_bench", HARNESS_DIR / "q81_bench.asm"),
            ("kernels_sm86", DENSE_DIR / "kernels_sm86.asm"),
            ("nvrm", DENSE_DIR / "nvrm.asm"),
            ("syscalls", SHARED_DIR / "syscalls.asm"),
            ("math", SHARED_DIR / "math.asm"),
            ("q81_checker_test", HARNESS_DIR / "q81_checker_test.asm"),
        ):
            obj = out / f"{name}.o"
            harness_build.assemble_obj(src, obj, sm120=False)
            objs.append(str(obj))
        cls.exe = out / "q81_checker_test"
        subprocess.run(
            [LD, "-static", "-nostdlib", "-z", "noexecstack", "-e", "_checker_test", "-o", str(cls.exe), *objs],
            capture_output=True,
            text=True,
            check=True,
        )

    def test_verdict_and_reason_of_each_case(self):
        res = subprocess.run([str(self.exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(
            res.returncode,
            0,
            CASES.get(res.returncode, f"the driver exited with {res.returncode}: {res.stderr}"),
        )


if __name__ == "__main__":
    unittest.main()
