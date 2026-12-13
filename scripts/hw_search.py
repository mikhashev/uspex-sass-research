#!/usr/bin/env python3
"""search.run_search on the GPU, with two things the RTX 3060 taught about its evaluator.

- A candidate whose emitted source touches R46 or R47 is rejected before it
  reaches the GPU. The engine launches both matvecs with REGISTER_COUNT 48, and
  on SM86 the last two registers of the count are not the kernel's: one
  instruction that reads or writes them and the launch never comes back
  (artifacts/stage_b_candidates/README.md). The static verifier of search/
  allows R<48.
- A candidate whose run does not come back is rejected, the stock harness is run
  once to show the device is well, and the search goes on. GpuHarnessBackend
  raises DeviceFaultError instead and the whole run ends.

Methods, genomes, emitter, traces and summary are those of search/run_search.py;
this only swaps the backend its runner instantiates, and takes its arguments.

Usage: hw_search.py --mode gpu --methods random,local,uspex --seeds 101,202,303 --budget 60
                      --shape 5120 25600 --variant 4w --out-dir <dir>
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from search import run_search  # noqa: E402
from search.emitter import render_candidate_asm  # noqa: E402
from search.evaluator import DeviceFaultError, EvalResult, GpuHarnessBackend  # noqa: E402
from search.genome import Genome  # noqa: E402

TOP_REGISTERS = re.compile(r"\bR4[67]\b")


def touches_top_registers(genome: Genome) -> bool:
    source, _, _ = render_candidate_asm(genome, sm120=False)
    return any(TOP_REGISTERS.search(line.split(";", 1)[0]) for line in source.splitlines())


class SafeGpuBackend(GpuHarnessBackend):
    def _device_is_well(self) -> tuple[bool, str]:
        stock = self.build_dir / "q81_bench"
        try:
            res = subprocess.run([str(stock), "--test-only"], capture_output=True, text=True, timeout=60, check=False)
        except subprocess.TimeoutExpired:
            return False, "the stock harness does not come back either"
        return self._check_parity_rows(self._parse_ndjson(res.stdout), res.returncode)

    def evaluate(self, genome: Genome, **kwargs) -> EvalResult:
        sha = kwargs.get("prebuilt_sha") or ""
        if touches_top_registers(genome):
            return EvalResult(genome.key(), sha, "rejected_static", "touches R46 or R47, not the kernel's under REGISTER_COUNT 48",
                              None, None, False, kwargs.get("compile_ms_override") or 0.0, 0.0)
        try:
            return super().evaluate(genome, **kwargs)
        except DeviceFaultError as exc:
            well, reason = self._device_is_well()
            if not well:
                raise DeviceFaultError(f"{exc}; and {reason}") from exc
            return EvalResult(genome.key(), sha, "rejected_timeout", f"no return from the harness: {exc}", None, None, False, 0.0, 0.0)

    def verify_multiseed(self, genome: Genome, seeds=(101, 202, 303)) -> tuple[bool, str]:
        if touches_top_registers(genome):
            return False, "touches R46 or R47"
        try:
            return super().verify_multiseed(genome, seeds=seeds)
        except DeviceFaultError as exc:
            return False, f"no return: {exc}"


def main() -> int:
    run_search.GpuHarnessBackend = SafeGpuBackend  # the name run_search's runner instantiates
    return run_search.main()


if __name__ == "__main__":
    raise SystemExit(main())
