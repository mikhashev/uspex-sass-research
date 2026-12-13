#!/usr/bin/env python3
"""search.run_search on the GPU, with what the RTX 3060 taught about its evaluator.

- A candidate whose emitted source touches R46 or R47 is rejected before it
  reaches the GPU. The engine launches both matvecs with REGISTER_COUNT 48, and
  on SM86 the last two registers of the count are not the kernel's: one
  instruction that reads or writes them and the launch never comes back
  (artifacts/stage_b_candidates/README.md). The static verifier of search/
  allows R<48.
- The two wx_xds pipelines touch them in one place: their second header comes
  in with a 128-bit load into R44:R47. Before the check above, the header is
  brought in as two 64-bit loads, into R44:R45 and R26:R27
  (scripts/split_header_load.py), and those pipelines run under the engine's
  launch with the same bits. A genome that uses R26 or R27 for something else
  is rejected.
- --pipelines a,b keeps the search to those pipeline modes: a candidate on
  another is rejected without being assembled.
- A candidate whose run does not come back is rejected, the stock harness is run
  once to show the device is well, and the search goes on. GpuHarnessBackend
  raises DeviceFaultError instead and the whole run ends.

Methods, genomes, emitter, traces and summary are those of search/run_search.py;
this only swaps the backend its runner instantiates, and takes its arguments.

Usage: hw_search.py --mode gpu --methods random,local,uspex --seeds 101,202,303 --budget 60
                      --shape 5120 25600 --variant 4w [--pipelines x_pp,wx_xds_pp] --out-dir <dir>
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from split_header_load import split_loads  # noqa: E402
from paths import DENSE_DIR, HTTP_SERVER_DIR, SHARED_DIR, find_tool  # noqa: E402
from search import run_search  # noqa: E402
from search.emitter import render_candidate_asm  # noqa: E402
from search.evaluator import DeviceFaultError, EvalResult, GpuHarnessBackend  # noqa: E402
from search.genome import Genome  # noqa: E402

TOP_REGISTERS = re.compile(r"\bR4[67]\b")
SECOND_PAIR = re.compile(r"\bR2[67]\b")
SPLIT_PIPELINES = ("wx_xds_pp", "wx_xds_pp_split")


def code_only(source: str) -> str:
    return "\n".join(line.split(";", 1)[0] for line in source.splitlines())


def touches_top_registers(genome: Genome) -> bool:
    source, _, _ = render_candidate_asm(genome, sm120=False)
    return bool(TOP_REGISTERS.search(code_only(source)))


def fitted_source(genome: Genome) -> tuple[str, str]:
    """The emitted source, with a header in R44:R47 brought in as two 64-bit loads; or ("", why not)."""
    source, _, _ = render_candidate_asm(genome, sm120=False)
    code = code_only(source)
    if not TOP_REGISTERS.search(code):
        return source, ""
    text, loads, _ = split_loads(source)
    if not loads:
        return "", "touches R46 or R47 outside the header load, not the kernel's under REGISTER_COUNT 48"
    if SECOND_PAIR.search(TOP_REGISTERS.sub("", code)):
        return "", "R26 or R27 taken: the header cannot come in as two 64-bit loads"
    return text, ""


def fitted_object(genome: Genome, work: Path) -> tuple[Path | None, str, str, float]:
    """(the object, its sha256, why there is none, milliseconds)."""
    t0 = time.perf_counter()
    source, why_not = fitted_source(genome)
    if why_not:
        return None, "", why_not, (time.perf_counter() - t0) * 1000.0
    asm, obj = work / "candidate_kernels.asm", work / "candidate_kernels.o"
    asm.write_text(source, encoding="utf-8")
    res = subprocess.run([str(find_tool("nasm", "NASM_EXE")), "-Werror", "-f", "elf64", "-I", f"{DENSE_DIR}/", "-I", f"{HTTP_SERVER_DIR}/",
                          "-I", f"{SHARED_DIR}/", "-o", str(obj), str(asm)], capture_output=True, text=True, check=False)
    ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        return None, "", f"nasm_fail:{res.stderr.strip()[:200]}", ms
    return obj, hashlib.sha256(obj.read_bytes()).hexdigest(), "", ms


class SafeGpuBackend(GpuHarnessBackend):
    pipelines: tuple[str, ...] = ()   # --pipelines; empty is every pipeline

    def _device_is_well(self) -> tuple[bool, str]:
        stock = self.build_dir / "q81_bench"
        try:
            res = subprocess.run([str(stock), "--test-only"], capture_output=True, text=True, timeout=60, check=False)
        except subprocess.TimeoutExpired:
            return False, "the stock harness does not come back either"
        return self._check_parity_rows(self._parse_ndjson(res.stdout), res.returncode)

    def _on_gpu(self, genome: Genome, **kwargs) -> EvalResult:
        sha = kwargs.get("prebuilt_sha") or ""
        if not kwargs.get("prebuilt_obj") and touches_top_registers(genome):
            return EvalResult(genome.key(), sha, "rejected_static", "touches R46 or R47, not the kernel's under REGISTER_COUNT 48",
                              None, None, False, kwargs.get("compile_ms_override") or 0.0, 0.0)
        try:
            return super().evaluate(genome, **kwargs)
        except DeviceFaultError as exc:
            well, reason = self._device_is_well()
            if not well:
                raise DeviceFaultError(f"{exc}; and {reason}") from exc
            return EvalResult(genome.key(), sha, "rejected_timeout", f"no return from the harness: {exc}", None, None, False, 0.0, 0.0)

    def evaluate(self, genome: Genome, **kwargs) -> EvalResult:
        if self.pipelines and genome.pipeline_mode not in self.pipelines:
            return EvalResult(genome.key(), "", "rejected_static", f"pipeline {genome.pipeline_mode} is outside --pipelines",
                              None, None, False, 0.0, 0.0)
        if genome.pipeline_mode not in SPLIT_PIPELINES:
            return self._on_gpu(genome, **kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            obj, sha, why_not, ms = fitted_object(genome, Path(tmp))
            if obj is None:
                return EvalResult(genome.key(), "", "rejected_static", why_not, None, None, False, ms, 0.0)
            kwargs.update(prebuilt_obj=obj, prebuilt_sha=sha, compile_ms_override=ms)
            return self._on_gpu(genome, **kwargs)

    def verify_multiseed(self, genome: Genome, seeds=(101, 202, 303)) -> tuple[bool, str]:
        if genome.pipeline_mode not in SPLIT_PIPELINES:
            if touches_top_registers(genome):
                return False, "touches R46 or R47"
            try:
                return super().verify_multiseed(genome, seeds=seeds)
            except DeviceFaultError as exc:
                return False, f"no return: {exc}"
        with tempfile.TemporaryDirectory() as tmp:
            obj, _, why_not, _ = fitted_object(genome, Path(tmp))
            if obj is None:
                return False, why_not
            exe = Path(tmp) / "q81_bench_verify"
            ok, err, _ = self._link_executable(obj, exe)
            if not ok:
                return False, f"ld_fail:{err}"
            for seed in seeds:
                try:
                    res = subprocess.run([str(exe), "--test-only", "--seed", str(seed)], capture_output=True, text=True, timeout=20, check=False)
                except subprocess.TimeoutExpired as exc:
                    return False, f"no return on seed {seed}: {exc}"
                ok_parity, reason = self._check_parity_rows(self._parse_ndjson(res.stdout), res.returncode)
                if not ok_parity:
                    return False, f"seed={seed}:{reason}"
        return True, "ok"


def main() -> int:
    argv = sys.argv[1:]
    if "--pipelines" in argv:
        at = argv.index("--pipelines")
        if at + 1 >= len(argv):
            raise SystemExit("--pipelines needs a comma-separated list")
        SafeGpuBackend.pipelines = tuple(argv[at + 1].split(","))
        del argv[at:at + 2]
    sys.argv = [sys.argv[0], *argv]
    run_search.GpuHarnessBackend = SafeGpuBackend  # the name run_search's runner instantiates
    return run_search.main()


if __name__ == "__main__":
    raise SystemExit(main())
