"""Budgeted candidate evaluation backends (mock analytical + live Linux GPU harness)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Protocol, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gpu_telemetry  # noqa: E402
from paths import REPO_ROOT  # noqa: E402
from search.dag import COMPUTE_OPS, NUM_COMPUTE_OPS  # noqa: E402
from search.emitter import assemble_candidate  # noqa: E402
from search.genome import Genome  # noqa: E402


class DeviceFaultError(RuntimeError):
    """Raised immediately on NVRM / hardware timeout faults so search stops safely."""


@dataclass(frozen=True)
class EvalResult:
    """Result returned by a single backend evaluation (before/after cache)."""

    genome_key: str
    binary_sha256: str
    status: str  # "ok", "rejected_static", "rejected_parity", "rejected_timeout", "rejected_error"
    reason: str
    elapsed_us: float | None
    gb_s: float | None
    parity_ok: bool
    compile_ms: float
    eval_ms: float
    paired_baseline_us: float | None = None
    telemetry: dict[str, Any] | None = None


class EvalBackend(Protocol):
    def evaluate(self, genome: Genome, **kwargs: Any) -> EvalResult: ...


def q4k_bytes_160(M: int, K: int) -> int:
    """Planar 160 B/block bytes read/written by one Q4_K x Q8_1 GEMV call."""
    return M * (K // 256) * 160 + K + (K // 32) * 8 + M * 4


class MockBackend:
    """Fast analytical performance simulator for offline algorithm & test verification."""

    def __init__(
        self,
        M: int = 5120,
        K: int = 25600,
        variant: str = "4w",
        seed: int = 0,
        interleave_baseline: bool = False,
    ) -> None:
        self.M = M
        self.K = K
        self.variant = variant
        self.bytes_160 = q4k_bytes_160(M, K)
        self.rng = random.Random(seed)
        self.interleave_baseline = interleave_baseline
        self.calls = 0

    def evaluate(
        self,
        genome: Genome,
        *,
        prebuilt_obj: Path | None = None,
        prebuilt_sha: str | None = None,
        compile_ms_override: float | None = None,
    ) -> EvalResult:
        del prebuilt_obj
        self.calls += 1
        if prebuilt_sha is not None and compile_ms_override is not None:
            sha = prebuilt_sha
            compile_ms = compile_ms_override
        else:
            t0 = time.perf_counter()
            with tempfile.TemporaryDirectory() as tmp:
                ok, _, _, sha, reason = assemble_candidate(genome, Path(tmp), sm120=False)
            compile_ms = (time.perf_counter() - t0) * 1000.0
            if not ok:
                return EvalResult(genome.key(), "", "rejected_static", reason, None, None, False, compile_ms, 0.0)

        # Simulated latency centered around observed RTX 3060 5120x25600 baseline (261.5 us).
        base_us = 261.5 if (self.M, self.K, self.variant) == (5120, 25600, "4w") else (
            self.bytes_160 / (325.0 * 1e3)
        )
        pipe_factor = {
            "baseline_w_pp": 1.000,
            "x_pp": 0.945,
            "wx_xds_pp": 0.912,
            "wx_xds_pp_split": 0.912,
        }[genome.pipeline_mode]

        w_cache_factor = {
            "plain": 1.000,
            "ef": 0.992,
            "na": 0.990,
            "ltc128": 0.995,
            "ltc256": 0.993,
            "ef_ltc128": 0.986,
            "ef_ltc256": 0.984,
            "na_ltc256": 0.987,
        }[genome.w_cache_policy]
        x_cache_factor = {
            "plain": 1.000,
            "el": 0.991,
            "constant": 0.989,
            "lu": 0.994,
            "el_ltc128": 0.987,
            "const_el": 0.985,
        }[genome.x_cache_policy]
        unroll_factor = {1: 1.000, 2: 0.993, 4: 0.989}[genome.unroll_ptr_stride]
        place_factor = {"burst_top": 1.000, "split_wx_mid": 0.992, "staggered_2x2": 0.996}[genome.load_placement]
        reuse_factor = 0.997 if genome.reuse_mode == "auto_reuse" else 1.0
        yield_factor = 0.998 if genome.yield_mode == "yield_on_wait" else 1.0
        noise = 1.0 + self.rng.uniform(-0.0008, 0.0008)

        elapsed_us = (
            base_us
            * pipe_factor
            * w_cache_factor
            * x_cache_factor
            * unroll_factor
            * place_factor
            * reuse_factor
            * yield_factor
            * noise
        )
        gb_s = self.bytes_160 / (elapsed_us * 1e3)
        paired_us = base_us * (1.0 + self.rng.uniform(-0.0008, 0.0008)) if self.interleave_baseline else None
        return EvalResult(genome.key(), sha, "ok", "ok", elapsed_us, gb_s, True, compile_ms, 0.2, paired_us)


class GpuHarnessBackend:
    """Linux hardware evaluator compiling candidate_kernels.o and running harness/q81_bench."""

    def __init__(
        self,
        *,
        M: int = 5120,
        K: int = 25600,
        variant: str = "4w",
        l2_mb: int = 3,
        iters: int = 32,
        rounds: int = 4,
        parity_seeds: Sequence[int] = (101, 202),
        harness_dir: Path | None = None,
        interleave_baseline: bool = False,
        paired_rounds: int = 2,
        record_telemetry: bool = False,
    ) -> None:
        self.M = M
        self.K = K
        self.variant = variant
        self.l2_mb = l2_mb
        self.iters = iters
        self.rounds = rounds
        self.parity_seeds = tuple(parity_seeds)
        self.bytes_160 = q4k_bytes_160(M, K)
        self.harness_dir = harness_dir or (REPO_ROOT / "harness")
        self.build_dir = self.harness_dir / "build"
        self.interleave_baseline = interleave_baseline
        self.paired_rounds = paired_rounds
        self.record_telemetry = bool(record_telemetry)
        self.telemetry_log: list[dict[str, Any]] = []
        self._baseline_dir: tempfile.TemporaryDirectory[str] | None = None
        self._baseline_exe: Path | None = None

        self._ensure_support_objects()
        bench_src = (self.harness_dir / "q81_bench.asm").read_text(encoding="utf-8", errors="replace")
        self._has_seed_flag = "arg_seed" in bench_src or "--seed" in bench_src
        self._has_shape_flag = "arg_shape" in bench_src or "--shape" in bench_src

    def _run_harness(
        self, cmd: list[str], *, timeout: int
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, Any] | None]:
        """Run a harness executable, optionally reading GPU telemetry before and after."""
        if not getattr(self, "record_telemetry", False):
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
            return res, None
        before = gpu_telemetry.sample()
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        finally:
            pair = {"before": before, "after": gpu_telemetry.sample()}
            log = getattr(self, "telemetry_log", None)
            if log is not None:
                log.append(pair)
        return res, pair

    def _ensure_support_objects(self) -> None:
        needed = [self.build_dir / f"{name}.o" for name in ("q81_bench", "nvrm", "syscalls", "math")]
        if all(p.is_file() for p in needed):
            return
        res = subprocess.run(
            ["make", "-C", str(self.harness_dir), "SSE2=1", "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not all(p.is_file() for p in needed):
            raise RuntimeError(f"Failed to build harness support objects:\n{res.stdout}\n{res.stderr}")

    def _parse_ndjson(self, stdout: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def _link_executable(self, obj_path: Path, exe_path: Path) -> tuple[bool, str, float]:
        support_objs = [str(self.build_dir / f"{n}.o") for n in ("q81_bench", "nvrm", "syscalls", "math")]
        t_ld = time.perf_counter()
        ld_res = subprocess.run(
            ["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(exe_path), str(obj_path), *support_objs],
            capture_output=True,
            text=True,
            check=False,
        )
        ld_ms = (time.perf_counter() - t_ld) * 1000.0
        return ld_res.returncode == 0, ld_res.stderr[:160], ld_ms

    def _check_parity_rows(self, rows: list[dict[str, Any]], rc: int) -> tuple[bool, str]:
        for row in rows:
            if row.get("kind") == "error":
                raise DeviceFaultError(f"GPU init/alloc/runtime error: {row}")
        parity_rows = [r for r in rows if r.get("kind") == "parity"]
        for row in parity_rows:
            if not row.get("pass") or not row.get("canary_ok"):
                return False, f"parity_{row.get('name')}"
        for row in rows:
            if row.get("kind") == "repeat" and (not row.get("bit_exact") or not row.get("canary_ok")):
                return False, f"repeat_{row.get('name')}"
        if rc != 0:
            return False, f"test_exit_{rc}"
        if not parity_rows:
            return False, "missing_parity_rows"
        return True, "ok"

    def _get_baseline_exe(self) -> Path | None:
        if self._baseline_exe is not None and self._baseline_exe.is_file():
            return self._baseline_exe
        if self._baseline_dir is None:
            self._baseline_dir = tempfile.TemporaryDirectory()
        bdir = Path(self._baseline_dir.name)
        ok, obj_path, _, _, _ = assemble_candidate(Genome.baseline(), bdir, sm120=False)
        if not ok or obj_path is None:
            return None
        exe_path = bdir / "q81_bench_baseline"
        ld_ok, _, _ = self._link_executable(obj_path, exe_path)
        if not ld_ok:
            return None
        self._baseline_exe = exe_path
        return exe_path

    def _check_device_health(self) -> bool:
        """Re-run baseline parity check after a candidate timeout to verify GPU health."""
        try:
            exe_path = self._get_baseline_exe()
            if exe_path is None:
                return False
            cmd = [str(exe_path), "--test-only"]
            if self._has_seed_flag:
                cmd.extend(["--seed", str(self.parity_seeds[0])])
            res, _ = self._run_harness(cmd, timeout=15)
            rows = self._parse_ndjson(res.stdout)
            ok_par, _ = self._check_parity_rows(rows, res.returncode)
            return ok_par
        except (subprocess.TimeoutExpired, DeviceFaultError, OSError):
            return False

    def _time_paired_baseline(self) -> float | None:
        exe_path = self._get_baseline_exe()
        if exe_path is None:
            return None
        cmd = [
            str(exe_path),
            "--bench-only",
            "--l2-mb",
            str(self.l2_mb),
            "--iters",
            str(self.iters),
            "--rounds",
            str(self.paired_rounds),
        ]
        if self._has_shape_flag:
            cmd.extend(["--shape", str(self.M), str(self.K)])
        try:
            res, _ = self._run_harness(cmd, timeout=30)
        except subprocess.TimeoutExpired:
            return None
        rows = self._parse_ndjson(res.stdout)
        target_shape = f"{self.M}x{self.K}"
        samples = [
            float(row["elapsed_ns"]) / (float(row["iters"]) * 1000.0)
            for row in rows
            if row.get("kind") == "bench"
            and row.get("shape") == target_shape
            and row.get("variant") == self.variant
            and float(row.get("iters", 0)) > 0
        ]
        return statistics.median(samples) if samples else None

    def evaluate(
        self,
        genome: Genome,
        *,
        prebuilt_obj: Path | None = None,
        prebuilt_sha: str | None = None,
        compile_ms_override: float | None = None,
    ) -> EvalResult:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            if prebuilt_obj is not None and prebuilt_sha is not None:
                obj_path = prebuilt_obj
                sha = prebuilt_sha
                compile_ms = compile_ms_override or 0.0
            else:
                t0 = time.perf_counter()
                ok, obj_path, _, sha, reason = assemble_candidate(genome, tmp_dir, sm120=False)
                compile_ms = (time.perf_counter() - t0) * 1000.0
                if not ok or obj_path is None:
                    return EvalResult(genome.key(), "", "rejected_static", reason, None, None, False, compile_ms, 0.0)

            exe_path = tmp_dir / "q81_bench_cand"
            ld_ok, ld_err, ld_ms = self._link_executable(obj_path, exe_path)
            compile_ms += ld_ms
            if not ld_ok:
                return EvalResult(genome.key(), sha, "rejected_error", f"ld_fail:{ld_err}", None, None, False, compile_ms, 0.0)

            t_ev0 = time.perf_counter()
            last_tel: dict[str, Any] | None = None
            if self._has_seed_flag and self._has_shape_flag:
                # Single-process fail-closed harness invocation (parity + repeat -> bench).
                cmd = [
                    str(exe_path),
                    "--seed",
                    str(self.parity_seeds[0]),
                    "--l2-mb",
                    str(self.l2_mb),
                    "--iters",
                    str(self.iters),
                    "--rounds",
                    str(self.rounds),
                    "--shape",
                    str(self.M),
                    str(self.K),
                ]
                try:
                    res, last_tel = self._run_harness(cmd, timeout=60)
                except subprocess.TimeoutExpired as exc:
                    eval_ms = (time.perf_counter() - t_ev0) * 1000.0
                    log = getattr(self, "telemetry_log", None)
                    timeout_tel = log[-1] if (getattr(self, "record_telemetry", False) and log) else None
                    if self._check_device_health():
                        return EvalResult(
                            genome.key(), sha, "rejected_timeout", "gpu_timeout_candidate",
                            None, None, False, compile_ms, eval_ms, telemetry=timeout_tel,
                        )
                    raise DeviceFaultError(f"GPU eval timeout for {genome.key()[:12]}") from exc
                eval_ms = (time.perf_counter() - t_ev0) * 1000.0
                b_rows = self._parse_ndjson(res.stdout)
                ok_par, par_reason = self._check_parity_rows(b_rows, res.returncode)
                if not ok_par:
                    return EvalResult(
                        genome.key(), sha, "rejected_parity", par_reason,
                        None, None, False, compile_ms, eval_ms, telemetry=last_tel,
                    )
            else:
                seeds_to_run = self.parity_seeds if self._has_seed_flag else (101,)
                for pseed in seeds_to_run:
                    cmd = [str(exe_path), "--test-only"]
                    if self._has_seed_flag:
                        cmd.extend(["--seed", str(pseed)])
                    try:
                        t_res, last_tel = self._run_harness(cmd, timeout=15)
                    except subprocess.TimeoutExpired as exc:
                        eval_ms = (time.perf_counter() - t_ev0) * 1000.0
                        log = getattr(self, "telemetry_log", None)
                        timeout_tel = log[-1] if (getattr(self, "record_telemetry", False) and log) else None
                        if self._check_device_health():
                            return EvalResult(
                                genome.key(), sha, "rejected_timeout", "gpu_timeout_candidate",
                                None, None, False, compile_ms, eval_ms, telemetry=timeout_tel,
                            )
                        raise DeviceFaultError(f"Parity timeout on GPU for {genome.key()[:12]}") from exc
                    rows = self._parse_ndjson(t_res.stdout)
                    ok_par, par_reason = self._check_parity_rows(rows, t_res.returncode)
                    if not ok_par:
                        return EvalResult(
                            genome.key(), sha, "rejected_parity", par_reason,
                            None, None, False, compile_ms, (time.perf_counter() - t_ev0) * 1000.0, telemetry=last_tel,
                        )

                b_cmd = [
                    str(exe_path),
                    "--bench-only",
                    "--l2-mb",
                    str(self.l2_mb),
                    "--iters",
                    str(self.iters),
                    "--rounds",
                    str(self.rounds),
                ]
                if self._has_shape_flag:
                    b_cmd.extend(["--shape", str(self.M), str(self.K)])
                try:
                    b_res, last_tel = self._run_harness(b_cmd, timeout=30)
                except subprocess.TimeoutExpired as exc:
                    eval_ms = (time.perf_counter() - t_ev0) * 1000.0
                    log = getattr(self, "telemetry_log", None)
                    timeout_tel = log[-1] if (getattr(self, "record_telemetry", False) and log) else None
                    if self._check_device_health():
                        return EvalResult(
                            genome.key(), sha, "rejected_timeout", "gpu_timeout_candidate",
                            None, None, False, compile_ms, eval_ms, telemetry=timeout_tel,
                        )
                    raise DeviceFaultError(f"Bench timeout on GPU for {genome.key()[:12]}") from exc
                eval_ms = (time.perf_counter() - t_ev0) * 1000.0
                b_rows = self._parse_ndjson(b_res.stdout)
                for row in b_rows:
                    if row.get("kind") == "error":
                        raise DeviceFaultError(f"GPU bench error: {row}")
                if b_res.returncode != 0:
                    return EvalResult(
                        genome.key(), sha, "rejected_error", f"bench_exit_{b_res.returncode}",
                        None, None, True, compile_ms, eval_ms, telemetry=last_tel,
                    )

            target_shape = f"{self.M}x{self.K}"
            samples_us = [
                float(row["elapsed_ns"]) / (float(row["iters"]) * 1000.0)
                for row in b_rows
                if row.get("kind") == "bench"
                and row.get("shape") == target_shape
                and row.get("variant") == self.variant
                and float(row.get("iters", 0)) > 0
            ]
            if not samples_us:
                return EvalResult(
                    genome.key(), sha, "rejected_error", "missing_bench_samples",
                    None, None, True, compile_ms, eval_ms, telemetry=last_tel,
                )

            median_us = statistics.median(samples_us)
            gb_s = self.bytes_160 / (median_us * 1e3)
            paired_us = self._time_paired_baseline() if self.interleave_baseline else None
            return EvalResult(
                genome.key(), sha, "ok", "ok", median_us, gb_s, True, compile_ms, eval_ms, paired_us, last_tel
            )

    def verify_multiseed(self, genome: Genome, seeds: Sequence[int] = (101, 202, 303)) -> tuple[bool, str]:
        """Run --test-only across multiple data seeds for winner verification."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ok, obj_path, _, _, reason = assemble_candidate(genome, tmp_dir, sm120=False)
            if not ok or obj_path is None:
                return False, reason
            exe_path = tmp_dir / "q81_bench_verify"
            ld_ok, ld_err, _ = self._link_executable(obj_path, exe_path)
            if not ld_ok:
                return False, f"ld_fail:{ld_err}"
            for pseed in seeds:
                cmd = [str(exe_path), "--test-only"]
                if self._has_seed_flag:
                    cmd.extend(["--seed", str(pseed)])
                if self._has_shape_flag:
                    cmd.extend(["--shape", str(self.M), str(self.K)])
                try:
                    t_res, _ = self._run_harness(cmd, timeout=60)
                except subprocess.TimeoutExpired as exc:
                    raise DeviceFaultError(f"Multiseed verify timeout on seed={pseed}") from exc
                rows = self._parse_ndjson(t_res.stdout)
                ok_par, par_reason = self._check_parity_rows(rows, t_res.returncode)
                if not ok_par:
                    return False, f"seed={pseed}:{par_reason}"
        return True, "ok"


class BudgetedEvaluator:
    """Budget tracker + canonical SHA-256 deduplication cache + JSONL trace logger."""

    def __init__(
        self,
        backend: EvalBackend,
        *,
        budget: int,
        baseline_us: float,
        method: str,
        seed: int,
        trace_path: Path | None = None,
    ) -> None:
        self.backend = backend
        self.budget = budget
        self.baseline_us = baseline_us
        self.method = method
        self.seed = seed
        self.trace_path = trace_path
        self.evals_used = 0
        self.cache_hits = 0
        self.by_genome: dict[str, EvalResult] = {}
        self.by_sha: dict[str, EvalResult] = {}
        self.records: list[dict[str, Any]] = []

        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            self.trace_path.write_text("", encoding="utf-8")

    @property
    def remaining(self) -> int:
        return max(0, self.budget - self.evals_used)

    def _log(self, rec: dict[str, Any]) -> None:
        self.records.append(rec)
        if self.trace_path is not None:
            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def evaluate(self, genome: Genome, *, is_relaxation: bool = False) -> EvalResult | None:
        gkey = genome.key()
        if gkey in self.by_genome:
            self.cache_hits += 1
            return self.by_genome[gkey]

        if self.evals_used >= self.budget:
            return None

        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.perf_counter()
            ok, obj_path, _, sha, reason = assemble_candidate(genome, Path(tmp), sm120=False)
            compile_ms = (time.perf_counter() - t0) * 1000.0
            if not ok:
                self.evals_used += 1
                res = EvalResult(gkey, "", "rejected_static", reason, None, None, False, compile_ms, 0.0)
                self.by_genome[gkey] = res
                self._log(self._make_record(res, genome, is_relaxation=is_relaxation, cached=False))
                return res

            if sha in self.by_sha:
                self.cache_hits += 1
                cached_res = self.by_sha[sha]
                self.by_genome[gkey] = cached_res
                return cached_res

            self.evals_used += 1
            res = self.backend.evaluate(
                genome,
                prebuilt_obj=obj_path,
                prebuilt_sha=sha,
                compile_ms_override=compile_ms,
            )
            self.by_genome[gkey] = res
            if res.binary_sha256:
                self.by_sha[res.binary_sha256] = res
            self._log(self._make_record(res, genome, is_relaxation=is_relaxation, cached=False))
            return res

    def _make_record(
        self, res: EvalResult, genome: Genome, *, is_relaxation: bool, cached: bool
    ) -> dict[str, Any]:
        speedup = (
            round((self.baseline_us - res.elapsed_us) / self.baseline_us * 100.0, 4)
            if res.elapsed_us is not None and self.baseline_us > 0
            else None
        )
        paired_sp = (
            round((res.paired_baseline_us - res.elapsed_us) / res.paired_baseline_us * 100.0, 4)
            if res.elapsed_us is not None and res.paired_baseline_us and res.paired_baseline_us > 0
            else None
        )
        rec = {
            "eval_idx": self.evals_used,
            "method": self.method,
            "seed": self.seed,
            "genome_key": res.genome_key,
            "binary_sha256": res.binary_sha256,
            "status": res.status,
            "reason": res.reason,
            "is_relaxation": is_relaxation,
            "cached": cached,
            "elapsed_us": round(res.elapsed_us, 4) if res.elapsed_us is not None else None,
            "gb_s": round(res.gb_s, 3) if res.gb_s is not None else None,
            "speedup_pct": speedup,
            "paired_baseline_us": round(res.paired_baseline_us, 4) if res.paired_baseline_us is not None else None,
            "paired_speedup_pct": paired_sp,
            "parity_ok": res.parity_ok,
            "compile_ms": round(res.compile_ms, 2),
            "eval_ms": round(res.eval_ms, 2),
            "genome": genome.to_dict(),
        }
        if res.telemetry is not None:
            rec["telemetry"] = res.telemetry
        return rec
