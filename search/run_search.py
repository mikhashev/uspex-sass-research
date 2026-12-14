#!/usr/bin/env python3
"""Equal-budget kernel search runner comparing Random, Local, and USPEX search."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import traceback
from typing import TextIO

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gpu_telemetry  # noqa: E402
from paths import LLM_ASM_DIR  # noqa: E402
from search.algorithms import run_local_search, run_random_search, run_uspex_search  # noqa: E402
from search.emitter import render_candidate_asm  # noqa: E402
from search.evaluator import BudgetedEvaluator, DeviceFaultError, GpuHarnessBackend, MockBackend  # noqa: E402
from search.genome import PIPELINE_MODES, Genome  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_info(repo: Path) -> tuple[str, bool]:
    try:
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip())
        return head, dirty
    except (subprocess.SubprocessError, OSError):
        return "unknown", True


def _collect_provenance() -> dict[str, object]:
    head, dirty = _git_info(REPO_ROOT)
    llm_head, _ = _git_info(LLM_ASM_DIR)
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        for p in sorted((REPO_ROOT / "search").glob("*.py"))
    }
    return {
        "git_head": head,
        "git_dirty": dirty,
        "llm_asm_head": llm_head,
        "search_sha256": hashes,
    }


def _build_backend(args: argparse.Namespace, M: int, K: int, seed_offset: int):
    if args.mode == "mock":
        return MockBackend(
            M=M, K=K, variant=args.variant, seed=seed_offset, interleave_baseline=args.interleave_baseline
        )
    return GpuHarnessBackend(
        M=M,
        K=K,
        variant=args.variant,
        l2_mb=args.l2_mb,
        iters=args.iters,
        rounds=args.rounds,
        interleave_baseline=args.interleave_baseline,
        record_telemetry=True,
    )


class _TeeStream:
    """Duplicate writes to the original stream and the UTF-8 LF run.log file."""

    def __init__(self, primary: TextIO, log_file: TextIO) -> None:
        self._primary = primary
        self._log_file = log_file

    def write(self, s: str) -> int:
        self._primary.write(s)
        normalized = s.replace("\r\n", "\n").replace("\r", "\n")
        self._log_file.write(normalized)
        if "\n" in normalized:
            self._log_file.flush()
        return len(s)

    def flush(self) -> None:
        self._primary.flush()
        self._log_file.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._primary, "isatty", lambda: False)())

    @property
    def encoding(self) -> str:
        return getattr(self._primary, "encoding", "utf-8")


class _RunLogContext:
    """Stream stdout/stderr and lifecycle metadata into <out_dir>/run.log."""

    def __init__(
        self,
        log_path: Path,
        raw_argv: list[str],
        utc_start: str,
        provenance: dict[str, object],
    ) -> None:
        self.log_path = log_path
        self.raw_argv = raw_argv
        self.utc_start = utc_start
        self.provenance = provenance
        self._fp: TextIO | None = None
        self._orig_stdout: TextIO | None = None
        self._orig_stderr: TextIO | None = None
        self.exit_code = 0

    def __enter__(self) -> "_RunLogContext":
        self._fp = self.log_path.open("w", encoding="utf-8", newline="\n")
        header = [
            f"cmd: {' '.join(self.raw_argv)}",
            f"utc_start: {self.utc_start}",
            f"git_head: {self.provenance['git_head']}",
            f"git_dirty: {self.provenance['git_dirty']}",
            f"llm_asm_head: {self.provenance['llm_asm_head']}",
            f"search_sha256: {json.dumps(self.provenance['search_sha256'], sort_keys=True)}",
            "--- output ---",
        ]
        self._fp.write("\n".join(header) + "\n")
        self._fp.flush()
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        sys.stdout = _TeeStream(self._orig_stdout, self._fp)  # type: ignore[assignment]
        sys.stderr = _TeeStream(self._orig_stderr, self._fp)  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            if isinstance(exc, SystemExit):
                code = exc.code
                self.exit_code = code if isinstance(code, int) else (0 if code is None else 1)
            else:
                self.exit_code = 1
                traceback.print_exception(exc_type, exc, tb, file=sys.stderr)
        if self._orig_stdout is not None:
            sys.stdout = self._orig_stdout
        if self._orig_stderr is not None:
            sys.stderr = self._orig_stderr
        if self._fp is not None:
            utc_end = _utc_now()
            self._fp.write(f"--- end ---\nutc_end: {utc_end}\nexit_code: {self.exit_code}\n")
            self._fp.flush()
            self._fp.close()
            self._fp = None
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="USPEX SASS kernel search runner (Baseline vs Random vs Local vs USPEX).")
    p.add_argument("--mode", choices=("mock", "gpu"), default="mock")
    p.add_argument("--methods", default="random,local,uspex")
    p.add_argument("--seeds", default="101,202,303")
    p.add_argument("--pipelines", default=",".join(PIPELINE_MODES))
    p.add_argument("--budget", type=int, default=300)
    p.add_argument("--shape", nargs=2, type=int, default=[5120, 25600], metavar=("M", "K"))
    p.add_argument("--variant", choices=("1w", "4w"), default="4w")
    p.add_argument("--l2-mb", type=int, default=3)
    p.add_argument("--iters", type=int, default=32)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--interleave-baseline", action="store_true")
    p.add_argument("--require-clean", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts" / "search_runs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = _utc_now()

    runners = {
        "random": run_random_search,
        "local": run_local_search,
        "uspex": run_uspex_search,
    }
    M, K = int(args.shape[0]), int(args.shape[1])
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    pipelines = tuple(p.strip() for p in args.pipelines.split(",") if p.strip())

    # 1. Refusals first (no out_dir created on failure).
    if M <= 0 or K <= 0 or K % 256 != 0:
        raise ValueError(f"Invalid --shape {M}x{K}: expected M > 0 and K > 0 divisible by 256")
    if not methods or any(m not in runners for m in methods):
        raise ValueError(f"Invalid --methods: {args.methods}; expected subset of {tuple(runners)}")
    if not seeds:
        raise ValueError("Invalid --seeds: expected at least one integer seed")
    if not pipelines or any(p not in PIPELINE_MODES for p in pipelines):
        raise ValueError(f"Invalid --pipelines: {args.pipelines}; expected subset of {PIPELINE_MODES}")
    if args.budget <= 0:
        raise ValueError(f"Invalid --budget: {args.budget}; expected > 0")
    if args.out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory already exists: {args.out_dir} (pass --overwrite to allow)")

    # 2. Pre-run clean-tree snapshot and GPU telemetry requirement before creating out_dir.
    provenance = _collect_provenance()
    if args.require_clean and provenance["git_dirty"]:
        raise RuntimeError("Refusing run under --require-clean: git working tree is dirty")
    gpu_start = gpu_telemetry.require() if args.mode == "gpu" else None

    # 3. Create out_dir and open streaming run.log.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with _RunLogContext(args.out_dir / "run.log", raw_argv, utc_start, provenance):
        base_backend = _build_backend(args, M, K, 0)
        base_res = base_backend.evaluate(Genome.baseline())
        base_tel_end = len(getattr(base_backend, "telemetry_log", []))
        baseline_telemetry = list(getattr(base_backend, "telemetry_log", []))[:base_tel_end]
        if base_res.status != "ok" or base_res.elapsed_us is None:
            raise RuntimeError(f"Baseline failed correctness gate: {base_res}")

        outcomes = []
        run_order: list[dict[str, object]] = []
        excluded_runs: list[dict[str, object]] = []
        search_telemetry: list[dict[str, object]] = []

        # Seed-outer loop with per-seed rotated method order.
        for seed_idx, seed in enumerate(seeds):
            rot = seed_idx % len(methods)
            ordered_methods = methods[rot:] + methods[:rot]
            for method in ordered_methods:
                run_order.append({"seed": seed, "method": method, "rotation": rot})
                trace_path = args.out_dir / f"{method}_seed{seed}.jsonl"
                for attempt in (1, 2):
                    backend = None
                    try:
                        backend = _build_backend(args, M, K, seed)
                        evaluator = BudgetedEvaluator(
                            backend,
                            budget=args.budget,
                            baseline_us=base_res.elapsed_us,
                            method=method,
                            seed=seed,
                            trace_path=trace_path,
                        )
                        out = runners[method](
                            evaluator,
                            random.Random(seed),
                            baseline_res=base_res,
                            allowed_pipelines=pipelines,
                        )
                        outcomes.append(out)
                        best_path = args.out_dir / f"{method}_seed{seed}_best.json"
                        best_path.write_text(json.dumps(out.best_genome.to_dict(), indent=2), encoding="utf-8")
                        best_asm_path = args.out_dir / f"{method}_seed{seed}_best.asm"
                        asm_src, _, _ = render_candidate_asm(out.best_genome, sm120=False)
                        best_asm_path.write_text(asm_src, encoding="utf-8")
                        print(
                            f"[RUN_OK] seed={seed} method={method} rot={rot} evals={out.evals_used} "
                            f"best_us={out.best_us:.4f} speedup_pct={out.speedup_pct:.3f}"
                        )
                        break
                    except DeviceFaultError as exc:
                        abort_path = args.out_dir / f"{method}_seed{seed}_abort{attempt}.jsonl"
                        if trace_path.exists():
                            trace_path.replace(abort_path)
                        if attempt == 1:
                            print(
                                f"[DEVICE_FAULT] method={method} seed={seed} attempt=1/2 retrying: {exc}",
                                file=sys.stderr,
                            )
                        else:
                            print(
                                f"[DEVICE_FAULT] method={method} seed={seed} attempt=2/2 excluding run: {exc}",
                                file=sys.stderr,
                            )
                            excluded_runs.append(
                                {
                                    "method": method,
                                    "seed": seed,
                                    "attempts": 2,
                                    "reason": str(exc),
                                }
                            )
                    finally:
                        if backend is not None:
                            search_telemetry.extend(getattr(backend, "telemetry_log", []))

        summary_rows = []
        by_method: dict[str, list] = {}
        for o in outcomes:
            by_method.setdefault(o.method, []).append(o)
            ms_ok, ms_reason = True, "mock_skipped"
            if hasattr(base_backend, "verify_multiseed"):
                ms_ok, ms_reason = base_backend.verify_multiseed(o.best_genome, seeds=(101, 202, 303))
            summary_rows.append(
                {
                    "method": o.method,
                    "seed": o.seed,
                    "budget": o.budget,
                    "evals_used": o.evals_used,
                    "cache_hits": o.cache_hits,
                    "baseline_us": round(o.baseline_us, 4),
                    "best_us": round(o.best_us, 4),
                    "best_gb_s": round(o.best_gb_s, 3),
                    "speedup_pct": round(o.speedup_pct, 3),
                    "best_pipeline": o.best_genome.pipeline_mode,
                    "best_w_cache_policy": o.best_genome.w_cache_policy,
                    "best_x_cache_policy": o.best_genome.x_cache_policy,
                    "best_unroll_ptr_stride": o.best_genome.unroll_ptr_stride,
                    "best_load_placement": o.best_genome.load_placement,
                    "best_reuse": o.best_genome.reuse_mode,
                    "multiseed_parity_ok": ms_ok,
                    "multiseed_reason": ms_reason,
                }
            )
        multiseed_telemetry = list(getattr(base_backend, "telemetry_log", []))[base_tel_end:]
        if args.mode == "gpu":
            telemetry_block: dict[str, object] | None = {
                "source": gpu_telemetry.source(),
                "start": gpu_start,
                "fields": list(gpu_telemetry.FIELDS),
                "baseline": gpu_telemetry.summarize(baseline_telemetry),
                "search": gpu_telemetry.summarize(search_telemetry),
                "multiseed": gpu_telemetry.summarize(multiseed_telemetry),
                "all": gpu_telemetry.summarize(baseline_telemetry + search_telemetry + multiseed_telemetry),
            }
        else:
            telemetry_block = None

        aggregates = {}
        for m in methods:
            outs = by_method.get(m, [])
            if not outs:
                continue
            sps = [x.speedup_pct for x in outs]
            lats = [x.best_us for x in outs]
            aggregates[m] = {
                "completed_runs": len(outs),
                "median_speedup_pct": round(statistics.median(sps), 3),
                "min_speedup_pct": round(min(sps), 3),
                "max_speedup_pct": round(max(sps), 3),
                "median_us": round(statistics.median(lats), 4),
            }

        utc_end = _utc_now()
        summary = {
            "mode": args.mode,
            "shape": f"{M}x{K}",
            "variant": args.variant,
            "l2_mb": int(args.l2_mb),
            "iters": int(args.iters),
            "rounds": int(args.rounds),
            "pipelines": list(pipelines),
            "interleave_baseline": bool(args.interleave_baseline),
            "budget": args.budget,
            "baseline_us": round(base_res.elapsed_us, 4),
            "baseline_gb_s": round(base_res.gb_s or 0.0, 3),
            "telemetry": telemetry_block,
            "provenance": provenance,
            "utc_start": utc_start,
            "utc_end": utc_end,
            "run_order": run_order,
            "excluded_runs": excluded_runs,
            "excluded_count": len(excluded_runs),
            "aggregates": aggregates,
            "runs": summary_rows,
        }
        summary_text = json.dumps(summary, indent=2)
        (args.out_dir / "summary.json").write_text(summary_text, encoding="utf-8")
        print(summary_text)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
