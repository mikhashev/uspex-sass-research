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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from paths import LLM_ASM_DIR  # noqa: E402
from search.algorithms import run_local_search, run_random_search, run_uspex_search  # noqa: E402
from search.emitter import render_candidate_asm  # noqa: E402
from search.evaluator import BudgetedEvaluator, GpuHarnessBackend, MockBackend  # noqa: E402
from search.genome import PIPELINE_MODES, Genome  # noqa: E402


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
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts" / "search_runs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    provenance = _collect_provenance()
    if args.require_clean and provenance["git_dirty"]:
        raise RuntimeError("Refusing run under --require-clean: git working tree is dirty")

    M, K = int(args.shape[0]), int(args.shape[1])
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    pipelines = tuple(p.strip() for p in args.pipelines.split(",") if p.strip())
    if not pipelines or any(p not in PIPELINE_MODES for p in pipelines):
        raise ValueError(f"Invalid --pipelines: {args.pipelines}; expected subset of {PIPELINE_MODES}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def _make_backend(seed_offset: int):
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
        )

    base_backend = _make_backend(0)
    base_res = base_backend.evaluate(Genome.baseline())
    if base_res.status != "ok" or base_res.elapsed_us is None:
        raise RuntimeError(f"Baseline failed correctness gate: {base_res}")

    outcomes = []
    runners = {
        "random": run_random_search,
        "local": run_local_search,
        "uspex": run_uspex_search,
    }
    for method in methods:
        if method not in runners:
            raise ValueError(f"Unknown method: {method}")
        for seed in seeds:
            backend = _make_backend(seed)
            trace_path = args.out_dir / f"{method}_seed{seed}.jsonl"
            evaluator = BudgetedEvaluator(
                backend,
                budget=args.budget,
                baseline_us=base_res.elapsed_us,
                method=method,
                seed=seed,
                trace_path=trace_path,
            )
            out = runners[method](evaluator, random.Random(seed), baseline_res=base_res, allowed_pipelines=pipelines)
            outcomes.append(out)
            best_path = args.out_dir / f"{method}_seed{seed}_best.json"
            best_path.write_text(json.dumps(out.best_genome.to_dict(), indent=2), encoding="utf-8")
            best_asm_path = args.out_dir / f"{method}_seed{seed}_best.asm"
            asm_src, _, _ = render_candidate_asm(out.best_genome, sm120=False)
            best_asm_path.write_text(asm_src, encoding="utf-8")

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

    aggregates = {}
    for m, outs in by_method.items():
        sps = [x.speedup_pct for x in outs]
        lats = [x.best_us for x in outs]
        aggregates[m] = {
            "median_speedup_pct": round(statistics.median(sps), 3),
            "min_speedup_pct": round(min(sps), 3),
            "max_speedup_pct": round(max(sps), 3),
            "median_us": round(statistics.median(lats), 4),
        }

    utc_end = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {
        "mode": args.mode,
        "shape": f"{M}x{K}",
        "variant": args.variant,
        "pipelines": list(pipelines),
        "interleave_baseline": bool(args.interleave_baseline),
        "budget": args.budget,
        "baseline_us": round(base_res.elapsed_us, 4),
        "baseline_gb_s": round(base_res.gb_s or 0.0, 3),
        "provenance": provenance,
        "utc_start": utc_start,
        "utc_end": utc_end,
        "aggregates": aggregates,
        "runs": summary_rows,
    }
    summary_text = json.dumps(summary, indent=2)
    (args.out_dir / "summary.json").write_text(summary_text, encoding="utf-8")
    run_log_lines = [
        f"cmd: {' '.join(raw_argv)}",
        f"utc_start: {utc_start}",
        f"utc_end: {utc_end}",
        f"git_head: {provenance['git_head']}",
        f"git_dirty: {provenance['git_dirty']}",
        f"llm_asm_head: {provenance['llm_asm_head']}",
        f"search_sha256: {json.dumps(provenance['search_sha256'], sort_keys=True)}",
        "exit_code: 0",
    ]
    with (args.out_dir / "run.log").open("w", encoding="utf-8", newline="\n") as lf:
        lf.write("\n".join(run_log_lines) + "\n")
    print(summary_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
