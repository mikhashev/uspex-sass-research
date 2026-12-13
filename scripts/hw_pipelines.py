#!/usr/bin/env python3
"""Runs each pipeline mode of the search space on the GPU with everything else left
at the baseline genome, and records what happens: a kernel that does not come
back, a parity failure, or the time per shape next to the stock harness.

A pipeline passes the static verifier and the emulator and still never returns
on hardware, so this is the gate the search cannot do without a GPU. The stock
harness is timed in the same session, so the comparison does not depend on
records taken at another time.

Usage: hw_pipelines.py [--pipelines baseline_w_pp,x_pp,wx_xds_pp,wx_xds_pp_split]
                       [--seeds 1,101,202] [--runs 5] [--stress 5000] [--timeout 20]
                       [--regs 48] [--out artifacts/stage_b_candidates]

--regs is the count of registers per thread the launch asks for, 48 as the
engine does. On SM86 the last two of the count are not the kernel's, so a
pipeline that keeps something in R46 or R47 never comes back at 48 and runs
at 56; the stock harness is timed under the same count, which shows what the
count itself costs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_stats import load as load_runs  # noqa: E402
from search.emitter import assemble_candidate  # noqa: E402
from search.genome import Genome  # noqa: E402

HARNESS_DIR = REPO_ROOT / "harness"
BUILD_DIR = HARNESS_DIR / "build"
SUPPORT_OBJECTS = [BUILD_DIR / f"{name}.o" for name in ("q81_bench", "nvrm", "syscalls", "math")]
BENCH_ARGS = ["--bench-only", "--l2-mb", "3", "--iters", "32", "--rounds", "6"]


def run(exe: Path, args: list[str], timeout: float) -> tuple[str, list[dict]]:
    """Run the harness once: ("ok" | "hang" | "exit N", the NDJSON rows written before it ended)."""
    try:
        res = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(errors="replace")
        return "hang", [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    rows = []
    for line in res.stdout.splitlines():
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return ("ok" if res.returncode == 0 else f"exit {res.returncode}"), rows


def tests_failed(rows: list[dict]) -> list[str]:
    bad = []
    for row in rows:
        if row.get("kind") == "parity" and not (row.get("pass") and row.get("canary_ok")):
            bad.append(f"parity {row.get('name')} {row.get('reason')}")
        if row.get("kind") == "repeat" and not (row.get("bit_exact") and row.get("canary_ok")):
            bad.append(f"repeat {row.get('name')}")
        if row.get("kind") == "stress" and not row.get("pass"):
            bad.append(f"stress {row.get('variant')}")
    return bad


def build(genome: Genome, work: Path) -> tuple[Path | None, str, str]:
    ok, obj, _, sha, reason = assemble_candidate(genome, work, sm120=False)
    if not ok or obj is None:
        return None, sha, f"static reject: {reason}"
    exe = work / "q81_bench_cand"
    res = subprocess.run(["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(exe), str(obj),
                          *map(str, SUPPORT_OBJECTS)], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return None, sha, f"ld: {res.stderr.strip()[:160]}"
    return exe, sha, ""


def measure(exe: Path, out_dir: Path, seeds: list[int], runs: int, stress: int, timeout: float,
            harness_args: tuple[str, ...] = ()) -> dict:
    extra = list(harness_args)
    report: dict = {"parity": {}, "bench_us": {}}
    for seed in seeds:
        status, rows = run(exe, ["--test-only", "--seed", str(seed), *extra], timeout)
        (out_dir / f"parity_seed{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        report["parity"][str(seed)] = {"status": status, "failed": tests_failed(rows)}
        if status != "ok":
            report["status"] = f"parity {status}" if status == "hang" else "parity " + ", ".join(tests_failed(rows)[:3])
            return report
    if stress:
        status, rows = run(exe, ["--stress", str(stress), *extra], timeout * 10)
        (out_dir / "stress.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        report["stress"] = {"status": status, "failed": tests_failed(rows)}
        if status != "ok":
            report["status"] = f"stress {status}"
            return report
    paths = []
    run(exe, [*BENCH_ARGS, *extra], timeout)  # discarded
    for i in range(runs):
        status, rows = run(exe, [*BENCH_ARGS, *extra], timeout)
        if status != "ok":
            report["status"] = f"bench {status}"
            return report
        path = out_dir / f"bench_run{i + 1}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        paths.append(path)
    _, runs_loaded = load_runs(paths)
    for (shape, variant, _, _), _ in runs_loaded[0].items():
        report["bench_us"][f"{shape}|{variant}"] = st.median(t for one in runs_loaded for (s, v, _, _), t in one.items()
                                                             if s == shape and v == variant) / 1e3
    report["status"] = "ok"
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pipelines", default="baseline_w_pp,x_pp,wx_xds_pp,wx_xds_pp_split")
    ap.add_argument("--seeds", default="1,101,202")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--stress", type=int, default=5000)
    ap.add_argument("--timeout", type=float, default=20.0, help="seconds per harness run before it counts as a hang")
    ap.add_argument("--regs", type=int, default=48, help="registers per thread the launch asks for")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "stage_b_candidates")
    ap.add_argument("--print", type=Path, help="print a summary written before and exit")
    args = ap.parse_args()
    if args.print:
        print_summary(json.loads(args.print.read_text(encoding="utf-8")))
        return
    seeds = [int(v) for v in args.seeds.split(",")]
    subprocess.run(["make", "-C", str(HARNESS_DIR), "SSE2=1", "all"], check=True, capture_output=True, text=True)
    stock_dir = args.out / "stock"
    stock_dir.mkdir(parents=True, exist_ok=True)
    harness_args = ("--regs", str(args.regs)) if args.regs != 48 else ()
    summary: dict = {"seeds": seeds, "runs": args.runs, "stress": args.stress, "timeout_s": args.timeout,
                     "regs": args.regs, "pipelines": {}}
    print(f"stock harness{'' if args.regs == 48 else f', {args.regs} registers per thread'}")
    stock = measure(BUILD_DIR / "q81_bench", stock_dir, seeds, args.runs, args.stress, args.timeout, harness_args)
    summary["stock"] = stock
    for name in args.pipelines.split(","):
        out_dir = args.out / name
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True)
        with tempfile.TemporaryDirectory(prefix="q81_pipeline_") as tmp:
            exe, sha, error = build(dataclasses.replace(Genome.baseline(), pipeline_mode=name), Path(tmp))
            if exe is None:
                summary["pipelines"][name] = {"status": error}
                print(f"{name}: {error}")
                continue
            for kept in Path(tmp).glob("*.asm"):
                shutil.copy(kept, out_dir / kept.name)
            print(f"{name}: sha {sha[:12]}")
            report = measure(exe, out_dir, seeds, args.runs, args.stress, args.timeout, harness_args)
        report["sha256"] = sha
        summary["pipelines"][name] = report
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print_summary(summary)
    print(f"\nwrote {args.out / 'summary.json'}")


def print_summary(summary: dict) -> None:
    stock = summary["stock"]
    reports = [("stock", stock), *summary["pipelines"].items()]
    for name, report in reports:
        print(f"{name:>18}: {report['status']}")
    timed = [(name, report) for name, report in reports[1:] if report.get("bench_us")]
    if not timed:
        return
    stock_us = stock["bench_us"]

    def change(report: dict, shape: str) -> str:
        return "/".join(f"{(report['bench_us'][f'{shape}|{v}'] / stock_us[f'{shape}|{v}'] - 1) * 100:+.1f}" for v in ("1w", "4w"))

    print("\nus per launch of the stock harness" + ("" if summary.get("regs", 48) == 48 else f" at {summary['regs']} registers per thread")
          + ", then each pipeline's change against it, % (1w / 4w)")
    print(f"{'shape':>11} {'stock 1w/4w':>15} " + " ".join(f"{name:>17}" for name, _ in timed))
    shapes = list(dict.fromkeys(key.split("|")[0] for key in stock_us))
    for shape in shapes:
        print(f"{shape:>11} {stock_us[f'{shape}|1w']:7.2f}/{stock_us[f'{shape}|4w']:7.2f} "
              + " ".join(f"{change(report, shape):>17}" for _, report in timed))


if __name__ == "__main__":
    main()
