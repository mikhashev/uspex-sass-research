#!/usr/bin/env python3
"""The rounds inside calls of the stock kernel, to see where a slow call is slow.

A few calls of the stock kernel take about 1 % longer than the rest, the first call
after the GPU has idled among them. This runs the stock kernel alone: some calls, each
after a pause, then many back to back, and keeps every timed sample of every call with
the readings of the GPU around it. The stock kernel only: no candidate is timed, and
nothing here is a registered run.

Usage: rounds_check.py --out-dir <dir> [--after-idle 3] [--idle 6] [--back-to-back 60]
                        [--shape 5120 25600] [--rounds 4 --iters 32 --l2-mb 3]

The output folder gets run.log, calls.jsonl and summary.json. A call is called slow
here when its median is more than 0.5 % above the lowest median of the run.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]  # artifacts/stage_c/stock_rounds_check/
for path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import gpu_telemetry  # noqa: E402
from hw_pipelines import HARNESS_DIR, tests_failed  # noqa: E402
from search.emitter import assemble_candidate  # noqa: E402
from search.genome import Genome  # noqa: E402
from stage_c_common import _utc_now, open_run_log, stage_provenance  # noqa: E402

SLOW_ABOVE = 0.005


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--after-idle", type=int, default=3, help="calls made one after another, each after the pause")
    p.add_argument("--idle", type=float, default=6.0, help="the pause before each of those calls, in seconds")
    p.add_argument("--back-to-back", type=int, default=60, help="calls made one right after another")
    p.add_argument("--shape", nargs=2, type=int, default=[5120, 25600], metavar=("M", "K"))
    p.add_argument("--variant", choices=("1w", "4w"), default="4w")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--iters", type=int, default=32)
    p.add_argument("--l2-mb", type=int, default=3)
    args = p.parse_args(argv)
    if args.after_idle < 0 or args.back_to_back < 1 or args.idle < 0 or min(args.rounds, args.iters, args.l2_mb) < 1:
        raise ValueError("--after-idle and --idle must not be negative, --back-to-back, --rounds, --iters and --l2-mb positive")
    return args


def build_stock(work: Path) -> Path:
    """The stock kernel in the harness, linked as the evaluator links a candidate."""
    needed = [HARNESS_DIR / "build" / f"{name}.o" for name in ("q81_bench", "nvrm", "syscalls", "math")]
    if not all(p.is_file() for p in needed):
        subprocess.run(["make", "-C", str(HARNESS_DIR), "SSE2=1", "all"], check=True, capture_output=True)
    ok, obj, _, _, reason = assemble_candidate(Genome.baseline(), work, sm120=False)
    if not ok or obj is None:
        raise RuntimeError(f"the stock kernel does not assemble: {reason}")
    exe = work / "q81_bench_stock"
    res = subprocess.run(["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(exe), str(obj), *map(str, needed)],
                         capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ld: {res.stderr[:200]}")
    return exe


def one_call(exe: Path, args: argparse.Namespace) -> dict:
    cmd = [str(exe), "--seed", "101", "--l2-mb", str(args.l2_mb), "--iters", str(args.iters), "--rounds", str(args.rounds),
           "--shape", str(args.shape[0]), str(args.shape[1])]
    before = gpu_telemetry.sample()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    after = gpu_telemetry.sample()
    rows = []
    for line in res.stdout.splitlines():
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    samples: dict[str, list[float]] = {}
    for r in rows:
        if r.get("kind") == "bench" and r.get("elapsed_ns") and r.get("iters"):
            samples.setdefault(f"{r.get('variant')} round {r.get('round')} slot {r.get('slot')}", []).append(
                r["elapsed_ns"] / (r["iters"] * 1000.0))
    mine = [x for key, values in samples.items() if key.startswith(args.variant) for x in values]
    return {"returncode": res.returncode, "failed": tests_failed(rows), "median_us": statistics.median(mine) if mine else None,
            "samples_us": samples, "telemetry": {"before": before, "after": after}}


def describe(name: str, rows: list[dict], floor: float) -> dict:
    medians = [r["median_us"] for r in rows if r["median_us"] is not None]
    slow = [r for r in rows if r["median_us"] is not None and r["median_us"] > floor * (1 + SLOW_ABOVE)]
    return {"calls": len(rows), "timed": len(medians), "failed": sum(1 for r in rows if r["returncode"] != 0 or r["failed"]),
            "slow": len(slow), "medians_us": {"min": min(medians), "median": statistics.median(medians), "max": max(medians)} if medians else None,
            "slow_calls": [{"call": r["call"], "median_us": r["median_us"],
                            "samples_slow": f"{sum(1 for v in r['samples_us'].values() for x in v if x > floor * (1 + SLOW_ABOVE))} of {sum(len(v) for v in r['samples_us'].values())}"}
                           for r in slow]}


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = _utc_now()
    if args.out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.out_dir}")
    provenance = stage_provenance()
    first = gpu_telemetry.require()

    args.out_dir.mkdir(parents=True)
    with open_run_log(args.out_dir, raw_argv, utc_start, provenance):
        print(json.dumps({"gpu": first}, indent=1))
        rows: list[dict] = []
        with tempfile.TemporaryDirectory(prefix="stock_rounds_") as tmp:
            exe = build_stock(Path(tmp))
            for name, pauses in (("after_idle", [args.idle] * args.after_idle), ("back_to_back", [0.0] * args.back_to_back)):
                for i, pause in enumerate(pauses, 1):
                    if pause:
                        time.sleep(pause)
                    row = {"group": name, "call": i, "pause_s": pause, **one_call(exe, args)}
                    rows.append(row)
                    with (args.out_dir / "calls.jsonl").open("a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps(row) + "\n")
                    timed = [x for key, values in row["samples_us"].items() if key.startswith(f"{args.variant} round") for x in values]
                    print(f"{name:12} call {i:2d}: median {row['median_us']:.3f} us, samples {min(timed):.2f}..{max(timed):.2f}, "
                          f"before sm {row['telemetry']['before'].get('sm_clock_mhz')} MHz {row['telemetry']['before'].get('pstate')}, "
                          f"after {row['telemetry']['after'].get('sm_clock_mhz')} MHz {row['telemetry']['after'].get('temp_c')} C", flush=True)
        timed = [r["median_us"] for r in rows if r["median_us"] is not None]
        floor = min(timed)
        groups = {name: describe(name, [r for r in rows if r["group"] == name], floor) for name in ("after_idle", "back_to_back")}
        summary = {
            "stage": "stock_rounds_check",
            "registration": {"registered": False, "purpose": "the stock kernel alone, no candidate timed"},
            "settings": {"shape": args.shape, "variant": args.variant, "rounds": args.rounds, "iters": args.iters, "l2_mb": args.l2_mb,
                         "after_idle": args.after_idle, "idle_s": args.idle, "back_to_back": args.back_to_back, "slow_above": SLOW_ABOVE},
            "lowest_median_us": floor,
            **groups,
            "telemetry": {"source": gpu_telemetry.source(), "start": first,
                          "all": gpu_telemetry.summarize(gpu_telemetry.all_readings(rows))},
            "provenance": provenance,
            "utc_start": utc_start,
            "utc_end": _utc_now(),
        }
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(f"\nlowest median {floor:.3f} us; slow is more than {SLOW_ABOVE:.1%} above it")
        for name, g in groups.items():
            print(f"{name}: {g['slow']} of {g['timed']} calls slow; medians {g['medians_us']['min']:.2f}..{g['medians_us']['max']:.2f}, "
                  f"median {g['medians_us']['median']:.2f}; failed {g['failed']}")
        print(gpu_telemetry.describe(summary["telemetry"]))
    return 0 if all(g["failed"] == 0 for g in groups.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
