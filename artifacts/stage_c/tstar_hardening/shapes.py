#!/usr/bin/env python3
"""The fastest combination of the registered Phase 0 on every shape the engine reaches:
an engineering run outside the registration.

The table of the hardening run covers the nine shapes of the harness. The engine
reaches thirty-one. This times the stock harness, the default combination T_ref and
T*, both kernels, on all of them with scripts/shape_sweep.py, five runs each, from a
clean tree, and writes what T* and T_ref cost against the stock harness on every shape
and kernel. T* is built and timed twice, once more under its own name: what the two
readings of one kernel differ by on a shape is the least a difference on that shape
has to be to mean anything. Nothing here is a registered run, and it changes nothing
of Stage C.

Usage: shapes.py --out-dir <dir>

The output folder gets the sweep of each, summary.json and run.log.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]  # artifacts/stage_c/tstar_hardening/
for path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import gpu_telemetry  # noqa: E402
import shape_sweep  # noqa: E402
from harden_candidate import engine_shapes  # noqa: E402
from hw_candidate import build  # noqa: E402
from hw_pipelines import BUILD_DIR  # noqa: E402
from stage_c_common import _utc_now, open_run_log, stage_provenance  # noqa: E402

PURPOSE = "an engineering run outside the registration: it changes nothing of Stage C"
SOURCES = REPO_ROOT / "artifacts" / "stage_c" / "tstar_hardening" / "run"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--runs", type=int, default=5)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = _utc_now()
    if args.out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.out_dir}")
    provenance = stage_provenance()
    if provenance["git_dirty"]:
        raise RuntimeError("Refusing: the git working tree is dirty; this run is recorded from a clean tree")
    gpu = gpu_telemetry.require()
    shapes = engine_shapes()
    names = ",".join(f"{m}x{k}" for m, k in shapes)

    args.out_dir.mkdir(parents=True)
    with open_run_log(args.out_dir, raw_argv, utc_start, provenance), tempfile.TemporaryDirectory(prefix="stage_c_shapes_") as tmp:
        print(json.dumps({"purpose": PURPOSE, "gpu": gpu, "shapes": len(shapes)}, indent=1))
        # Each into a folder of its own: the build writes fixed names into the folder it is given.
        built = {"stock": BUILD_DIR / "q81_bench"}
        for name, source in (("t_ref", "t_ref.asm"), ("t_star", "t_star.asm"), ("t_star_again", "t_star.asm")):
            (Path(tmp) / name).mkdir()
            built[name] = build(SOURCES / source, Path(tmp) / name)
        sweeps = {}
        for name, exe in built.items():
            out = args.out_dir / f"{name}.json"
            print(f"\n== {name}", flush=True)
            sys.argv = ["shape_sweep.py", str(exe), "--shapes", names, "--runs", str(args.runs), "--out", str(out)]
            shape_sweep.main()
            sweeps[name] = json.loads(out.read_text(encoding="utf-8"))

        table = {}
        rejected = [f"{m}x{k}" for m, k in shapes if "rejected" in sweeps["stock"]["shapes"][f"{m}x{k}"]]
        for m, k in shapes:
            key = f"{m}x{k}"
            if key in rejected:
                continue
            engine = sweeps["stock"]["shapes"][key]["engine"]
            row = {"engine": engine, "bytes_160": sweeps["stock"]["shapes"][key]["bytes_160"]}
            for kernel in ("1w", "4w"):
                stock = sweeps["stock"]["shapes"][key]["ns_per_launch"][kernel]
                t_ref = sweeps["t_ref"]["shapes"][key]["ns_per_launch"][kernel]
                t_star = sweeps["t_star"]["shapes"][key]["ns_per_launch"][kernel]
                again = sweeps["t_star_again"]["shapes"][key]["ns_per_launch"][kernel]
                row[kernel] = {"stock_ns": stock, "t_ref_ns": t_ref, "t_star_ns": t_star, "t_star_again_ns": again,
                               "t_star_vs_stock_pct": (t_star / stock - 1) * 100, "t_star_vs_t_ref_pct": (t_star / t_ref - 1) * 100,
                               "t_ref_vs_stock_pct": (t_ref / stock - 1) * 100, "again_vs_t_star_pct": (again / t_star - 1) * 100}
            table[key] = row
        summary = {
            "stage": "tstar_shapes",
            "registration": {"registered": False, "purpose": PURPOSE},
            "settings": {"shapes": [f"{m}x{k}" for m, k in shapes], "runs": args.runs, "rounds": sweeps["stock"]["rounds"],
                         "iters": sweeps["stock"]["iters"], "seed": sweeps["stock"]["seed"], "threshold": sweeps["stock"]["threshold"]},
            "benchmarks": {name: sweep["bench"] for name, sweep in sweeps.items()},
            "rejected_shapes": rejected,
            "table": table,
            "gpu": {"source": gpu_telemetry.source(), "start": gpu, "end": gpu_telemetry.sample()},
            "provenance": provenance,
            "utc_start": utc_start,
            "utc_end": _utc_now(),
        }
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

        print(f"\n{'shape':>11} {'k':3} {'stock':>9} {'T_ref':>9} {'T*':>9} {'again':>9} {'T* vs stock':>11} {'T* vs T_ref':>11} "
              f"{'T_ref vs stock':>13} {'again vs T*':>11}  us")
        for key, row in table.items():
            for kernel in ("1w", "4w"):
                c = row[kernel]
                mark = "engine" if kernel == row["engine"] else ""
                print(f"{key:>11} {kernel:3} {c['stock_ns']/1e3:9.2f} {c['t_ref_ns']/1e3:9.2f} {c['t_star_ns']/1e3:9.2f} "
                      f"{c['t_star_again_ns']/1e3:9.2f} {c['t_star_vs_stock_pct']:+10.1f} % {c['t_star_vs_t_ref_pct']:+10.1f} % "
                      f"{c['t_ref_vs_stock_pct']:+12.1f} % {c['again_vs_t_star_pct']:+10.1f} %  {mark}")
        engine_rows = [row[row["engine"]] for row in table.values()]
        every = [row[kernel] for row in table.values() for kernel in ("1w", "4w")]
        print(f"\nthe two readings of T* differ by at most {max(abs(r['again_vs_t_star_pct']) for r in every):.1f} % over every shape and kernel")
        print(f"on the engine's kernel of each of the {len(table)} shapes: T* against stock from "
              f"{min(r['t_star_vs_stock_pct'] for r in engine_rows):+.1f} % to {max(r['t_star_vs_stock_pct'] for r in engine_rows):+.1f} %; "
              f"T* against T_ref from {min(r['t_star_vs_t_ref_pct'] for r in engine_rows):+.1f} % to "
              f"{max(r['t_star_vs_t_ref_pct'] for r in engine_rows):+.1f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
