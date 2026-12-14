#!/usr/bin/env python3
"""The combination without the L2 hint, hardened and timed on every shape the engine
reaches: an engineering run outside the registration.

which_gene/ showed that the loss of T* on the shapes with K 2560 is the L2 hint on
the loads of the weights. T_ef is T* with that hint taken off: the weights are read
with ef instead of ef_ltc256, everything else the same. which_gene/ chose it on six
shapes, out of fourteen combinations, so its numbers on those shapes are data of the
choice. This is the check, next to the stock harness, from a clean tree:

1. scripts/harden_candidate.py: every shape the engine reaches, on six seeds, the
   output of T_ef compared line for line with the stock harness's; then three runs
   of 50000 chained launches per kernel.
2. scripts/shape_sweep.py: the stock harness, T_ref, T* and T_ef on all thirty-one
   shapes, both kernels, five runs each. T_ef is built and timed twice, as T* was in
   shapes/: what the two readings differ by on a shape is the least a difference on
   that shape has to be to mean anything.

Nothing here is a registered run, and it changes nothing of Stage C.

Usage: harden_t_ef.py --out-dir <dir> [--runs 5]

The output folder gets the source of T_ef, the record of the parity and the stress,
the sweep of each executable, summary.json and run.log.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]  # artifacts/stage_c/tstar_hardening/
for path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import gpu_telemetry  # noqa: E402
import harden_candidate  # noqa: E402
import shape_sweep  # noqa: E402
from harden_candidate import engine_shapes  # noqa: E402
from hw_candidate import build  # noqa: E402
from hw_pipelines import BUILD_DIR  # noqa: E402
from search.emitter import render_candidate_asm  # noqa: E402
from search.genome import Genome  # noqa: E402
from stage_c_common import _utc_now, open_run_log, stage_provenance  # noqa: E402

PURPOSE = "an engineering run outside the registration: it changes nothing of Stage C"
PHASE0 = REPO_ROOT / "artifacts" / "stage_c" / "phase0" / "summary.json"
SOURCES = REPO_ROOT / "artifacts" / "stage_c" / "tstar_hardening" / "run"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--runs", type=int, default=5)
    return p.parse_args(argv)


def through(script, argv: list[str]) -> None:
    """One of the two scripts, in this process, so that what it prints lands in run.log."""
    sys.argv = [script.__name__, *argv]
    script.main()


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = _utc_now()
    if args.out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.out_dir}")
    phase0 = json.loads(PHASE0.read_text(encoding="utf-8"))
    ref = Genome.from_dict(phase0["retiming"]["t_ref"]["genome"])
    star = Genome.from_dict(phase0["retiming"]["t_star"]["genome"])
    t_ef = replace(star, w_cache_policy="ef")
    provenance = stage_provenance()
    if provenance["git_dirty"]:
        raise RuntimeError("Refusing: the git working tree is dirty; this run is recorded from a clean tree")
    gpu = gpu_telemetry.require()

    args.out_dir.mkdir(parents=True)
    with open_run_log(args.out_dir, raw_argv, utc_start, provenance), tempfile.TemporaryDirectory(prefix="stage_c_t_ef_") as tmp:
        print(json.dumps({"purpose": PURPOSE, "gpu": gpu,
                          "phase0": {"verdict": phase0["verdict"], "decided_by": phase0["decided_by"],
                                     "freezing_commit": phase0["registration"]["freezing_commit"],
                                     "git_head": phase0["provenance"]["git_head"]}}, indent=1))
        print(f"t_ef: {t_ef.pipeline_mode}, weights {t_ef.w_cache_policy}, activations {t_ef.x_cache_policy}, "
              f"pointer stride {t_ef.unroll_ptr_stride}, loads {t_ef.load_placement}", flush=True)
        source = args.out_dir / "t_ef.asm"
        source.write_text(render_candidate_asm(t_ef, sm120=False)[0], encoding="utf-8")

        # 1. Every shape the engine reaches, six seeds, against the stock harness; the long stress.
        hardening = args.out_dir / "hardening"
        through(harden_candidate, [str(source), "--out", str(hardening)])
        hard = json.loads((hardening / "hardening.json").read_text(encoding="utf-8"))

        # 2. Every shape the engine reaches, both kernels, next to the stock harness, T_ref and T*.
        shapes = engine_shapes()
        names = ",".join(f"{m}x{k}" for m, k in shapes)
        built = {"stock": BUILD_DIR / "q81_bench"}
        for name, path in (("t_ref", SOURCES / "t_ref.asm"), ("t_star", SOURCES / "t_star.asm"),
                           ("t_ef", source), ("t_ef_again", source)):
            # Each into a folder of its own: the build writes fixed names into the folder it is given.
            (Path(tmp) / name).mkdir()
            built[name] = build(path, Path(tmp) / name)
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
            row = {"engine": sweeps["stock"]["shapes"][key]["engine"], "bytes_160": sweeps["stock"]["shapes"][key]["bytes_160"]}
            for kernel in ("1w", "4w"):
                ns = {name: sweeps[name]["shapes"][key]["ns_per_launch"][kernel] for name in built}
                row[kernel] = {"ns": ns,
                               "vs_stock_pct": {name: (ns[name] / ns["stock"] - 1) * 100 for name in built},
                               "vs_t_ref_pct": {name: (ns[name] / ns["t_ref"] - 1) * 100 for name in built},
                               "again_vs_t_ef_pct": (ns["t_ef_again"] / ns["t_ef"] - 1) * 100}
            table[key] = row
        checks = {
            "t_ef_parity_lines_equal_to_stock": hard["all_equal_to_stock"],
            "t_ef_stress_pass": hard["stress"]["pass"],
        }
        summary = {
            "stage": "tstar_t_ef",
            "registration": {"registered": False, "purpose": PURPOSE},
            "phase0": {"git_head": phase0["provenance"]["git_head"], "freezing_commit": phase0["registration"]["freezing_commit"],
                       "verdict": phase0["verdict"], "decided_by": phase0["decided_by"]},
            "genomes": {"t_ref": ref.to_dict(), "t_star": star.to_dict(), "t_ef": t_ef.to_dict()},
            "checks": checks,
            "all_pass": all(checks.values()),
            "hardening": hard,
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

        print(f"\n{'shape':>11} {'k':3} {'stock':>9} {'T_ref':>9} {'T*':>9} {'T_ef':>9} {'again':>9} {'T_ef vs stock':>13} "
              f"{'vs T_ref':>9} {'vs T*':>8} {'again vs T_ef':>13}  us")
        for key, row in table.items():
            for kernel in ("1w", "4w"):
                c = row[kernel]
                mark = "engine" if kernel == row["engine"] else ""
                print(f"{key:>11} {kernel:3} {c['ns']['stock']/1e3:9.2f} {c['ns']['t_ref']/1e3:9.2f} {c['ns']['t_star']/1e3:9.2f} "
                      f"{c['ns']['t_ef']/1e3:9.2f} {c['ns']['t_ef_again']/1e3:9.2f} {c['vs_stock_pct']['t_ef']:+12.1f} % "
                      f"{c['vs_t_ref_pct']['t_ef']:+8.1f} % {(c['ns']['t_ef'] / c['ns']['t_star'] - 1) * 100:+7.1f} % "
                      f"{c['again_vs_t_ef_pct']:+12.1f} %  {mark}")
        engine_rows = [row[row["engine"]] for row in table.values()]
        every = [row[kernel] for row in table.values() for kernel in ("1w", "4w")]

        def span(values: list[float]) -> str:
            return f"{min(values):+.1f} % to {max(values):+.1f} %"

        print(f"\nthe two readings of T_ef differ by at most {max(abs(r['again_vs_t_ef_pct']) for r in every):.1f} % "
              f"over every shape and kernel")
        print(f"on the engine's kernel of each of the {len(table)} shapes: T_ef against stock "
              f"{span([r['vs_stock_pct']['t_ef'] for r in engine_rows])}; against T_ref "
              f"{span([r['vs_t_ref_pct']['t_ef'] for r in engine_rows])}; against T* "
              f"{span([(r['ns']['t_ef'] / r['ns']['t_star'] - 1) * 100 for r in engine_rows])}")
        for name, value_of in (("stock", lambda c: c["vs_stock_pct"]["t_ef"]),
                               ("T_ref", lambda c: c["vs_t_ref_pct"]["t_ef"]),
                               ("T*", lambda c: (c["ns"]["t_ef"] / c["ns"]["t_star"] - 1) * 100)):
            behind = [f"{key} {kernel} {value_of(row[kernel]):+.1f} %" for key, row in table.items() for kernel in ("1w", "4w")
                      if value_of(row[kernel]) > 0.5]
            print(f"over all {len(every)} pairs of shape and kernel, T_ef is more than 0.5 % behind {name} on {len(behind)}: "
                  + (", ".join(behind) if behind else "none"))
        print(f"\nall checks pass: {summary['all_pass']}")
        for name, value in checks.items():
            print(f"  {name}: {value}")
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
