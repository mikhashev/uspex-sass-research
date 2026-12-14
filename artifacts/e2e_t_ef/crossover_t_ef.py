#!/usr/bin/env python3
"""The choice between the two kernels on the grid of Stage B, once more, with the kernels of T_ef:
which kernel is faster in every cell (M, K), and what each rule of choice costs.

The rule of the engine gives the four-warp kernel to every shape with M at most 5120. Stage B
timed both kernels of the stock harness on 90 cells with the two interleaved in every round
(artifacts/stage_b_dispatch/) and found that rule 6.5 % behind the faster kernel on average
and 50 % at most. That was on the stock kernels. This times the stock harness and a harness
with the two kernels of T_ef on the same 90 cells in one session, five runs each, from a
clean tree, and says for three rules of choice how far behind the faster kernel each leaves
each cell: the rule of the engine, the rule of Stage B (the four-warp kernel while K is at
least 4096 and M at least 1536), and the better kernel of each cell, which is what a perfect
rule would give. A cell counts against a rule only when the rule's kernel is slower than the
other by more than the margin, so that noise is not taken for a wrong choice.

Nothing here is a registered run.

Usage: crossover_t_ef.py --out-dir <dir> [--runs 5] [--margin-pct 0.5]

The output folder gets the sweep of each harness, summary.json and run.log.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import gpu_telemetry  # noqa: E402
import shape_sweep  # noqa: E402
from hw_candidate import build  # noqa: E402
from hw_pipelines import BUILD_DIR  # noqa: E402
from stage_c_common import _utc_now, open_run_log, stage_provenance  # noqa: E402

PURPOSE = "an engineering run outside the registration: it changes nothing of Stage C"
SOURCE = REPO_ROOT / "artifacts" / "stage_c" / "tstar_hardening" / "run_t_ef" / "t_ef.asm"
GRID = REPO_ROOT / "artifacts" / "stage_b_dispatch" / "crossover.json"
THRESHOLD = 5120  # the largest M the engine gives to the four-warp kernel
RULES = {
    "engine": lambda m, k: "4w" if m <= THRESHOLD else "1w",
    "stage_b": lambda m, k: "4w" if k >= 4096 and m >= 1536 else "1w",
    "faster_of_each_cell": None,  # filled in from the timings: the perfect rule
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--margin-pct", type=float, default=0.5)
    return p.parse_args(argv)


def judge(table: dict, margin_pct: float) -> dict:
    """For every rule: how far behind the faster kernel it leaves each cell, and on how many cells it takes the slower one by more than the margin."""
    out = {}
    for name, rule in RULES.items():
        behind = []
        for key, cell in table.items():
            m, k = cell["M"], cell["K"]
            chosen = cell["faster"] if rule is None else rule(m, k)
            behind.append((cell["ns"][chosen] / min(cell["ns"].values()) - 1) * 100)
        out[name] = {"behind_faster_pct": {"mean": sum(behind) / len(behind), "max": max(behind)},
                     "cells_slower_than_the_other_by_more_than_the_margin": sum(b > margin_pct for b in behind),
                     "cells_slower_by_more_than_2_pct": sum(b > 2.0 for b in behind)}
    return out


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
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    cells = grid["shapes"]
    names = ",".join(cells)

    args.out_dir.mkdir(parents=True)
    with open_run_log(args.out_dir, raw_argv, utc_start, provenance), tempfile.TemporaryDirectory(prefix="e2e_crossover_") as tmp:
        print(json.dumps({"purpose": PURPOSE, "gpu": gpu, "cells": len(cells), "grid": {"runs": grid["runs"], "rounds": grid["rounds"],
                          "iters": grid["iters"], "seed": grid["seed"]}}, indent=1))
        work = Path(tmp) / "t_ef"
        work.mkdir()  # the build writes its object and its executable into this folder
        built = {"stock": BUILD_DIR / "q81_bench", "t_ef": build(SOURCE, work)}
        sweeps = {}
        for name, exe in built.items():
            out = args.out_dir / f"{name}.json"
            print(f"\n== {name}", flush=True)
            sys.argv = ["shape_sweep.py", str(exe), "--shapes", names, "--runs", str(args.runs), "--out", str(out)]
            shape_sweep.main()
            sweeps[name] = json.loads(out.read_text(encoding="utf-8"))

        table, rejected = {}, []
        for key, cell in cells.items():
            got = {name: sweeps[name]["shapes"].get(key) for name in built}
            if any("ns_per_launch" not in g for g in got.values()):
                rejected.append(key)
                continue
            m, k = cell["M"], cell["K"]
            ns = {name: got[name]["ns_per_launch"] for name in built}
            row = {"M": m, "K": k, "bytes_160": got["stock"]["bytes_160"]}
            for name in built:
                t1, t4 = ns[name]["1w"], ns[name]["4w"]
                row[name] = {"ns": ns[name], "4w_over_1w_pct": (t4 / t1 - 1) * 100, "faster": "1w" if t1 < t4 else "4w"}
            table[key] = row
        verdict = {}
        for name in ("stock", "t_ef"):
            cells_of = {key: {"M": r["M"], "K": r["K"], "ns": r[name]["ns"], "faster": r[name]["faster"]} for key, r in table.items()}
            verdict[name] = judge(cells_of, args.margin_pct)
        summary = {
            "stage": "e2e_crossover", "registration": {"registered": False, "purpose": PURPOSE},
            "settings": {"cells": len(cells), "rejected": rejected, "runs": args.runs, "rounds": sweeps["stock"]["rounds"],
                         "iters": sweeps["stock"]["iters"], "seed": sweeps["stock"]["seed"], "margin_pct": args.margin_pct,
                         "threshold": THRESHOLD, "stage_b_rule": "4w while K >= 4096 and M >= 1536, else 1w"},
            "rules": verdict, "table": table,
            "gpu": {"source": gpu_telemetry.source(), "start": gpu, "end": gpu_telemetry.sample()},
            "provenance": provenance, "utc_start": utc_start, "utc_end": _utc_now(),
        }
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

        for name in ("stock", "t_ef"):
            print(f"\n{name}: how far behind the faster kernel each rule leaves a cell, % of the cell's time under the rule")
            for rule, v in verdict[name].items():
                print(f"  {rule:20} mean {v['behind_faster_pct']['mean']:+.2f} %, at most {v['behind_faster_pct']['max']:+.2f} %; "
                      f"slower than the other kernel by more than {args.margin_pct:g} % on "
                      f"{v['cells_slower_than_the_other_by_more_than_the_margin']} of {len(table)}, by more than 2 % on {v['cells_slower_by_more_than_2_pct']}")
        ms, ks = sorted({r["M"] for r in table.values()}), sorted({r["K"] for r in table.values()})
        for name in ("stock", "t_ef"):
            print(f"\n{name}: t(4w) / t(1w) - 1, %; positive, the one-warp kernel is faster")
            print("K \\ M " + " ".join(f"{m:>7}" for m in ms))
            for k in ks:
                print(f"{k:5} " + " ".join(
                    (f"{table[f'{m}x{k}'][name]['4w_over_1w_pct']:+7.1f}" if f"{m}x{k}" in table else f"{'-':>7}") for m in ms))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
