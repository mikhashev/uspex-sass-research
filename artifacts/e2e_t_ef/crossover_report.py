#!/usr/bin/env python3
"""The grid of crossover/ read three ways, and the shapes it does not hold.

1. What each rule of choice leaves on the cells: the rule of the engine, the rule of Stage B
   (the four-warp kernel while K is at least 4096 and M at least 1536), and for every cell
   where the rule of Stage B leaves more than the margin, the two timings.
2. Where the faster kernel is not the same for the stock kernels and for the kernels of the
   candidate, beyond the margin on either side.
3. The candidate against stock, kernel by kernel, on the cells of the grid.
4. The hold-out: the shapes of the sweep of 31 shapes that are not cells of the grid, with the
   rule of Stage B applied to the two readings of the candidate. The rule was chosen in Stage B,
   on the stock kernels and on the grid; these shapes took no part in it.
5. Every reading of the cell that was not stable in the sweep, from every sweep record of the
   stage: both kernels, so that the two modes are both on the table.

Usage: crossover_report.py --crossover <dir> [--hardening artifacts/stage_c/tstar_hardening]
                          [--grid artifacts/stage_b_dispatch/crossover.json]
                          [--cell 4096x1024] [--margin-pct 0.5] [--out <file>]

The timings are the medians the sweep records, in microseconds per launch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RULES = {
    "engine": lambda m, k: "4w" if m <= 5120 else "1w",
    "stage_b": lambda m, k: "4w" if k >= 4096 and m >= 1536 else "1w",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--crossover", type=Path, required=True)
    p.add_argument("--hardening", type=Path, default=REPO_ROOT / "artifacts" / "stage_c" / "tstar_hardening")
    p.add_argument("--grid", type=Path, default=REPO_ROOT / "artifacts" / "stage_b_dispatch" / "crossover.json")
    p.add_argument("--cell", default="4096x1024")
    p.add_argument("--margin-pct", type=float, default=0.5)
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


def rule_losses(table: dict, name: str, rule) -> list[tuple[float, str, str, dict]]:
    """Per cell: how far behind the faster kernel the rule leaves it, the kernel it chose, the timings."""
    out = []
    for key, cell in table.items():
        ns = cell[name]["ns"]
        chosen = rule(cell["M"], cell["K"])
        out.append(((ns[chosen] / min(ns.values()) - 1) * 100, key, chosen, ns))
    return out


def report(args: argparse.Namespace) -> str:
    summary = json.loads((args.crossover / "summary.json").read_text(encoding="utf-8"))
    table = summary["table"]
    grid = json.loads(args.grid.read_text(encoding="utf-8"))["shapes"]
    margin = args.margin_pct
    lines = [f"grid of {len(table)} cells, {summary['utc_start']} to {summary['utc_end']}; "
             f"runs {summary['settings']['runs']}, rounds {summary['settings']['rounds']}, iters {summary['settings']['iters']}; margin {margin:g} %"]

    lines.append("\n1. how far behind the faster kernel each rule leaves a cell, in percent of the cell's time under the rule")
    for name in ("stock", "t_ef"):
        lines.append(f"  {name}:")
        for rule_name, rule in RULES.items():
            losses = [l for l, *_ in rule_losses(table, name, rule)]
            lines.append(f"    {rule_name:8} mean {sum(losses) / len(losses):+.2f} %, at most {max(losses):+.2f} %")
        rows = sorted(rule_losses(table, name, RULES["stage_b"]), reverse=True)
        lines.append(f"    cells where the rule of Stage B leaves more than {margin:g} % ({sum(l > margin for l, *_ in rows)}):")
        for loss, key, chosen, ns in rows:
            if loss > margin:
                lines.append(f"      {key:>11}  {loss:+.2f} %  the rule takes {chosen}; 1w {ns['1w'] / 1e3:.2f} us, 4w {ns['4w'] / 1e3:.2f} us")

    lines.append(f"\n2. cells where the faster kernel differs between stock and the candidate, beyond {margin:g} % on either side")
    lines.append("   (t(4w) / t(1w) - 1; positive, the one-warp kernel is faster)")
    flips = [(key, c["stock"]["4w_over_1w_pct"], c["t_ef"]["4w_over_1w_pct"]) for key, c in table.items()
             if (c["stock"]["4w_over_1w_pct"] > margin and c["t_ef"]["4w_over_1w_pct"] < -margin)
             or (c["stock"]["4w_over_1w_pct"] < -margin and c["t_ef"]["4w_over_1w_pct"] > margin)]
    for key, a, b in sorted(flips, key=lambda r: (table[r[0]]["K"], table[r[0]]["M"])):
        lines.append(f"      {key:>11}  stock {a:+.2f} %  candidate {b:+.2f} %")
    lines.append(f"   {len(flips)} cells")

    lines.append("\n3. the candidate against stock, kernel by kernel (time change in percent; negative, the candidate is faster)")
    for kernel in ("1w", "4w"):
        change = {key: (c["t_ef"]["ns"][kernel] / c["stock"]["ns"][kernel] - 1) * 100 for key, c in table.items()}
        values = sorted(change.values())
        slower = sorted((key, v) for key, v in change.items() if v > margin)
        lines.append(f"    {kernel}: least {values[0]:+.2f} %, median {values[len(values) // 2]:+.2f} %, most {values[-1]:+.2f} %; "
                     f"faster on {sum(v < 0 for v in values)} of {len(values)}; slower by more than {margin:g} % on {len(slower)}")
        for key, v in slower:
            lines.append(f"      {key:>11}  {v:+.2f} %")

    lines.append("\n4. hold-out: shapes of the sweep of 31 shapes that are not cells of the grid")
    sweeps = {name: json.loads((args.hardening / "run_t_ef" / f"{name}.json").read_text(encoding="utf-8"))["shapes"]
              for name in ("stock", "t_ef", "t_ef_again")}
    hold = sorted(set(sweeps["t_ef"]) - set(grid), key=lambda k: (int(k.split("x")[1]), int(k.split("x")[0])))
    lines.append("   timings in microseconds per launch; the rule of Stage B applied to the candidate, both readings")
    lines.append(f"   {'shape':>12}  {'stock 1w':>8} {'4w':>8}  {'cand 1w':>8} {'4w':>8} {'rule':>4} {'left':>7}  {'again 1w':>9} {'4w':>8} {'rule':>4} {'left':>7}")
    left_all = []
    for key in hold:
        m, k = (int(x) for x in key.split("x"))
        row = [f"   {key:>12}", f"{sweeps['stock'][key]['ns_per_launch']['1w'] / 1e3:8.2f}", f"{sweeps['stock'][key]['ns_per_launch']['4w'] / 1e3:8.2f}"]
        for name in ("t_ef", "t_ef_again"):
            ns = sweeps[name][key]["ns_per_launch"]
            chosen = RULES["stage_b"](m, k)
            left = (ns[chosen] / min(ns.values()) - 1) * 100
            left_all.append(left)
            row += [f"{ns['1w'] / 1e3:8.2f}", f"{ns['4w'] / 1e3:8.2f}", f"{chosen:>4}", f"{left:+6.2f}%"]
        lines.append("  ".join(row))
    lines.append(f"   {len(hold)} shapes; the most the rule leaves on them: {max(left_all):+.2f} %; "
                 f"more than {margin:g} % on {sum(l > margin for l in left_all)} of {len(left_all)} readings")

    lines.append(f"\n5. every reading of {args.cell} in the sweep records of the stage, both kernels, microseconds per launch")
    for folder in [*sorted(p for p in args.hardening.iterdir() if p.is_dir() and p.name != "__pycache__"), args.crossover]:
        for path in sorted(folder.glob("*.json")):
            shapes = json.loads(path.read_text(encoding="utf-8")).get("shapes")
            if not shapes or args.cell not in shapes or "ns_per_launch" not in shapes[args.cell]:
                continue
            ns = shapes[args.cell]["ns_per_launch"]
            lines.append(f"   {folder.name:>14} {path.stem:>10}: 1w {ns['1w'] / 1e3:.2f}  4w {ns['4w'] / 1e3:.2f}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    text = report(args)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
