#!/usr/bin/env python3
"""Sweeps harness/q81_bench over what separates a kernel's time from the rest of a
launch, and writes one JSON summary. Every number is a median over the (round,
slot) samples of all runs of a setting.

  iters  --iters over the shape table. A chain of i dependent launches takes
          i * (kernel + turnaround) + C, C the fixed cost of a chain, so the
          least-squares line of t(i) against 1/i gives C and the asymptote.
  l2     --l2-mb over the shape table: time against n_rot, the number of rotated
          weight copies the chain cycles through, which brackets the L2 capacity.
  tiny   --shape over weights that sit in L2, at iters 1 and the largest iters:
          the per-launch turnaround of the dependent chain, where the kernel is
          short.

Usage: bench_sweeps.py <q81_bench> <out.json> [--runs 5] [--rounds 6]
                      [--iters 1,4,16,32] [--l2-mb 1,2,3,4,8,16,64]
                      [--tiny 64x256,256x256,1024x256,4096x256,1024x1024]
                      [--peak-gbps 360]
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

Key = tuple[str, str]  # (shape, variant)


def run(args: list[str]) -> tuple[dict[Key, float], dict]:
    """Run the harness once: {key: ns per launch}, and the init line and per-key n_rot and bytes."""
    res = subprocess.run(args, capture_output=True, text=True, check=True)
    cells: dict[Key, list[float]] = defaultdict(list)
    meta: dict = {}
    for line in res.stdout.splitlines():
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        if row["kind"] == "bench":
            cells[(row["shape"], row["variant"])].append(row["elapsed_ns"] / row["iters"])
            meta[(row["shape"], row["variant"])] = (row["n_rot"], row["bytes_160"])
        elif row["kind"] == "init":
            meta["init"] = row
    if "init" not in meta or not cells:
        raise RuntimeError(f"{' '.join(args)}: no bench lines")
    return {key: st.median(vals) for key, vals in cells.items()}, meta


def measure(base: list[str], setting: list[str], runs: int) -> dict[Key, tuple[float, int, int]]:
    """One discarded run, then runs measured: {key: (median ns per launch over all runs, n_rot, bytes_160)}."""
    run(base + setting)
    samples: dict[Key, list[float]] = defaultdict(list)
    meta = {}
    for _ in range(runs):
        cells, meta = run(base + setting)
        for key, median in cells.items():
            samples[key].append(median)
    return {key: (st.median(vals), *meta[key]) for key, vals in samples.items()}


def by_size(cells: dict) -> list[Key]:
    return sorted(cells, key=lambda k: (cells[k][2], k[1]))


def line_through(points: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Least-squares y = slope * x + intercept; returns (slope, intercept, largest residual)."""
    n = len(points)
    x_mean = sum(x for x, _ in points) / n
    y_mean = sum(y for _, y in points) / n
    slope = sum((x - x_mean) * (y - y_mean) for x, y in points) / sum((x - x_mean) ** 2 for x, _ in points)
    intercept = y_mean - slope * x_mean
    resid = max(abs(y - (slope * x + intercept)) for x, y in points)
    return slope, intercept, resid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bench", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", default="1,4,16,32")
    ap.add_argument("--l2-mb", default="1,2,3,4,8,16,64")
    ap.add_argument("--tiny", default="64x256,256x256,1024x256,4096x256,1024x1024")
    ap.add_argument("--peak-gbps", type=float, default=360.0)
    args = ap.parse_args()
    iters_list = [int(v) for v in args.iters.split(",")]
    l2_list = [int(v) for v in args.l2_mb.split(",")]
    tiny_list = [tuple(int(n) for n in s.split("x")) for s in args.tiny.split(",")]
    top = max(iters_list)
    if 1 not in iters_list or len(set(iters_list)) != len(iters_list):
        sys.exit("--iters needs a 1 in it and no repeats")
    base = [str(args.bench), "--bench-only", "--rounds", str(args.rounds)]
    summary: dict = {"bench": args.bench.name, "runs_per_setting": args.runs, "rounds": args.rounds,
                     "peak_gbps": args.peak_gbps, "iters": {}, "l2": {}, "tiny": {}}

    table = {i: measure(base, ["--iters", str(i)], args.runs) for i in iters_list}
    print(f"== iters sweep: medians of {args.runs * args.rounds * 2} samples per cell; "
          f"t(i) = asymptote + C / i, C the fixed cost of a chain")
    print(f"{'shape':>11} {'v':>2} " + " ".join(f"{'t' + str(i):>8}" for i in iters_list)
          + f" {'C us':>6} {'asym us':>8} {'resid ns':>8} {'GB/s':>6} {'%peak':>6}")
    for key in by_size(table[top]):
        med = {i: table[i][key][0] for i in iters_list}
        _, n_rot, nbytes = table[top][key]
        slope, intercept, resid = line_through([(1 / i, med[i]) for i in iters_list])
        summary["iters"]["|".join(key)] = {
            "bytes_160": nbytes, "n_rot": n_rot, "ns_per_launch": {str(i): med[i] for i in iters_list},
            "chain_cost_ns": slope, "chain_cost_from_1_and_max_ns": top * (med[1] - med[top]) / (top - 1),
            "asymptote_ns": intercept, "max_residual_ns": resid,
        }
        print(f"{key[0]:>11} {key[1]:>2} " + " ".join(f"{med[i] / 1e3:8.2f}" for i in iters_list)
              + f" {slope / 1e3:6.2f} {intercept / 1e3:8.2f} {resid:8.0f} {nbytes / med[top]:6.1f}"
              f" {nbytes / med[top] / args.peak_gbps * 100:6.1f}")

    l2 = {v: measure(base, ["--l2-mb", str(v)], args.runs) for v in l2_list}
    print("\n== --l2-mb sweep: us per launch / n_rot")
    print(f"{'shape':>11} {'v':>2} " + " ".join(f"{'L' + str(v):>9}" for v in l2_list))
    for key in by_size(l2[l2_list[-1]]):
        entry = summary["l2"]["|".join(key)] = {"bytes_160": l2[l2_list[-1]][key][2]}
        cells = []
        for v in l2_list:
            median, n_rot, _ = l2[v][key]
            entry[str(v)] = {"us": median / 1e3, "n_rot": n_rot}
            cells.append(f"{median / 1e3:5.2f}/{n_rot:<3d}")
        print(f"{key[0]:>11} {key[1]:>2} " + " ".join(f"{c:>9}" for c in cells))

    print(f"\n== tiny shapes: us per launch, iters 1 and {top}")
    print(f"{'shape':>11} {'v':>2} {'t1':>7} {'t' + str(top):>7} {'C us':>6}")
    for shape in tiny_list:
        name = f"{shape[0]}x{shape[1]}"
        cells = {i: measure(base, ["--shape", str(shape[0]), str(shape[1]), "--iters", str(i)], args.runs)
                 for i in (1, top)}
        for key in by_size(cells[top]):
            m1, mtop = cells[1][key][0], cells[top][key][0]
            chain_cost = top * (m1 - mtop) / (top - 1)
            summary["tiny"][f"{name}|{key[1]}"] = {"bytes_160": cells[top][key][2],
                                                   "ns_per_launch": {"1": m1, str(top): mtop},
                                                   "chain_cost_ns": chain_cost}
            print(f"{name:>11} {key[1]:>2} {m1 / 1e3:7.2f} {mtop / 1e3:7.2f} {chain_cost / 1e3:6.2f}")

    args.out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
