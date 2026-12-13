#!/usr/bin/env python3
"""Summarise q81_bench bench records: per shape and variant the median time per
launch and the bandwidth over every (round, slot) sample of all the runs given,
then the noise around those medians: A/A (a variant timed twice within a round),
samples far above their cell, and run-to-run drift.

Usage: bench_stats.py run1.jsonl [run2.jsonl ...] [--peak-gbps 360] [--markdown]
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

Key = tuple[str, str]  # (shape, variant)


def load(paths: list[Path]) -> tuple[dict[str, int], list[dict[tuple[Key, int, str], float]]]:
    """Return {shape: bytes_160} and, per run, {(shape, variant, round, slot): ns per launch}."""
    sizes: dict[str, int] = {}
    runs = []
    for path in paths:
        one = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("kind") != "bench":
                continue
            sizes[row["shape"]] = row["bytes_160"]
            one[(row["shape"], row["variant"], row["round"], row["slot"])] = row["elapsed_ns"] / row["iters"]
        if not one:
            raise SystemExit(f"{path}: no bench lines")
        runs.append(one)
    return sizes, runs


def samples(runs: list[dict], shape: str, variant: str) -> list[float]:
    return [t for one in runs for (s, v, _, _), t in one.items() if s == shape and v == variant]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--peak-gbps", type=float, default=360.0)
    ap.add_argument("--turnaround-us", help="ns per launch the dependent chain spends around the kernel, "
                                             "for 1w and for 4w (us, comma-separated): adds the kernel's own bandwidth")
    ap.add_argument("--markdown", action="store_true", help="print the table as GitHub markdown")
    args = ap.parse_args()
    turnaround = [float(v) * 1e3 for v in args.turnaround_us.split(",")] if args.turnaround_us else None
    if turnaround is not None and len(turnaround) != 2:
        raise SystemExit("--turnaround-us takes two values: 1w,4w")
    sizes, runs = load(args.runs)
    shapes = sorted(sizes, key=lambda s: sizes[s])
    med = {(s, v): st.median(samples(runs, s, v)) for s in shapes for v in ("1w", "4w")}
    per_run = {(s, v): [st.median(t for (s2, v2, _, _), t in one.items() if s2 == s and v2 == v) for one in runs]
               for s in shapes for v in ("1w", "4w")}
    n = len(samples(runs, shapes[0], "1w"))

    header = ["shape", "B160, MB", "`1w`, us", "`4w`, us", "`4w`/`1w`", "`1w`, GB/s", "`4w`, GB/s", "`4w`, % of peak"]
    if turnaround:
        header += ["`1w` kernel, % of peak", "`4w` kernel, % of peak"]
    if args.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
    for s in shapes:
        b = sizes[s]
        t1, t4 = med[(s, "1w")], med[(s, "4w")]
        row = [f"{b / 1e6:.2f}", f"{t1 / 1e3:.2f}", f"{t4 / 1e3:.2f}", f"{t4 / t1:.3f}",
               f"{b / t1:.1f}", f"{b / t4:.1f}", f"{b / t4 / args.peak_gbps * 100:.1f}"]
        if turnaround:
            row += [f"{b / (t1 - turnaround[0]) / args.peak_gbps * 100:.1f}",
                    f"{b / (t4 - turnaround[1]) / args.peak_gbps * 100:.1f}"]
        print(f"| `{s}` | " + " | ".join(row) + " |" if args.markdown else
              f"{s:>12} " + " ".join(f"{c:>8}" for c in row))

    print(f"\nmedians over {n} samples per cell ({len(runs)} run(s) x {n // len(runs) // 2} rounds x 2 slots)")
    print(f"{'shape':>12}   {'1w: A/A med %':>13} {'>5% above':>9} {'run drift %':>11}   "
          f"{'4w: A/A med %':>13} {'>5% above':>9} {'run drift %':>11}")
    aa_med: list[float] = []
    far_total, largest = 0, 1.0
    for s in shapes:
        cells = []
        for v, first, second in (("1w", "A1", "A2"), ("4w", "B1", "B2")):
            rel = []
            for one in runs:
                for (s2, v2, rnd, slot), t in one.items():
                    if (s2, v2, slot) == (s, v, first):
                        t2 = one[(s, v, rnd, second)]
                        rel.append(100 * abs(t - t2) / ((t + t2) / 2))
            all_samples = samples(runs, s, v)
            m = med[(s, v)]
            far = [t for t in all_samples if t > 1.05 * m]
            aa_med.append(st.median(rel))
            far_total += len(far)
            largest = max(largest, max(all_samples) / m)
            drift = max(abs(r - m) / m for r in per_run[(s, v)]) * 100
            cells.append(f"{st.median(rel):13.2f} {len(far):9d} {drift:11.2f}")
        print(f"{s:>12}   {cells[0]}   {cells[1]}")
    total = 2 * len(shapes) * n
    print(f"\nA/A: per-cell medians {min(aa_med):.2f}-{max(aa_med):.2f} %; "
          f"{far_total} of {total} samples ({far_total / total * 100:.1f} %) lie more than 5 % above the median of "
          f"their cell, the largest at {largest:.2f}x.")


if __name__ == "__main__":
    main()
