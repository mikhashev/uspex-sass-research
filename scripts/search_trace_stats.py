#!/usr/bin/env python3
"""What became of the candidates of a search run written by search/run_search.py:
per run, the verdict of every evaluation, split by cause, next to the winner and
the runs summary.

Usage: search_trace_stats.py <out-dir> [--markdown]

The verdicts of a trace:
  ok                  timed; the parity cases passed
  rejected: registers the source touches R46 or R47; in the traces of the two
                      earlier pilots, written through a wrapper since removed,
                      also R26 or R27, which its two header loads needed
  rejected: pipeline filter another pipeline than --pipelines asked for (the
                      earlier pilots; the search now samples from them only)
  rejected: verifier  search/ refused to emit or assemble it
  rejected: parity    wrong on the GPU, in a case up to 5x1024, or only in one
                      at bench scale (128x12288, 5120x17408)
  rejected: no return the harness was killed; the stock harness passed after it
  rejected: other     anything else
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

CAUSES = ("ok", "rejected: registers", "rejected: pipeline filter", "rejected: verifier", "rejected: parity, small case",
          "rejected: parity, bench scale only", "rejected: no return", "rejected: other")


def cause(rec: dict) -> str:
    status, reason = rec.get("status", ""), rec.get("reason") or ""
    if status == "ok":
        return "ok"
    if status == "rejected_static":
        if "outside --pipelines" in reason:
            return "rejected: pipeline filter"
        return "rejected: registers" if re.search(r"\bR[24][67]\b", reason) else "rejected: verifier"
    if status == "rejected_parity":
        return "rejected: parity, bench scale only" if "_M" in reason else "rejected: parity, small case"
    if status == "rejected_timeout":
        return "rejected: no return"
    return "rejected: other"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    summary_path = args.out_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    runs = {(r["method"], r["seed"]): r for r in summary.get("runs", [])}
    header = ["method", "seed", "evaluations", *CAUSES[1:], "faster than baseline by 2 % or more", "best, %", "best pipeline"]
    rows = []
    for trace in sorted(args.out_dir.glob("*_seed*.jsonl")):
        method, seed = trace.stem.rsplit("_seed", 1)
        records = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.startswith("{")]
        fresh = [r for r in records if not r.get("cached")]
        counts = Counter(cause(r) for r in fresh)
        ok = [r for r in fresh if cause(r) == "ok"]
        faster = [r for r in ok if (r.get("speedup_pct") or 0) >= 2.0]
        best = max((r.get("speedup_pct") or 0) for r in ok) if ok else 0.0
        run = runs.get((method, int(seed)), {})
        rows.append([method, seed, len(fresh), *(counts.get(c, 0) for c in CAUSES[1:]), f"{len(faster)} of {len(ok)}",
                     f"{max(best, run.get('speedup_pct', 0)):.1f}", run.get("best_pipeline", "?")])
    if args.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for row in rows:
            print("| " + " | ".join(str(c) for c in row) + " |")
    else:
        widths = [max(len(str(c)) for c in col) for col in zip(header, *rows)] if rows else list(map(len, header))
        print(" ".join(f"{h:>{w}}" for h, w in zip(header, widths)))
        for row in rows:
            print(" ".join(f"{str(c):>{w}}" for c, w in zip(row, widths)))
    evaluations = sum(row[2] for row in rows)
    totals = Counter()
    for row in rows:
        for c, n in zip(CAUSES[1:], row[3:3 + len(CAUSES) - 1]):
            totals[c] += n
    if evaluations:
        print(f"\nall runs: {evaluations} evaluations, {evaluations - sum(totals.values())} timed; "
              + ", ".join(f"{c} {n}" for c, n in totals.items()))
    if summary.get("aggregates"):
        print("summary.json, median speedup per method: " + ", ".join(f"{m} {a['median_speedup_pct']:+.2f} %"
                                                                       for m, a in summary["aggregates"].items()))


if __name__ == "__main__":
    main()
