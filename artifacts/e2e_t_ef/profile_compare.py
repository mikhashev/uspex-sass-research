#!/usr/bin/env python3
"""Two arms of a decode profile side by side: where the time of a step differs, and whether the engines generated the same tokens.

Usage: profile_compare.py <folder of profile_decode.py> --a C --b F [--above 0.5]

Reads the summary of the folder (profile_decode.py) and prints, per model, for the two arms: the step; the stages and the
kernels whose time a step differs by more than --above microseconds (A, B, B - A); the decode time of the engine's own perf
block; and, from the `Gen token IDs` line of every call's stderr, whether the two engines generated the same tokens in a round
and, when not, from which token they differ. The arms are the same engine run two ways (`--engine-arg`) or two engines;
nothing is judged here beyond what is printed.

The times are of a profiled build: they say where the time goes and are not the speed of the engine.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

TOKENS = re.compile(r"^Gen token IDs:([ \d]*)$", re.MULTILINE)


def side_by_side(title: str, a: dict, b: dict, above: float) -> list[str]:
    """Lines of what differs: the entries of two dicts of microseconds a step whose difference is beyond `above`."""
    rows = sorted(((name, a.get(name, 0.0), b.get(name, 0.0)) for name in dict.fromkeys([*a, *b]) if abs(b.get(name, 0.0) - a.get(name, 0.0)) > above),
                  key=lambda row: -abs(row[2] - row[1]))
    out = [f"   {title}, us a step: {len(rows)} differ by more than {above:g} us" + ("." if not rows else ":")]
    out += [f"      {name[:48]:48s} {x:9.2f} {y:9.2f} {y - x:+9.2f}" for name, x, y in rows]
    return out


def tokens_of(folder: Path, stem: str) -> list[int] | None:
    """The tokens the engine generated in a call, from its stderr; None when the line is not there."""
    path = folder / f"{stem}.stderr.txt"
    found = TOKENS.search(path.read_text(encoding="utf-8", errors="replace")) if path.is_file() else None
    return [int(x) for x in found[1].split()] if found else None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder", type=Path)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--above", type=float, default=0.5, help="microseconds a step: what differs by less is not listed")
    args = p.parse_args(argv)
    summary = json.loads((args.folder / "summary.json").read_text(encoding="utf-8"))
    print(f"arms {args.a} and {args.b}; a step is from the embedding to the last kernel, of a profiled build; engine arguments: "
          f"{summary['setting'].get('engine_args', {})}")
    calls: dict[tuple[str, str, int], dict] = {}
    rows = args.folder / "calls.jsonl"
    if rows.is_file():
        for line in rows.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                calls[(row["model"], row["arm"], row["round"])] = row
    for model, found in summary["models"].items():
        engines = found["engines"]
        if args.a not in engines or args.b not in engines:
            continue
        a, b = engines[args.a], engines[args.b]
        print(f"\n== {model[:-5]}: the step {a['step_us']['mean']:.0f} us on {args.a}, {b['step_us']['mean']:.0f} us on {args.b}, "
              f"{b['step_us']['mean'] - a['step_us']['mean']:+.0f} us ({100 * (b['step_us']['mean'] / a['step_us']['mean'] - 1):+.1f} %); by call {a['step_us_by_call']} and {b['step_us_by_call']}")
        print("   the engine's own perf block, decode: "
              + "; ".join(f"{arm}: {statistics.mean(c['perf']['decode_ms'] for (m, x, _), c in calls.items() if m == model and x == arm):.2f} ms for "
                          f"{calls[(model, arm, 1)]['perf']['decode_tokens']} tokens" for arm in (args.a, args.b) if (model, arm, 1) in calls))
        print("\n".join(side_by_side("by stage", a["stage_us"], b["stage_us"], args.above)))
        print("\n".join(side_by_side("by kernel", a["kernel_us"], b["kernel_us"], args.above)))
        for round_no in sorted({r for (m, arm, r) in calls if m == model and arm == args.a} | {r for (m, arm, r) in calls if m == model and arm == args.b}):
            x, y = tokens_of(args.folder, f"{model[:-5]}.{args.a}{round_no}"), tokens_of(args.folder, f"{model[:-5]}.{args.b}{round_no}")
            if x is None or y is None:
                continue
            same = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            if same == len(x) == len(y):
                print(f"   round {round_no}: the two generated the same {len(x)} tokens")
            else:
                print(f"   round {round_no}: of {len(x)} and {len(y)} tokens, the two are the same up to token {same}: there {args.a} {x[same:same + 8]}, {args.b} {y[same:same + 8]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
