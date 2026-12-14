#!/usr/bin/env python3
"""The spread of one engine against itself, read from the records of `shakedown.py`.

Per model and setting: the median, the least and the greatest of decode and of prefill time,
the range in percent of the median, the difference between neighbouring runs in percent of the
pair's mean, and the runs that lie apart from the rest (further than `--apart-pct` from the
median). Then what the card read before and after the timed calls: temperature, clock, power,
and the throttle reasons seen. Nothing is dropped: a run apart is listed, and counted in every
figure.

Usage: shakedown_report.py --shakedown <dir> [--shakedown <dir> ...] [--apart-pct 1.0] [--out <file>]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def spread(values: list[float]) -> dict:
    """Median, least, greatest; range in percent of the median; and between neighbours the difference in percent of the pair's mean."""
    pairs = [abs(a - b) / ((a + b) / 2) * 100 for a, b in zip(values, values[1:])]
    median = statistics.median(values)
    return {"median": median, "min": min(values), "max": max(values), "range_pct": (max(values) - min(values)) / median * 100,
            "neighbours_pct": {"median": statistics.median(pairs) if pairs else 0.0, "max": max(pairs) if pairs else 0.0}}


def apart(values: list[float], limit: float) -> list[tuple[int, float]]:
    """The runs further than `limit` percent from the median, with their distance in percent of the median."""
    median = statistics.median(values)
    return [(i + 1, (v - median) / median * 100) for i, v in enumerate(values) if abs(v - median) / median * 100 > limit]


def figures(values: list[float], limit: float) -> str:
    d = spread(values)
    far = apart(values, limit)
    listed = "  ".join(f"{i} ({p:+.1f} %)" for i, p in far) or "-"
    return (f"{d['median']:9.2f} {d['min']:8.2f} {d['max']:8.2f} {d['range_pct']:6.2f} "
            f"{d['neighbours_pct']['median']:6.2f} {d['neighbours_pct']['max']:6.2f}  {listed}")


HEAD = (f"{'model':22} {'runs':>4} {'ok':>3} | {'decode ms':^52} | {'prefill ms':^52}\n"
        f"{'':22} {'':>4} {'':>3} | {'median':>9} {'min':>8} {'max':>8} {'range%':>6} {'nb% med':>8} {'nb% max':>8}  {'runs apart':<14} | "
        f"{'median':>9} {'min':>8} {'max':>8} {'range%':>6} {'nb% med':>8} {'nb% max':>8}  {'runs apart':<14}")


def reading(rows: list[dict], when: str, key: str) -> str:
    values = [r["telemetry"][when][key] for r in rows]
    return f"{min(values):g}..{max(values):g}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = []
    for folder in args.shakedown:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        setting = summary["setting"]
        engine = summary["engine"]
        out.append(f"== {folder.name}: bench-pp {setting['bench_pp']}, bench-tg {setting['bench_tg']}, {setting['runs']} runs per model; engine {engine['file']}, "
                   f"{engine['bytes']} bytes, sha256 {engine['sha256'][:16]}; checkout {summary['engine_checkout_head'][:7]}, "
                   f"{'clean' if summary['engine_checkout_clean'] else 'with changes'}; {summary['utc_start']} to {summary['utc_end']}")
        out.append("range%: the range in percent of the median. nb%: the difference between neighbouring runs in percent of the pair's mean. "
                   "runs apart: further than " + f"{args.apart_pct:g} % from the median (run, distance in percent of the median).")
        out.append(HEAD)
        for model, info in summary["models"].items():
            timed = [r for r in rows if r["model"] == model and r["kind"] == "timed"]
            ok = [r for r in timed if r["returncode"] == 0 and r["perf"]]
            decode, prefill = [r["perf"]["decode_ms"] for r in ok], [r["perf"]["prefill_ms"] for r in ok]
            out.append(f"{model:22} {len(timed):4} {len(ok):3} | {figures(decode, args.apart_pct)} | {figures(prefill, args.apart_pct)}")
            warm = next(r for r in rows if r["model"] == model and r["kind"] == "warmup")
            reasons = sorted({r["telemetry"][w]["throttle_reasons"] for r in timed for w in ("before", "after")})
            out.append(f"{'':22} warm-up call: prefill {warm['perf']['prefill_ms']:.2f} ms, decode {warm['perf']['decode_ms']:.2f} ms (in no figure). "
                       f"Tokens: prefill {info['prefill_tokens']}, decode {info['decode_tokens']}.")
            out.append(f"{'':22} card: temperature {reading(timed, 'after', 'temp_c')} C; SM clock {reading(timed, 'before', 'sm_clock_mhz')} MHz read before the calls, "
                       f"{reading(timed, 'after', 'sm_clock_mhz')} MHz after; power {reading(timed, 'before', 'power_w')} W before, {reading(timed, 'after', 'power_w')} W after; "
                       f"throttle reasons seen: {', '.join(reasons)}.")
        out.append("")
    text = "\n".join(out) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--shakedown", type=Path, action="append", required=True)
    p.add_argument("--apart-pct", type=float, default=1.0)
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
