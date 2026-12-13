#!/usr/bin/env python3
"""Times both matvec kernels of harness/q81_bench on a list of shapes and shows
what the engine's choice between them costs. The engine runs the 4-warp kernel
while M is at most a threshold and the 1-warp kernel above it
(gpu_model.asm, bake_decode_matvec), so for each shape this prints the time of
both, the faster one, and how much the engine's pick is behind it.

Usage: shape_sweep.py <q81_bench> --shapes 4096x4096,6144x4096 [--runs 5] [--rounds 6]
                      [--iters 32] [--seed 1] [--threshold 5120] [--peak-gbps 360]
                      [--out result.json] [--markdown]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_sweeps import by_size, measure  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bench", type=Path)
    ap.add_argument("--shapes", required=True, help="comma-separated MxK pairs")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threshold", type=int, default=5120, help="largest M the engine gives to the 4-warp kernel")
    ap.add_argument("--peak-gbps", type=float, default=360.0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    shapes = [tuple(int(n) for n in s.split("x")) for s in args.shapes.split(",")]
    base = [str(args.bench), "--bench-only", "--rounds", str(args.rounds), "--iters", str(args.iters), "--seed", str(args.seed)]

    result = {"bench": args.bench.name, "runs": args.runs, "rounds": args.rounds, "iters": args.iters, "seed": args.seed,
              "threshold": args.threshold, "peak_gbps": args.peak_gbps, "shapes": {}}
    header = (["shape", "B160 MB", "engine", "`1w` us", "`4w` us", "`4w`/`1w`", "faster", "engine behind", "best GB/s", "% peak"]
              if args.markdown else
              ["shape", "B160MB", "engine", "1w us", "4w us", "4w/1w", "faster", "behind %", "GB/s", "%peak"])
    widths = [11, 7, 6, 8, 8, 7, 7, 9, 7, 6]
    if args.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
    else:
        print(" ".join(f"{h:>{w}}" for h, w in zip(header, widths)))

    rows, behinds = [], []
    for m, k in shapes:
        name = f"{m}x{k}"
        try:
            cells = measure(base, ["--shape", str(m), str(k)], args.runs)
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 2:
                raise
            result["shapes"][name] = {"M": m, "K": k, "rejected": exc.stdout.strip()}
            print(f"{name}: rejected by the harness ({exc.stdout.strip()})")
            continue
        t1, t4 = cells[(name, "1w")][0], cells[(name, "4w")][0]
        nbytes = cells[(name, "1w")][2]
        engine = "4w" if m <= args.threshold else "1w"
        best = "1w" if t1 < t4 else "4w"
        t_best = min(t1, t4)
        behind = (t1 if engine == "1w" else t4) / t_best * 100 - 100
        result["shapes"][name] = {"M": m, "K": k, "bytes_160": nbytes, "engine": engine, "faster": best,
                                  "ns_per_launch": {"1w": t1, "4w": t4}, "engine_behind_pct": behind}
        row = [name, f"{nbytes / 1e6:.2f}", engine, f"{t1 / 1e3:.2f}", f"{t4 / 1e3:.2f}", f"{t4 / t1:.3f}", best,
               f"{behind:.1f}", f"{nbytes / t_best:.1f}", f"{nbytes / t_best / args.peak_gbps * 100:.1f}"]
        rows.append(row)
        behinds.append(behind)
        if args.markdown:
            print("| `" + " | ".join(f"`{c}`" if i in (3, 4) else str(c) for i, c in enumerate(row)) + " |")
        else:
            print(" ".join(f"{c:>{w}}" for c, w in zip(row, widths)), flush=True)
        if args.out:
            args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    if not rows:
        sys.exit("every shape was rejected")
    print(f"\nthe engine's pick is behind the faster kernel on {sum(b >= 0.5 for b in behinds)} of {len(behinds)} shapes, "
          f"by up to {max(behinds):.1f} % (runs {args.runs}, rounds {args.rounds}, iters {args.iters}, seed {args.seed})")
    if args.out:
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
