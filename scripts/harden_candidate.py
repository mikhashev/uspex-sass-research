#!/usr/bin/env python3
"""A candidate over many shapes and seeds next to the stock harness, and long
stress runs: the check a kernel gets before it is proposed for the engine.

Usage: harden_candidate.py <candidate_kernels.asm> [--shapes 4096x4096,... | engine]
                           [--seeds 1,2,3,4,5,6] [--stress 50000] [--stress-runs 3]
                           [--timeout 20] [--out <dir>]

With --shapes engine (the default) the shapes are the harness's table and those
of artifacts/stage_b_dispatch/engine_shapes.json. For every shape and seed both
harnesses run --test-only --shape M K --seed S: the ten fixed parity cases and
one per kernel at that shape. Every line of the candidate's output but init
must be equal to the stock's, so the two compute the same bits. Then the stress
runs: --stress N each, the tests, the table and N chained launches per kernel.

summary.json goes to --out (the candidate's directory under
artifacts/stage_b_candidates/ by default): the shapes, the seeds, the number of
runs and parity lines, whether all were equal to the stock's, and the stress
verdicts.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from hw_candidate import build  # noqa: E402
from hw_pipelines import BUILD_DIR, HARNESS_DIR, run, tests_failed  # noqa: E402
from paths import REPO_ROOT  # noqa: E402

DISPATCH_SHAPES = REPO_ROOT / "artifacts" / "stage_b_dispatch" / "engine_shapes.json"


def table_shapes() -> list[tuple[int, int]]:
    source = (HARNESS_DIR / "q81_bench.asm").read_text(encoding="utf-8")
    body = source.split("\nbench_shapes:", 1)[1].split("%define NUM_BENCH_SHAPES", 1)[0]
    shapes = [(int(m), int(k)) for m, k in re.findall(r"^\s*dq\s+(\d+),\s*(\d+)\s*$", body, re.M)]
    if len(shapes) != int(re.search(r"%define NUM_BENCH_SHAPES (\d+)", source).group(1)):
        raise SystemExit("the shape table of harness/q81_bench.asm is not what this script reads")
    return shapes


def engine_shapes() -> list[tuple[int, int]]:
    shapes = table_shapes()
    shapes += [tuple(map(int, name.split("x"))) for name in json.loads(DISPATCH_SHAPES.read_text(encoding="utf-8"))["shapes"]]
    return list(dict.fromkeys(shapes))


def but_init(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row.get("kind") != "init"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--shapes", default="engine", help="engine, or comma-separated MxK pairs")
    ap.add_argument("--seeds", default="1,2,3,4,5,6")
    ap.add_argument("--stress", type=int, default=50000)
    ap.add_argument("--stress-runs", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    shapes = engine_shapes() if args.shapes == "engine" else [tuple(map(int, s.split("x"))) for s in args.shapes.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    subprocess.run(["make", "-C", str(HARNESS_DIR), "SSE2=1", "all"], check=True, capture_output=True)
    out = args.out or REPO_ROOT / "artifacts" / "stage_b_candidates" / args.candidate.stem
    out.mkdir(parents=True, exist_ok=True)
    if args.candidate.resolve() != (out / "candidate_kernels.asm").resolve():
        shutil.copy(args.candidate, out / "candidate_kernels.asm")
    cand = build(out / "candidate_kernels.asm", out)
    stock = BUILD_DIR / "q81_bench"

    runs = parity_lines = 0
    failed: list[str] = []
    unequal: list[str] = []
    for m, k in shapes:
        for seed in seeds:
            argv = ["--test-only", "--shape", str(m), str(k), "--seed", str(seed)]
            stock_status, stock_rows = run(stock, argv, args.timeout)
            cand_status, cand_rows = run(cand, argv, args.timeout)
            runs += 1
            parity_lines += sum(row.get("kind") == "parity" for row in cand_rows)
            name = f"{m}x{k} seed {seed}"
            if cand_status != "ok" or stock_status != "ok" or tests_failed(cand_rows):
                failed.append(f"{name}: candidate {cand_status}, stock {stock_status}, {tests_failed(cand_rows)[:2]}")
            elif but_init(cand_rows) != but_init(stock_rows):
                unequal.append(name)
        print(f"{m}x{k}: {len(seeds)} seeds, {len(failed)} failed and {len(unequal)} unequal so far", flush=True)

    stress = []
    for i in range(args.stress_runs):
        status, rows = run(cand, ["--stress", str(args.stress)], args.timeout * 20)
        verdicts = [{"variant": row.get("variant"), "launches": row.get("launches"), "pass": row.get("pass")}
                    for row in rows if row.get("kind") == "stress"]
        stress.append({"status": status, "failed": tests_failed(rows), "runs": verdicts})
        print(f"stress run {i + 1}: {status}, {verdicts}", flush=True)

    for path in (cand, out / "candidate_kernels.o"):
        path.unlink(missing_ok=True)
    summary = {"candidate": args.candidate.name, "shapes": [f"{m}x{k}" for m, k in shapes], "seeds": seeds,
               "runs": runs, "parity_lines": parity_lines, "failed": failed, "unequal_to_stock": unequal,
               "all_equal_to_stock": not failed and not unequal,
               "stress": {"launches": args.stress, "runs": stress,
                          "pass": all(s["status"] == "ok" and not s["failed"] for s in stress)}}
    (out / "hardening.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"{len(shapes)} shapes x {len(seeds)} seeds: {runs} runs, {parity_lines} parity lines; "
          f"{'all equal to the stock harness' if summary['all_equal_to_stock'] else 'NOT all equal to the stock harness'}; "
          f"stress {'passes' if summary['stress']['pass'] else 'FAILS'}")
    for line in (failed + [f"unequal: {u}" for u in unequal])[:20]:
        print(f"  {line}")
    print(f"wrote {out / 'hardening.json'}")


if __name__ == "__main__":
    main()
