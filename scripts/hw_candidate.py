#!/usr/bin/env python3
"""Emitted candidates on the GPU, end to end: parity at the target shape on
several seeds, the stress run, and the shape table next to the stock harness
timed in the same session. This is the check a winner of a search gets before
its number counts.

Usage: hw_candidate.py <candidate_kernels.asm> [...] [--seeds 1,101,202]
                       [--shape 5120 25600] [--runs 5] [--stress 5000]
                       [--regs 48] [--timeout 20] [--keep-bench-runs]
                       [--out artifacts/stage_b_candidates]

A candidate is the text search/emitter.py renders (`candidate_kernels.asm`).
Its parity lines are compared with the stock harness's, seed by seed: when they
are equal, `max_abs` and `rel_l2` included, the two kernels compute the same
bits. The runs carry the ten fixed cases and, through --shape, the shape that
was searched. Records go to <out>/<candidate file stem>/ and the stock run,
made once for all the candidates, to <out>/stock/. The candidates' table samples
stay only as medians in summary.json unless --keep-bench-runs is given; the
stock run keeps its samples. --regs is the count of registers per thread the
launch asks for, 48 as the engine does (scripts/hw_pipelines.py).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import gpu_telemetry  # noqa: E402
from hw_pipelines import BUILD_DIR, HARNESS_DIR, SUPPORT_OBJECTS, measure, run  # noqa: E402
from paths import DENSE_DIR, HTTP_SERVER_DIR, REPO_ROOT, SHARED_DIR  # noqa: E402

INCLUDES = ["-I", str(HARNESS_DIR) + "/", "-I", str(DENSE_DIR) + "/", "-I", str(HTTP_SERVER_DIR) + "/", "-I", str(SHARED_DIR) + "/"]


def build(source: Path, work: Path) -> Path:
    obj, exe = work / "candidate_kernels.o", work / "q81_bench_cand"
    res = subprocess.run(["nasm", "-Werror", "-f", "elf64", "-DSSE2=1", *INCLUDES, "-o", str(obj), str(source)],
                         capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise SystemExit(f"nasm {source}: {res.stderr}")
    subprocess.run(["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(exe), str(obj),
                    *map(str, SUPPORT_OBJECTS)], check=True)
    return exe


def parity_at_shape(exe: Path, out_dir: Path, shape: tuple[int, int], seeds: list[int], timeout: float,
                    harness_args: tuple[str, ...] = (), readings: list[dict] | None = None) -> dict:
    """--test-only --shape M K --seed S: the fixed cases and the shape's own, per seed. With
    `readings`, what the GPU was doing before and after each call is appended to it."""
    report: dict = {}
    for seed in seeds:
        before = gpu_telemetry.sample() if readings is not None else None
        status, rows = run(exe, ["--test-only", "--shape", *map(str, shape), "--seed", str(seed), *harness_args], timeout)
        path = out_dir / f"parity_shape_seed{seed}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        report[str(seed)] = {"status": status, "parity_lines": sum(r.get("kind") == "parity" for r in rows)}
        if readings is not None:
            readings.append({"seed": seed, "before": before, "after": gpu_telemetry.sample()})
    return report


def parity_lines(path: Path) -> list[str]:
    """Every line but init, which carries the size of the kernel image."""
    return [line for line in path.read_text(encoding="utf-8").splitlines() if json.loads(line).get("kind") != "init"]


def print_comparison(stock: dict, cand: dict) -> None:
    stock_us, cand_us = stock["bench_us"], cand["bench_us"]
    print(f"\n{'shape':>11} {'stock 1w/4w':>15} {'candidate 1w/4w':>16} {'1w %':>7} {'4w %':>7}  engine's kernel, %")
    for shape in dict.fromkeys(key.split("|")[0] for key in stock_us):
        engine = "4w" if int(shape.split("x")[0]) <= 5120 else "1w"
        change = {v: (cand_us[f"{shape}|{v}"] / stock_us[f"{shape}|{v}"] - 1) * 100 for v in ("1w", "4w")}
        print(f"{shape:>11} {stock_us[f'{shape}|1w']:7.2f}/{stock_us[f'{shape}|4w']:7.2f} "
              f"{cand_us[f'{shape}|1w']:8.2f}/{cand_us[f'{shape}|4w']:7.2f} {change['1w']:+7.1f} {change['4w']:+7.1f}  "
              f"{engine} {change[engine]:+.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("candidates", type=Path, nargs="+")
    ap.add_argument("--seeds", default="1,101,202")
    ap.add_argument("--shape", type=int, nargs=2, default=(5120, 25600), metavar=("M", "K"))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--stress", type=int, default=5000)
    ap.add_argument("--regs", type=int, default=48, help="registers per thread the launch asks for")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--keep-bench-runs", action="store_true", help="keep the candidates' per-run table samples")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "stage_b_candidates")
    args = ap.parse_args()
    seeds = [int(v) for v in args.seeds.split(",")]
    subprocess.run(["make", "-C", str(HARNESS_DIR), "SSE2=1", "all"], check=True, capture_output=True)
    harness_args = ("--regs", str(args.regs)) if args.regs != 48 else ()

    stock_dir = args.out / "stock"
    stock_dir.mkdir(parents=True, exist_ok=True)
    print(f"stock harness{'' if args.regs == 48 else f', {args.regs} registers per thread'}")
    stock = measure(BUILD_DIR / "q81_bench", stock_dir, seeds, args.runs, args.stress, args.timeout, harness_args)
    stock["parity_at_shape"] = parity_at_shape(BUILD_DIR / "q81_bench", stock_dir, args.shape, seeds, args.timeout, harness_args)
    print(f"stock: {stock['status']}")

    for source in args.candidates:
        name = source.stem
        cand_dir = args.out / name
        cand_dir.mkdir(parents=True, exist_ok=True)
        (cand_dir / "candidate_kernels.asm").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        exe = build(cand_dir / "candidate_kernels.asm", cand_dir)
        cand = measure(exe, cand_dir, seeds, args.runs, args.stress, args.timeout, harness_args)
        if not args.keep_bench_runs:
            for path in cand_dir.glob("bench_run*.jsonl"):
                path.unlink()
        cand["parity_at_shape"] = parity_at_shape(exe, cand_dir, tuple(args.shape), seeds, args.timeout, harness_args)
        same = all(parity_lines(cand_dir / f"parity_shape_seed{s}.jsonl") == parity_lines(stock_dir / f"parity_shape_seed{s}.jsonl")
                   for s in seeds)
        print(f"{name}: {cand['status']}; parity lines at {args.shape[0]}x{args.shape[1]} equal to the stock harness's on every seed: {same}")
        if cand["status"] != "ok" or not same:
            for s in seeds:
                for line in parity_lines(cand_dir / f"parity_shape_seed{s}.jsonl"):
                    if '"pass":false' in line or '"canary_ok":false' in line:
                        print(f"  seed {s}: {line}")
        (cand_dir / "summary.json").write_text(json.dumps({"name": name, "seeds": seeds, "shape": f"{args.shape[0]}x{args.shape[1]}",
                                                          "runs": args.runs, "stress": args.stress, "timeout_s": args.timeout, "regs": args.regs,
                                                          "parity_lines_equal_to_stock": same, "stock": stock, "candidate": cand},
                                                         indent=1) + "\n", encoding="utf-8")
        if cand.get("bench_us") and stock.get("bench_us"):
            print_comparison(stock, cand)


if __name__ == "__main__":
    main()
