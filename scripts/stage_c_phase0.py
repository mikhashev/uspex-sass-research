#!/usr/bin/env python3
"""Stage C, Phase 0: the instrument checks and the informativeness gate
(PREREG_STAGE_C.md, section 4).

Usage: stage_c_phase0.py --out-dir <dir> [--shape 5120 25600] [--variant 4w]
                         [--l2-mb 3 --iters 32 --rounds 4] [--aa-pairs 5 --aa-rounds 4]
                         [--stock-every 24 --retimed 10 --passes 5] [--shuffle-seed 20261214]
                         [--floor 1.0 --budget 300] [--require-clean] [--mode gpu|mock]
                         [--limit N] [--shakedown]

1. --test-only passes, and stock is the upstream kernel: the baseline genome's
   kernel images are the bytes of the upstream set, as the harness builds it
   and as they are tracked. The A/A floor: stock against stock, interleaved, 5
   pairs of runs of 4 rounds; noise is the median absolute paired difference,
   in percent.

Every block of timings, the A/A floor, the scan and every re-timing pass,
begins with one call of stock. The first call after the GPU has idled is
slower than the rest; that one is this call, which is recorded and enters no
median.
2. Exhaustive macro scan: all 864 macro combinations, micro genes at baseline,
   each timed once, in an order shuffled with the seed; stock is timed after
   every 24 candidates.
3. The 10 fastest of the scan, the default combination (T_ref) and stock are
   re-timed in 5 passes, each pass in an order shuffled anew.
4. E = max(3 x noise, floor). Gate A (signal): G = (T_ref - T*) / T_ref, where
   T* is the fastest re-timed median and T_ref the default combination's. Gate B
   (power): q, the fraction of the scanned combinations whose scan time is at
   most T* x (1 + E), and P = 1 - (1 - q)^budget.

Stock is the search's baseline genome through the search's evaluator, the object
Phase 1 calls its baseline; a timing of any genome is one evaluation through that
evaluator, as Phase 1 bills it. Around every call of the harness the state of
the GPU is read, before and after, outside the harness (gpu_telemetry.py), and
written with the timing; it decides nothing. The output folder gets run.log,
aa_floor.jsonl, scan.jsonl, retiming.jsonl and summary.json, which states
which gate decided.

On the GPU the script takes the registered settings only. A registered run also
needs PREREG_STAGE_C.md to be FROZEN at the recorded commit and a clean tree.
--mode mock runs the whole script on the analytical backend of search/,
--shakedown on the GPU with the default combination and stock only; neither is
a registered result.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from stage_c_common import open_run_log, registration_for, stage_provenance, _utc_now

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gpu_telemetry  # noqa: E402
from hw_pipelines import BUILD_DIR, HARNESS_DIR, run, tests_failed  # noqa: E402
from paths import DENSE_DIR  # noqa: E402
from search.algorithms import default_start_genome  # noqa: E402
from search.emitter import assemble_candidate  # noqa: E402
from search.evaluator import GpuHarnessBackend, MockBackend  # noqa: E402
from search.genome import (  # noqa: E402
    LOAD_PLACEMENTS, UNROLL_PTR_STRIDES, W_CACHE_POLICIES, X_CACHE_POLICIES, Genome,
)
from stage_c_common import kernel_images  # noqa: E402

KERNELS = ("k_matvec_q4_k_q8_1", "k_matvec_q4_k_q8_1_4w")

STAGE_C_PIPELINES = ("wx_xds_pp", "wx_xds_pp_split")
REGISTERED = {
    "shape": (5120, 25600), "variant": "4w", "l2_mb": 3, "iters": 32, "rounds": 4,
    "aa_pairs": 5, "aa_rounds": 4, "stock_every": 24, "retimed": 10, "passes": 5,
    "shuffle_seed": 20261214, "floor_pct": 1.0, "budget": 300,
}


def macro_combinations() -> list[Genome]:
    """The macro part of the Stage C space: both pipelines and every value of the four macro
    axes, the micro genes at their baseline values."""
    base = Genome.baseline()
    out = []
    for pipeline in STAGE_C_PIPELINES:
        for w in W_CACHE_POLICIES:
            for x in X_CACHE_POLICIES:
                for unroll in UNROLL_PTR_STRIDES:
                    for placement in LOAD_PLACEMENTS:
                        out.append(replace(base, pipeline_mode=pipeline, w_cache_policy=w, x_cache_policy=x,
                                           unroll_ptr_stride=unroll, load_placement=placement))
    return out


def scan_order(genomes: list[Genome], seed: int) -> list[Genome]:
    order = list(genomes)
    random.Random(seed).shuffle(order)
    return order


def pass_seeds(seed: int, passes: int) -> list[int]:
    """One seed per re-timing pass, drawn once from the shuffle seed: each pass is
    shuffled anew, and the shuffles are on record."""
    rng = random.Random(seed)
    return [rng.randrange(2 ** 32) for _ in range(passes)]


def prebuilt_of(genome: Genome, work: Path) -> dict:
    """The genome's object, for the evaluator to take as built. A timing with telemetry
    assembles first, so that the reading before the call is taken before the call and not
    before the assembly. What does not assemble is left to the evaluator to reject."""
    t0 = time.perf_counter()
    ok, obj, _, sha, _ = assemble_candidate(genome, work, sm120=False)
    if not ok or obj is None:
        return {}
    return {"prebuilt_obj": obj, "prebuilt_sha": sha, "compile_ms_override": (time.perf_counter() - t0) * 1000.0}


def timed(backend, genome: Genome, telemetry: bool = False) -> dict:
    """One timing as the search bills it, or the rejection. With telemetry, the state of the
    GPU before and after the call, read outside the harness."""
    work = tempfile.mkdtemp(prefix="stage_c_obj_") if telemetry else None
    try:
        prebuilt = prebuilt_of(genome, Path(work)) if telemetry else {}
        before = gpu_telemetry.sample() if telemetry else None
        res = backend.evaluate(genome, **prebuilt)
        row = {
            "genome_key": genome.key(),
            "status": res.status,
            "reason": res.reason,
            "elapsed_us": round(res.elapsed_us, 4) if res.elapsed_us is not None else None,
            "binary_sha256": res.binary_sha256,
            "eval_ms": round(res.eval_ms, 1),
        }
        if telemetry:
            row["telemetry"] = {"before": before, "after": gpu_telemetry.sample()}
        return row
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)


def telemetry_of(row: dict) -> dict:
    """The readings around a timing, where there are any."""
    return {"telemetry": row["telemetry"]} if "telemetry" in row else {}


def warm_up(backend, block: str, telemetry: bool, number: int | None = None, rounds: int | None = None) -> dict:
    """One call of stock before a block of timings: the first call after the GPU has idled
    is slower, and this one is that call. Recorded, and in no median. The row says which
    block it opens, the pass where the block is one, and the rounds where they are not the
    run's."""
    timed_row = timed(backend, Genome.baseline(), telemetry)
    if timed_row["status"] != "ok":
        raise RuntimeError(f"the stock did not time in the warm-up call before {block}: {timed_row['reason']}")
    print(f"warm-up call before {block}{f' {number}' if number is not None else ''}: stock {timed_row['elapsed_us']:.2f} us, "
          "enters nothing", flush=True)
    row = {"kind": "warmup", "block": block, "genome_key": timed_row["genome_key"], "elapsed_us": timed_row["elapsed_us"],
           **telemetry_of(timed_row)}
    if number is not None:
        row["pass"] = number
    if rounds is not None:
        row["rounds"] = rounds
    return row


def telemetry_summary(groups: dict[str, list[dict]], start: dict | None = None) -> dict:
    """The readings of a run by stage, and all together: described, never a verdict's input."""
    out = {"source": gpu_telemetry.source(), "start": start, "fields": list(gpu_telemetry.FIELDS)}
    everything: list[dict] = []
    for name, rows in groups.items():
        readings = gpu_telemetry.all_readings(rows)
        everything += readings
        out[name] = gpu_telemetry.summarize(readings)
    out["all"] = gpu_telemetry.summarize(everything)
    return out


def paired_noise(pairs: list[tuple[float, float]]) -> float:
    """The median absolute paired difference, in percent of the pair's mean."""
    return statistics.median(abs(a - b) / ((a + b) / 2) * 100 for a, b in pairs)


def effect_threshold(noise_pct: float, floor_pct: float = 1.0) -> float:
    return max(3 * noise_pct, floor_pct)


def gate_a(t_ref: float, t_star: float, e_pct: float) -> dict:
    """Signal: how much the fastest combination takes off the default one."""
    g_pct = (t_ref - t_star) / t_ref * 100
    return {"G_pct": g_pct, "E_pct": e_pct, "pass": g_pct >= e_pct}


def gate_b(scan_times: list[float], scanned: int, t_star: float, e_pct: float, budget: int) -> dict:
    """Power: the share of the scan at most T* x (1 + E), and the probability that a
    uniform random pick misses that region `budget` times in a row."""
    limit = t_star * (1 + e_pct / 100)
    within = sum(1 for t in scan_times if t <= limit)
    q = within / scanned
    return {"limit_us": limit, "within": within, "scanned": scanned, "q": q,
            "P": 1 - (1 - q) ** budget, "budget": budget, "pass": 1 - (1 - q) ** budget < 0.95}


def verdict(a: dict, b: dict) -> dict:
    """What Phase 0 decides, and which gate decided it."""
    if a["pass"] and b["pass"]:
        return {"verdict": "PROCEED", "decided_by": None}
    decided_by = " and ".join(name for name, g in (("gate A", a), ("gate B", b)) if not g["pass"])
    return {"verdict": "UNINFORMATIVE", "decided_by": decided_by}


def retimed_items(scan_rows: list[dict], t_ref: Genome, count: int) -> list[dict]:
    """Stock, the fastest `count` timed candidates of the scan, and the default
    combination if it is not among them."""
    timed_rows = [r for r in scan_rows if r["kind"] == "candidate" and r["status"] == "ok"]
    fastest = sorted(timed_rows, key=lambda r: (r["elapsed_us"], r["scan_index"]))[:count]
    items = [{"item": r["genome_key"], "genome": r["genome"]} for r in fastest]
    if all(it["item"] != t_ref.key() for it in items):
        items.append({"item": t_ref.key(), "genome": t_ref.to_dict()})
    return [{"item": "stock", "genome": None}] + items


def pass_times(retiming_rows: list[dict], item: str) -> list[float]:
    return [r["elapsed_us"] for r in retiming_rows if r["item"] == item]


def upstream_images(work: Path) -> dict[str, bytes]:
    """The kernel images of the upstream set, assembled from the sibling checkout as the
    harness assembles it."""
    from check_harness_sse2 import assemble_obj  # noqa: E402  (needs nasm)

    obj = work / "kernels_sm86.o"
    assemble_obj(DENSE_DIR / "kernels_sm86.asm", obj, False)
    return kernel_images(obj)


def stock_check(work: Path) -> dict:
    """Stock is the upstream kernel, not a word: the baseline genome's two kernel images are
    the bytes of the upstream set, and the tracked ones."""
    ok, obj, _, _, reason = assemble_candidate(Genome.baseline(), work, sm120=False)
    if not ok or obj is None:
        raise RuntimeError(f"the baseline genome does not assemble: {reason}")
    built, upstream = kernel_images(obj), upstream_images(work)
    kernels = {}
    for name in KERNELS:
        tracked = (REPO_ROOT / "artifacts" / f"{name}_sm86.bin").read_bytes()
        digests = {label: hashlib.sha256(image).hexdigest() for label, image in (("baseline", built[name]), ("upstream", upstream[name]), ("tracked", tracked))}
        kernels[name] = {"bytes": len(tracked), "sha256": digests, "equal": len(set(digests.values())) == 1}
    return {"ok": all(k["equal"] for k in kernels.values()), "kernels": kernels}


def instrument_check(timeout: float = 120.0, telemetry: bool = False) -> dict:
    """The upstream-built harness passes --test-only: the fixed cases and one per table shape."""
    subprocess.run(["make", "-C", str(HARNESS_DIR), "SSE2=1", "all"], check=True, capture_output=True)
    before = gpu_telemetry.sample() if telemetry else None
    status, rows = run(BUILD_DIR / "q81_bench", ["--test-only"], timeout)
    if telemetry:
        around = {"before": before, "after": gpu_telemetry.sample()}
    failed = tests_failed(rows)
    if status != "ok" or failed:
        raise RuntimeError(f"--test-only failed: {status} {failed[:3]}")
    return {"status": status, "parity_rows": sum(r.get("kind") == "parity" for r in rows), "failed": failed,
            **({"telemetry": around} if telemetry else {})}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--shape", nargs=2, type=int, default=list(REGISTERED["shape"]), metavar=("M", "K"))
    p.add_argument("--variant", choices=("1w", "4w"), default=REGISTERED["variant"])
    p.add_argument("--l2-mb", type=int, default=REGISTERED["l2_mb"])
    p.add_argument("--iters", type=int, default=REGISTERED["iters"])
    p.add_argument("--rounds", type=int, default=REGISTERED["rounds"])
    p.add_argument("--aa-pairs", type=int, default=REGISTERED["aa_pairs"])
    p.add_argument("--aa-rounds", type=int, default=REGISTERED["aa_rounds"])
    p.add_argument("--stock-every", type=int, default=REGISTERED["stock_every"])
    p.add_argument("--retimed", type=int, default=REGISTERED["retimed"])
    p.add_argument("--passes", type=int, default=REGISTERED["passes"])
    p.add_argument("--shuffle-seed", type=int, default=REGISTERED["shuffle_seed"])
    p.add_argument("--floor", type=float, default=REGISTERED["floor_pct"], help="the floor of E, percent")
    p.add_argument("--budget", type=int, default=REGISTERED["budget"])
    p.add_argument("--mode", choices=("gpu", "mock"), default="gpu")
    p.add_argument("--shakedown", action="store_true", help="time the default combination and stock only")
    p.add_argument("--limit", type=int, default=0, help="mock only: scan the first N of the order")
    p.add_argument("--require-clean", action="store_true")
    return p.parse_args(argv)


def settings_of(args: argparse.Namespace) -> dict:
    return {
        "shape": [args.shape[0], args.shape[1]], "variant": args.variant, "l2_mb": args.l2_mb,
        "iters": args.iters, "rounds": args.rounds, "aa_pairs": args.aa_pairs, "aa_rounds": args.aa_rounds,
        "stock_every": args.stock_every, "retimed": args.retimed, "passes": args.passes,
        "shuffle_seed": args.shuffle_seed, "floor_pct": args.floor, "budget": args.budget,
        "pipelines": list(STAGE_C_PIPELINES),
    }


def check_settings(args: argparse.Namespace) -> None:
    """A run on the GPU takes the registered settings, whatever its purpose; --limit
    narrows a mock run only."""
    settings = settings_of(args)
    if args.mode == "gpu":
        for key, value in REGISTERED.items():
            if settings[key] != (list(value) if isinstance(value, tuple) else value):
                raise ValueError(f"{key} {settings[key]}: a run on the GPU takes the registered {value}")
    for key in ("aa_pairs", "aa_rounds", "stock_every", "passes", "retimed", "budget"):
        if getattr(args, key) <= 0:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    if args.floor <= 0 or args.limit < 0:
        raise ValueError("--floor and --limit must not be negative")
    if args.limit and args.mode != "mock":
        raise ValueError("--limit is for --mode mock")
    if args.shape[0] <= 0 or args.shape[1] <= 0 or args.shape[1] % 256 != 0:
        raise ValueError(f"Invalid --shape {args.shape[0]}x{args.shape[1]}: expected M > 0 and K > 0 divisible by 256")


def make_backend(args: argparse.Namespace, rounds: int):
    if args.mode == "mock":
        return MockBackend(M=args.shape[0], K=args.shape[1], variant=args.variant)
    return GpuHarnessBackend(M=args.shape[0], K=args.shape[1], variant=args.variant, l2_mb=args.l2_mb,
                             iters=args.iters, rounds=rounds)


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = _utc_now()

    # 1. Refusals first: nothing is created for a run that does not start.
    check_settings(args)
    if args.out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.out_dir}")
    gpu = gpu_telemetry.require() if args.mode == "gpu" else None
    provenance = stage_provenance()
    registration = registration_for(args.mode, args.shakedown, provenance, args.require_clean)

    # 2. The folder and the run log.
    args.out_dir.mkdir(parents=True)
    with open_run_log(args.out_dir, raw_argv, utc_start, provenance):
        print(json.dumps({"registration": registration, "settings": settings_of(args), "gpu": gpu}, indent=1))
        summary = run_phase0(args, registration, provenance, utc_start, instrument=args.mode == "gpu", gpu=gpu)
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print_report(summary)
    return 0


def run_phase0(args: argparse.Namespace, registration: dict, provenance: dict, utc_start: str, *, instrument: bool = True,
               gpu: dict | None = None) -> dict:
    backend = make_backend(args, args.rounds)
    stock = Genome.baseline()
    t_ref = default_start_genome(STAGE_C_PIPELINES)
    if t_ref.pipeline_mode not in STAGE_C_PIPELINES:
        raise RuntimeError("the default combination is not on a Stage C pipeline")

    # 1. The instrument and the A/A floor.
    telemetry = args.mode == "gpu"
    checks = instrument_check(telemetry=telemetry) if instrument else {"status": "skipped", "reason": "no GPU in this mode"}
    print(f"--test-only: {checks}", flush=True)
    with tempfile.TemporaryDirectory(prefix="stage_c_stock_") as tmp:
        is_stock = stock_check(Path(tmp))
    print(f"stock is the upstream kernel: {is_stock['ok']}", flush=True)
    if not is_stock["ok"]:
        raise RuntimeError(f"the baseline genome is not the upstream kernel: {json.dumps(is_stock['kernels'], indent=1)}")
    aa_backend = make_backend(args, args.aa_rounds)
    warm_aa = warm_up(aa_backend, "aa_floor", telemetry, rounds=args.aa_rounds)
    append_jsonl(args.out_dir / "aa_floor.jsonl", [warm_aa])
    aa_rows, pairs = [], []
    for i in range(args.aa_pairs):
        sides = {}
        for side in ("A", "B"):
            row = timed(aa_backend, stock, telemetry)
            if row["status"] != "ok":
                raise RuntimeError(f"the stock did not time in the A/A floor: {row['reason']}")
            sides[side] = row["elapsed_us"]
            aa_rows.append({"kind": "aa", "pair": i + 1, "side": side, "rounds": args.aa_rounds, "elapsed_us": row["elapsed_us"],
                            **telemetry_of(row)})
        pairs.append((sides["A"], sides["B"]))
        print(f"A/A pair {i + 1}: A {sides['A']:.2f} us, B {sides['B']:.2f} us", flush=True)
    append_jsonl(args.out_dir / "aa_floor.jsonl", aa_rows)
    noise = paired_noise(pairs)

    # 2. The scan.
    order = scan_order(macro_combinations(), args.shuffle_seed)
    if args.shakedown:
        order = [t_ref]
    elif args.limit:
        order = order[: args.limit]
    scanned = len(order)
    print(f"scan: {scanned} combinations, stock every {args.stock_every}", flush=True)
    warm_scan = warm_up(backend, "scan", telemetry)
    append_jsonl(args.out_dir / "scan.jsonl", [warm_scan])
    scan_rows: list[dict] = []
    stock_rows: list[dict] = []
    stock_us: list[float] = []
    for i, genome in enumerate(order, 1):
        record = {"kind": "candidate", "scan_index": i, "genome": genome.to_dict(), **timed(backend, genome, telemetry)}
        scan_rows.append(record)
        append_jsonl(args.out_dir / "scan.jsonl", [record])
        if i % args.stock_every == 0 or i == scanned:
            s = timed(backend, stock, telemetry)
            if s["status"] != "ok":
                raise RuntimeError(f"the stock did not time in the scan: {s['reason']}")
            stock_us.append(s["elapsed_us"])
            stock_rows.append({"kind": "stock", "after": i, "elapsed_us": s["elapsed_us"], **telemetry_of(s)})
            append_jsonl(args.out_dir / "scan.jsonl", stock_rows[-1:])
            timed_so_far = [r["elapsed_us"] for r in scan_rows if r["status"] == "ok"]
            print(f"  {i}/{scanned}: stock {s['elapsed_us']:.2f} us, fastest so far "
                  f"{min(timed_so_far) if timed_so_far else float('nan'):.2f} us, {len(timed_so_far)} timed", flush=True)
    scan_times = [r["elapsed_us"] for r in scan_rows if r["status"] == "ok"]
    if not scan_times:
        raise RuntimeError("no candidate of the scan was timed")
    rejected: dict[str, int] = {}
    for r in scan_rows:
        if r["status"] != "ok":
            rejected[r["status"]] = rejected.get(r["status"], 0) + 1

    # 3. The re-timing.
    items = retimed_items(scan_rows, t_ref, args.retimed)
    seeds = pass_seeds(args.shuffle_seed, args.passes)
    retiming_rows: list[dict] = []
    warm_retiming: list[dict] = []
    for p, seed in enumerate(seeds, 1):
        passes_order = list(items)
        random.Random(seed).shuffle(passes_order)
        warm_retiming.append(warm_up(backend, "retiming", telemetry, number=p))
        for position, item in enumerate(passes_order, 1):
            genome = stock if item["item"] == "stock" else Genome.from_dict(item["genome"])
            row = timed(backend, genome, telemetry)
            if row["status"] != "ok":
                raise RuntimeError(f"a re-timed item did not time: {item['item'][:12]} {row['reason']}")
            retiming_rows.append({"kind": "retimed", "pass": p, "position": position, "item": item["item"], "genome": item["genome"],
                                  "seed": seed, "elapsed_us": row["elapsed_us"], **telemetry_of(row)})
        append_jsonl(args.out_dir / "retiming.jsonl", warm_retiming[-1:] + [r for r in retiming_rows if r["pass"] == p])
    medians = {item["item"]: statistics.median(pass_times(retiming_rows, item["item"])) for item in items}
    candidates = [item for item in items if item["item"] != "stock"]
    best = min(candidates, key=lambda it: (medians[it["item"]], it["item"]))
    t_star, t_ref_us = medians[best["item"]], medians[t_ref.key()]
    print(f"T* {t_star:.2f} us, T_ref {t_ref_us:.2f} us, stock {medians['stock']:.2f} us", flush=True)

    # 4. The gates.
    e_pct = effect_threshold(noise, args.floor)
    a = gate_a(t_ref_us, t_star, e_pct)
    b = gate_b(scan_times, scanned, t_star, e_pct, args.budget)
    return {
        "stage": "phase0",
        "mode": args.mode,
        "registration": registration,
        "settings": settings_of(args),
        "instrument_check": checks,
        "stock_check": is_stock,
        "telemetry": telemetry_summary({"instrument_check": [checks], "aa_floor": [warm_aa] + aa_rows,
                                        "scan": [warm_scan] + scan_rows + stock_rows, "retiming": warm_retiming + retiming_rows},
                                       gpu) if telemetry else None,
        "aa_floor": {"warmup_us": warm_aa["elapsed_us"], "pairs_us": pairs,
                     "diff_pct": [abs(x - y) / ((x + y) / 2) * 100 for x, y in pairs], "noise_pct": noise},
        "scan": {"scanned": scanned, "timed": len(scan_times), "rejected": rejected, "warmup_us": warm_scan["elapsed_us"],
                 "stock_us": stock_us, "min_us": min(scan_times), "median_us": statistics.median(scan_times),
                 "max_us": max(scan_times)},
        "retiming": {
            "pass_seeds": seeds,
            "warmup_us": [w["elapsed_us"] for w in warm_retiming],
            "items": [{"item": it["item"], "median_us": medians[it["item"]], "passes_us": pass_times(retiming_rows, it["item"])}
                      for it in items],
            "t_star": {"item": best["item"], "genome": best["genome"], "median_us": t_star},
            "t_ref": {"item": t_ref.key(), "genome": t_ref.to_dict(), "median_us": t_ref_us},
            "stock": {"median_us": medians["stock"]},
        },
        "E_pct": e_pct,
        "gate_a": a,
        "gate_b": b,
        **verdict(a, b),
        "provenance": provenance,
        "utc_start": utc_start,
        "utc_end": _utc_now(),
    }


def print_report(summary: dict) -> None:
    a, b, ret = summary["gate_a"], summary["gate_b"], summary["retiming"]
    print(f"\nnoise {summary['aa_floor']['noise_pct']:.3f} %, E {summary['E_pct']:.3f} %")
    print(f"warm-up calls of stock, entering nothing: A/A {summary['aa_floor']['warmup_us']:.2f} us, "
          f"scan {summary['scan']['warmup_us']:.2f} us, re-timing "
          f"{', '.join(f'{x:.2f}' for x in summary['retiming']['warmup_us'])} us")
    print(f"scan: {summary['scan']['timed']} of {summary['scan']['scanned']} timed, rejected {summary['scan']['rejected']}")
    print(f"T* {ret['t_star']['median_us']:.2f} us, T_ref {ret['t_ref']['median_us']:.2f} us, stock {ret['stock']['median_us']:.2f} us")
    print(f"gate A (signal): G {a['G_pct']:+.3f} % against E {a['E_pct']:.3f} %: {'pass' if a['pass'] else 'FAIL'}")
    print(f"gate B (power): q {b['q']:.4f}, P {b['P']:.4f}: {'pass' if b['pass'] else 'FAIL'}")
    if summary["verdict"] == "PROCEED":
        print("verdict: both gates pass, Phase 1 is informative to run")
    else:
        print(f"verdict: {summary['verdict']}, decided by {summary['decided_by']}; Phase 1 is not run")
    if not summary["registration"]["registered"]:
        print(f"purpose: {summary['registration']['purpose']}, not a registered result")
    print(gpu_telemetry.describe(summary["telemetry"]))


if __name__ == "__main__":
    raise SystemExit(main())
