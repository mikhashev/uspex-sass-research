#!/usr/bin/env python3
"""Stage C, the confirmation pass (PREREG_STAGE_C.md, section 5): stock, T_ref,
T* and every distinct winner binary of Phase 1, 5 passes, each pass in a fresh
shuffled order; each winner also passes parity at the target shape on data
seeds 101, 202, 303; and 5000 chained launches on the best confirmed winner.
Every pass begins with one call of stock, recorded and in no median: the first
call after the GPU has idled is slower than the rest.

Usage: stage_c_confirm.py --phase0 <dir> --phase1 <dir> --out-dir <dir>
                          [--passes 5] [--shuffle-seed 20261214] [--stress 5000]
                          [--parity-seeds 101,202,303] [--timeout 20] [--mode gpu|mock]

The endpoint of a run is its winner's confirmation median T_w, never its
search-time minimum. Every timing is one evaluation through the evaluator of
search/, as Phase 0 and Phase 1 time a genome, so stock is the search's baseline
genome. Winners that assemble to one binary are timed once. A winner that fails
parity has found nothing correct faster than the common start: its run takes the
T_ref of the same pass as its endpoint and stays in the sample, and the count of
such runs per method is on record. Around every call of the harness the
state of the GPU is read, before and after, outside the harness, and written
with the timing or in parity/<item>/telemetry.jsonl; it decides nothing.

The inputs must be registered runs of one freezing commit, and Phase 0 must
have passed both gates. The output folder gets run.log, confirmation.jsonl, the
source of every distinct winner with its parity runs, and summary.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
from pathlib import Path

from stage_c_common import freezing_commit, open_run_log, registration_for, stage_provenance, _utc_now

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gpu_telemetry  # noqa: E402
from hw_candidate import build, parity_at_shape, parity_lines  # noqa: E402
from hw_pipelines import run, tests_failed  # noqa: E402
from search.emitter import assemble_candidate, render_candidate_asm  # noqa: E402
from search.evaluator import GpuHarnessBackend, MockBackend  # noqa: E402
from search.genome import Genome  # noqa: E402
from stage_c_phase0 import append_jsonl, pass_seeds, telemetry_of, timed, warm_up  # noqa: E402

REGISTERED = {"passes": 5, "shuffle_seed": 20261214, "stress": 5000, "parity_seeds": (101, 202, 303)}


def load_summary(folder: Path) -> dict:
    path = folder / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: not a run's output folder")
    return json.loads(path.read_text(encoding="utf-8"))


def phase1_settings(phase1: dict, folder: Path | None = None) -> dict:
    """l2_mb, iters and rounds of Phase 1: from its summary where the search records
    them, and what it leaves out from the command line its run.log starts with."""
    settings = {k: phase1[k] for k in ("l2_mb", "iters", "rounds") if k in phase1}
    log = folder / "run.log" if folder is not None else None
    if len(settings) < 3 and log is not None and log.is_file():
        parts = next((line.split() for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("cmd:")), [])
        for key in ("--l2-mb", "--iters", "--rounds"):
            name = key.lstrip("-").replace("-", "_")
            if name not in settings and key in parts and parts.index(key) + 1 < len(parts):
                settings[name] = int(parts[parts.index(key) + 1])
    return settings


def check_registration(mode: str, registration: dict, phase0: dict, phase1: dict, folder1: Path, out_dir: Path) -> None:
    """Refusals that need no folder: the inputs decide this pass, so they have to be
    registered runs of one freezing commit at one timing, and Phase 0 has to have passed."""
    if phase0.get("stage") != "phase0":
        raise ValueError("--phase0 is not the output of stage_c_phase0.py")
    if phase0.get("verdict") != "PROCEED":
        raise RuntimeError(f"Phase 0 decided {phase0.get('verdict')} by {phase0.get('decided_by')}: Phase 1 and its confirmation are not run")
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    if mode != "gpu":
        return
    inputs = (("phase0", phase0, bool(phase0.get("registration", {}).get("registered"))),
              ("phase1", phase1, phase1.get("mode") == "gpu"))
    for name, summary, registered in inputs:
        if not registered:
            raise RuntimeError(f"--{name} is not a registered run; a registered confirmation needs registered inputs")
        if summary["provenance"].get("git_dirty"):
            raise RuntimeError(f"--{name} was recorded from a dirty tree")
    frozen = {phase0["registration"]["freezing_commit"], freezing_commit(str(phase1["provenance"]["git_head"])), registration["freezing_commit"]}
    if None in frozen or len(frozen) != 1:
        raise RuntimeError(f"the inputs do not belong to the freezing commit of this run: {sorted(str(f)[:12] for f in frozen)}")
    shape = [int(x) for x in phase1["shape"].split("x")]
    if phase0["settings"]["shape"] != shape or phase0["settings"]["variant"] != phase1["variant"]:
        raise RuntimeError("Phase 0 and Phase 1 were not run at the same shape and kernel")
    if phase0["settings"]["budget"] != phase1["budget"] or phase0["settings"]["pipelines"] != phase1["pipelines"]:
        raise RuntimeError("Phase 0 and Phase 1 were not run with the registered budget and pipelines")
    settings = phase1_settings(phase1, folder1)
    for key in ("l2_mb", "iters", "rounds"):
        if settings.get(key) != phase0["settings"][key]:
            raise RuntimeError(f"Phase 0 and Phase 1 were not run with the same --{key.replace('_', '-')}")


def binary_sha(genome: Genome, work: Path) -> str:
    ok, _, _, sha, reason = assemble_candidate(genome, work, sm120=False)
    if not ok or not sha:
        raise RuntimeError(f"{genome.pipeline_mode} does not assemble: {reason}")
    return sha


def run_items(phase0: dict, phase1: dict, folder: Path, work: Path) -> list[dict]:
    """Stock, T_ref, T*, then the winners of the runs of Phase 1: winners that assemble
    to one binary are one item."""
    items = [
        {"item": "stock", "genome": Genome.baseline().to_dict(), "runs": []},
        {"item": "t_ref", "genome": phase0["retiming"]["t_ref"]["genome"], "runs": []},
        {"item": "t_star", "genome": phase0["retiming"]["t_star"]["genome"], "runs": []},
    ]
    for it in items:
        it["sha256"] = binary_sha(Genome.from_dict(it["genome"]), work)
    for r in phase1.get("runs", []):
        best = folder / f"{r['method']}_seed{r['seed']}_best.json"
        if not best.is_file():
            raise FileNotFoundError(f"Phase 1 lists a run without its winner: {best.name}")
        genome = Genome.from_dict(json.loads(best.read_text(encoding="utf-8")))
        sha = binary_sha(genome, work)
        entry = {"method": r["method"], "seed": r["seed"], "search_best_us": r.get("best_us"),
                 "phase1_multiseed_parity_ok": r.get("multiseed_parity_ok")}
        same = next((it for it in items if it["sha256"] == sha), None)
        if same is None:
            items.append({"item": f"winner_{sha[:12]}", "sha256": sha, "genome": genome.to_dict(), "runs": [entry]})
        else:
            same["runs"].append(entry)
    return items


def winner_parity(items: list[dict], out_dir: Path, shape: tuple[int, int], seeds: list[int], timeout: float,
                  telemetry: bool = False) -> None:
    """Each item passes --test-only --shape M K on the data seeds, and its parity lines
    are compared with the stock's; sources and parity runs stay in the output folder, and
    with telemetry so do the readings of the GPU around each call."""
    parity_dir = out_dir / "parity"
    (parity_dir / "sources").mkdir(parents=True)
    for it in items:
        genome = Genome.from_dict(it["genome"])
        src = parity_dir / "sources" / f"{it['item']}.asm"
        src.write_text(render_candidate_asm(genome, sm120=False)[0], encoding="utf-8")
        d = parity_dir / it["item"]
        d.mkdir()
        exe = build(src, d)
        readings: list[dict] = []
        report = parity_at_shape(exe, d, shape, seeds, timeout, readings=readings if telemetry else None)
        exe.unlink(missing_ok=True)
        (d / "candidate_kernels.o").unlink(missing_ok=True)
        it["parity"] = {"status": {k: v["status"] for k, v in report.items()}}
        if telemetry:
            (d / "telemetry.jsonl").write_text("".join(json.dumps(r) + "\n" for r in readings), encoding="utf-8")
            it["telemetry_readings"] = readings
    stock_dir = parity_dir / "stock"
    for it in items:
        same = all(parity_lines(parity_dir / it["item"] / f"parity_shape_seed{s}.jsonl")
                   == parity_lines(stock_dir / f"parity_shape_seed{s}.jsonl") for s in seeds)
        it["parity"]["lines_equal_to_stock"] = same
        it["parity"]["ok"] = same and all(v == "ok" for v in it["parity"]["status"].values())


def endpoints(items: list[dict]) -> tuple[list[dict], int]:
    """The endpoint of every run: its winner's confirmation median. A winner that failed
    parity has found nothing correct faster than the common start, so its run takes the
    T_ref of the same pass and stays in the sample. Returns the runs and how many did."""
    t_ref = next(it for it in items if it["item"] == "t_ref")["median_us"]
    runs, failures = [], 0
    for it in items:
        for entry in it["runs"]:
            failed = it["parity"]["ok"] is False
            failures += failed
            runs.append({**entry, "item": it["item"], "T_w": t_ref if failed else it["median_us"],
                         "parity_ok": it["parity"]["ok"], "endpoint": "t_ref" if failed else "winner"})
    return runs, failures


def stress_best(best: dict, out_dir: Path, launches: int, timeout: float, telemetry: bool = False) -> dict:
    d = out_dir / "stress"
    d.mkdir()
    src = d / "candidate_kernels.asm"
    src.write_text(render_candidate_asm(Genome.from_dict(best["genome"]), sm120=False)[0], encoding="utf-8")
    exe = build(src, d)
    before = gpu_telemetry.sample() if telemetry else None
    status, rows = run(exe, ["--stress", str(launches)], timeout * 20)
    around = {"before": before, "after": gpu_telemetry.sample()} if telemetry else None
    exe.unlink(missing_ok=True)
    (d / "candidate_kernels.o").unlink(missing_ok=True)
    (d / "stress.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if r.get("kind") != "bench"), encoding="utf-8")
    if around:
        (d / "telemetry.jsonl").write_text(json.dumps({"call": "stress", "launches": launches, **around}) + "\n", encoding="utf-8")
    return {"status": status, "failed": tests_failed(rows),
            "runs": [{"variant": r.get("variant"), "launches": r.get("launches"), "pass": r.get("pass")} for r in rows if r.get("kind") == "stress"],
            "telemetry": around}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--phase0", type=Path, required=True)
    p.add_argument("--phase1", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--passes", type=int, default=REGISTERED["passes"])
    p.add_argument("--shuffle-seed", type=int, default=REGISTERED["shuffle_seed"])
    p.add_argument("--stress", type=int, default=REGISTERED["stress"])
    p.add_argument("--parity-seeds", default=",".join(map(str, REGISTERED["parity_seeds"])))
    p.add_argument("--timeout", type=float, default=20.0)
    p.add_argument("--mode", choices=("gpu", "mock"), default="gpu")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = _utc_now()
    seeds = tuple(int(s) for s in args.parity_seeds.split(",") if s.strip())
    if args.passes <= 0 or args.stress < 0 or not seeds or args.timeout <= 0:
        raise ValueError("--passes, --parity-seeds and --timeout must be positive and --stress not negative")
    if args.mode == "gpu" and (args.passes, args.shuffle_seed, args.stress, seeds) != (
        REGISTERED["passes"], REGISTERED["shuffle_seed"], REGISTERED["stress"], REGISTERED["parity_seeds"]
    ):
        raise ValueError("a run on the GPU takes the registered --passes, --shuffle-seed, --stress and --parity-seeds")

    # 1. Refusals first: nothing is created for a run that does not start.
    phase0, phase1 = load_summary(args.phase0), load_summary(args.phase1)
    provenance = stage_provenance()
    registration = registration_for(args.mode, False, provenance, require_clean=False)
    check_registration(args.mode, registration, phase0, phase1, args.phase1, args.out_dir)
    gpu = gpu_telemetry.require() if args.mode == "gpu" else None

    # 2. The folder and the run log.
    args.out_dir.mkdir(parents=True)
    with open_run_log(args.out_dir, raw_argv, utc_start, provenance):
        print(json.dumps({"registration": registration, "phase0": str(args.phase0), "phase1": str(args.phase1), "gpu": gpu}, indent=1))
        summary = run_confirmation(args, seeds, phase0, phase1, registration, provenance, utc_start, gpu)
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print_report(summary)
    return 0


def run_confirmation(args: argparse.Namespace, seeds: tuple[int, ...], phase0: dict, phase1: dict, registration: dict,
                     provenance: dict, utc_start: str, gpu: dict | None = None) -> dict:
    shape = tuple(int(x) for x in phase1["shape"].split("x"))
    settings = phase1_settings(phase1, args.phase1)
    if args.mode == "mock":
        backend = MockBackend(M=shape[0], K=shape[1], variant=phase1["variant"])
    else:
        backend = GpuHarnessBackend(M=shape[0], K=shape[1], variant=phase1["variant"], l2_mb=settings["l2_mb"],
                                    iters=settings["iters"], rounds=settings["rounds"])
    with tempfile.TemporaryDirectory(prefix="stage_c_confirm_") as tmp:
        items = run_items(phase0, phase1, args.phase1, Path(tmp))
    telemetry = args.mode == "gpu"
    if args.mode == "gpu":
        winner_parity(items, args.out_dir, shape, list(seeds), args.timeout, telemetry)
    else:
        for it in items:
            it["parity"] = {"ok": None, "reason": "mock"}

    # The passes.
    seeds_of_passes = pass_seeds(args.shuffle_seed, args.passes)
    rows: list[dict] = []
    warm_rows: list[dict] = []
    for p, seed in enumerate(seeds_of_passes, 1):
        order = list(items)
        random.Random(seed).shuffle(order)
        warm_rows.append(warm_up(backend, "confirmation", telemetry, number=p))
        for position, it in enumerate(order, 1):
            row = timed(backend, Genome.from_dict(it["genome"]), telemetry)
            if row["status"] != "ok":
                raise RuntimeError(f"{it['item']} did not time: {row['reason']}")
            rows.append({"kind": "timed", "pass": p, "position": position, "item": it["item"], "seed": seed,
                         "elapsed_us": row["elapsed_us"], **telemetry_of(row)})
        append_jsonl(args.out_dir / "confirmation.jsonl", warm_rows[-1:] + [r for r in rows if r["pass"] == p])
        print(f"pass {p}/{args.passes}", flush=True)
    for it in items:
        it["passes_us"] = [r["elapsed_us"] for r in rows if r["item"] == it["item"]]
        it["median_us"] = statistics.median(it["passes_us"])

    by_item = {it["item"]: it for it in items}
    runs, failures = endpoints(items)
    winners = [it for it in items if it["runs"] and it["parity"]["ok"] is not False]
    best = min(winners, key=lambda it: (it["median_us"], it["item"])) if winners else None
    out = {
        "stage": "confirmation",
        "mode": args.mode,
        "registration": registration,
        "settings": {"shape": list(shape), "variant": phase1["variant"], **settings, "passes": args.passes,
                     "shuffle_seed": args.shuffle_seed, "pass_seeds": seeds_of_passes, "stress": args.stress,
                     "parity_seeds": list(seeds)},
        "inputs": {"phase0": {k: phase0.get(k) for k in ("verdict", "decided_by", "E_pct")},
                   "phase1": {k: phase1.get(k) for k in ("budget", "shape", "variant", "pipelines")},
                   "phase1_excluded_runs": phase1.get("excluded_runs", [])},
        "items": [{k: it.get(k) for k in ("item", "sha256", "median_us", "passes_us", "runs", "parity")} for it in items],
        "genomes": {it["item"]: it["genome"] for it in items},
        "runs": runs,
        "warmup_us": [w["elapsed_us"] for w in warm_rows],
        "parity_failures": failures,
        "telemetry": {
            "source": gpu_telemetry.source(), "start": gpu, "fields": list(gpu_telemetry.FIELDS),
            "passes": gpu_telemetry.summarize(gpu_telemetry.all_readings(rows + warm_rows)),
            "parity": {it["item"]: gpu_telemetry.summarize(it["telemetry_readings"]) for it in items},
        } if telemetry else None,
        "stock_median_us": by_item["stock"]["median_us"],
        "t_ref_median_us": by_item["t_ref"]["median_us"],
        "t_star_median_us": by_item["t_star"]["median_us"],
        "E_pct": phase0["E_pct"],
        "noise_pct": phase0["aa_floor"]["noise_pct"],
        "best_winner": None,
        "stress": None,
        "provenance": provenance,
        "utc_start": utc_start,
        "utc_end": _utc_now(),
    }
    if best is not None:
        out["best_winner"] = {
            "item": best["item"], "sha256": best["sha256"], "genome": best["genome"], "median_us": best["median_us"],
            "runs": best["runs"], "vs_stock_pct": (best["median_us"] / by_item["stock"]["median_us"] - 1) * 100,
        }
        if args.mode == "gpu" and args.stress:
            out["stress"] = stress_best(best, args.out_dir, args.stress, args.timeout, telemetry)
    return out


def print_report(summary: dict) -> None:
    print(f"\nstock {summary['stock_median_us']:.2f} us, T_ref {summary['t_ref_median_us']:.2f} us, T* {summary['t_star_median_us']:.2f} us")
    print(f"warm-up calls of stock, entering nothing: {', '.join(f'{x:.2f}' for x in summary['warmup_us'])} us")
    for it in summary["items"]:
        if it["runs"]:
            print(f"  {it['item']}: {it['median_us']:.2f} us, {len(it['runs'])} run(s), parity {it['parity']}")
    best = summary["best_winner"]
    if best:
        print(f"best confirmed winner {best['item']}: {best['median_us']:.2f} us, {best['vs_stock_pct']:+.2f} % against stock")
    print(f"runs with an endpoint: {len(summary['runs'])}, of which at T_ref for a parity failure: {summary['parity_failures']}")
    if summary.get("telemetry"):
        print("passes: " + gpu_telemetry.describe({"all": summary["telemetry"]["passes"]}))
    if summary["stress"] is not None:
        print(f"stress: {summary['stress']['status']}, {summary['stress']['failed'] or 'all passed'}")
    if not summary["registration"]["registered"]:
        print(f"purpose: {summary['registration']['purpose']}, not a registered result")


if __name__ == "__main__":
    raise SystemExit(main())
