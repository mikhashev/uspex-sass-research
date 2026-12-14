#!/usr/bin/env python3
"""The fastest combination of the registered Phase 0, hardened: an engineering run
outside the registration.

The genome that artifacts/stage_c/phase0/summary.json names as T*, and the default
combination T_ref beside it, go through the two checks a kernel gets before it is
proposed for the engine, next to the stock harness, from a clean tree:

1. scripts/hw_candidate.py: the shape table of both kernels over every shape, five
   runs; the parity at 5120x25600 on three seeds, compared line for line with the
   stock's; 5000 chained launches.
2. scripts/harden_candidate.py, on T* alone: every shape the engine reaches, on six
   seeds, its output compared line for line with the stock's; then three runs of
   50000 chained launches.

Nothing here is a registered run, and it changes nothing of Stage C: the verdict of
Phase 0 stands as it is. The output folder gets the two sources, the records of both
checks, summary.json and run.log.

Usage: harden.py --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]  # artifacts/stage_c/tstar_hardening/
for path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import gpu_telemetry  # noqa: E402
import harden_candidate  # noqa: E402
import hw_candidate  # noqa: E402
from search.emitter import render_candidate_asm  # noqa: E402
from search.genome import Genome  # noqa: E402
from stage_c_common import _utc_now, open_run_log, stage_provenance  # noqa: E402

PURPOSE = "an engineering run outside the registration: it changes nothing of Stage C"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args(argv)


def through(script, argv: list[str]) -> None:
    """One of the two scripts, in this process, so that what it prints lands in run.log."""
    sys.argv = [script.__name__, *argv]
    script.main()


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = _utc_now()
    if args.out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.out_dir}")
    phase0 = json.loads((REPO_ROOT / "artifacts" / "stage_c" / "phase0" / "summary.json").read_text(encoding="utf-8"))
    provenance = stage_provenance()
    if provenance["git_dirty"]:
        raise RuntimeError("Refusing: the git working tree is dirty; this run is recorded from a clean tree")
    gpu = gpu_telemetry.require()

    args.out_dir.mkdir(parents=True)
    with open_run_log(args.out_dir, raw_argv, utc_start, provenance):
        print(json.dumps({"purpose": PURPOSE, "gpu": gpu,
                          "phase0": {"verdict": phase0["verdict"], "decided_by": phase0["decided_by"],
                                     "freezing_commit": phase0["registration"]["freezing_commit"],
                                     "git_head": phase0["provenance"]["git_head"]}}, indent=1))
        sources, genomes = {}, {}
        for name in ("t_star", "t_ref"):
            genome = Genome.from_dict(phase0["retiming"][name]["genome"])
            sources[name] = args.out_dir / f"{name}.asm"
            sources[name].write_text(render_candidate_asm(genome, sm120=False)[0], encoding="utf-8")
            genomes[name] = genome.to_dict()
            print(f"{name}: {genome.pipeline_mode}, weights {genome.w_cache_policy}, activations {genome.x_cache_policy}, "
                  f"pointer stride {genome.unroll_ptr_stride}, loads {genome.load_placement}", flush=True)

        # 1. The table next to the stock harness, the parity at the shape, the short stress.
        table = args.out_dir / "table"
        through(hw_candidate, [str(sources["t_star"]), str(sources["t_ref"]), "--seeds", "1,101,202", "--shape", "5120", "25600",
                               "--runs", "5", "--stress", "5000", "--regs", "48", "--keep-bench-runs", "--out", str(table)])
        for folder in sorted(table.iterdir()):
            # What was built is not a record; the stress records keep their tests and verdicts,
            # and the table samples are the bench runs' to keep.
            for path in [*folder.glob("*.o"), *folder.glob("q81_bench*")]:
                path.unlink()
            path = folder / "stress.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("{")]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows if r.get("kind") != "bench"), encoding="utf-8")

        # 2. Every shape the engine reaches, six seeds, against the stock harness; the long stress.
        hardening = args.out_dir / "hardening"
        through(harden_candidate, [str(sources["t_star"]), "--out", str(hardening)])

        t_star = json.loads((table / "t_star" / "summary.json").read_text(encoding="utf-8"))
        t_ref = json.loads((table / "t_ref" / "summary.json").read_text(encoding="utf-8"))
        hard = json.loads((hardening / "hardening.json").read_text(encoding="utf-8"))
        checks = {
            "t_star_parity_lines_equal_to_stock": t_star["parity_lines_equal_to_stock"],
            "t_ref_parity_lines_equal_to_stock": t_ref["parity_lines_equal_to_stock"],
            "stock_ok": t_star["stock"]["status"] == "ok",
            "t_star_ok": t_star["candidate"]["status"] == "ok",
            "t_ref_ok": t_ref["candidate"]["status"] == "ok",
            "hardening_all_equal_to_stock": hard["all_equal_to_stock"],
            "hardening_stress_pass": hard["stress"]["pass"],
        }
        summary = {
            "stage": "tstar_hardening",
            "registration": {"registered": False, "purpose": PURPOSE},
            "phase0": {"git_head": phase0["provenance"]["git_head"], "freezing_commit": phase0["registration"]["freezing_commit"],
                       "verdict": phase0["verdict"], "decided_by": phase0["decided_by"]},
            "genomes": genomes,
            "checks": checks,
            "all_pass": all(checks.values()),
            "table": {"seeds": t_star["seeds"], "shape": t_star["shape"], "runs": t_star["runs"], "stress": t_star["stress"],
                      "stock": {"status": t_star["stock"]["status"], "stress": t_star["stock"].get("stress"), "bench_us": t_star["stock"]["bench_us"]},
                      "t_ref": {"status": t_ref["candidate"]["status"], "stress": t_ref["candidate"].get("stress"),
                                "parity_at_shape": t_ref["candidate"].get("parity_at_shape"), "bench_us": t_ref["candidate"]["bench_us"]},
                      "t_star": {"status": t_star["candidate"]["status"], "stress": t_star["candidate"].get("stress"),
                                 "parity_at_shape": t_star["candidate"].get("parity_at_shape"), "bench_us": t_star["candidate"]["bench_us"]}},
            "hardening": hard,
            "gpu": {"source": gpu_telemetry.source(), "start": gpu, "end": gpu_telemetry.sample()},
            "provenance": provenance,
            "utc_start": utc_start,
            "utc_end": _utc_now(),
        }
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(f"\nall checks pass: {summary['all_pass']}")
        for name, value in checks.items():
            print(f"  {name}: {value}")
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
