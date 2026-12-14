#!/usr/bin/env python3
"""Which of the three genes that tell T* from T_ref costs the time on the shapes
with K 2560: an engineering run outside the registration.

On 5120x25600, T* is T_ref and three genes more (artifacts/stage_c/phase0/): the
weights are read with ef_ltc256 instead of plain, the activations with el instead
of plain, and the pointers stride four blocks instead of one. On every shape with
K 2560 timed with the one-warp kernel the three together cost 4 to 5 % against
T_ref, and nowhere else (shapes/). This times, next to the stock harness and with
scripts/shape_sweep.py, five runs each, both kernels, from a clean tree,

- the eight combinations of the three genes;
- ef_ltc128 and na_ltc256 for the weights, the other two hints for the weights
  among the ten fastest combinations of Phase 0, and ef alone;
- the two ends of the cube once more with a stride of two;

on

- the three shapes with K 2560: 5120x2560, 6144x2560 and 32768x2560;
- 6144x4096 and 2560x9728 with the one-warp kernel, where the three cost nothing
  (at K 9728 a row holds 38 blocks, two over a multiple of four as at K 2560);
- 5120x25600, where they were chosen.

scripts/bench_sweeps.py discards one run of every executable on every shape before
the five it keeps.

Usage: which_gene.py --out-dir <dir> [--shapes 5120x2560,...] [--runs 5]

The output folder gets the source of each combination, its sweep, summary.json
and run.log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]  # artifacts/stage_c/tstar_hardening/
for path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import gpu_telemetry  # noqa: E402
import shape_sweep  # noqa: E402
from hw_candidate import build  # noqa: E402
from hw_pipelines import BUILD_DIR  # noqa: E402
from search.emitter import render_candidate_asm  # noqa: E402
from search.genome import Genome  # noqa: E402
from stage_c_common import _utc_now, open_run_log, stage_provenance  # noqa: E402

PURPOSE = "an engineering run outside the registration: it changes nothing of Stage C"
PHASE0 = REPO_ROOT / "artifacts" / "stage_c" / "phase0" / "summary.json"
DEFAULT_SHAPES = "5120x2560,6144x2560,32768x2560,6144x4096,2560x9728,5120x25600"
# name, from the three genes: weights_activations_u<stride>
CANDIDATES = {
    # the eight combinations of the three genes
    "plain_plain_u1": ("plain", "plain", 1),
    "ef_ltc256_plain_u1": ("ef_ltc256", "plain", 1),
    "plain_el_u1": ("plain", "el", 1),
    "plain_plain_u4": ("plain", "plain", 4),
    "ef_ltc256_el_u1": ("ef_ltc256", "el", 1),
    "ef_ltc256_plain_u4": ("ef_ltc256", "plain", 4),
    "plain_el_u4": ("plain", "el", 4),
    "ef_ltc256_el_u4": ("ef_ltc256", "el", 4),
    # other hints for the weights
    "ef_ltc128_el_u4": ("ef_ltc128", "el", 4),
    "na_ltc256_el_u4": ("na_ltc256", "el", 4),
    "ef_el_u4": ("ef", "el", 4),
    "ef_ltc128_plain_u1": ("ef_ltc128", "plain", 1),
    # the two ends of the cube with a stride of two
    "plain_plain_u2": ("plain", "plain", 2),
    "ef_ltc256_el_u2": ("ef_ltc256", "el", 2),
}
ALIASES = {"t_ref": "plain_plain_u1", "t_star": "ef_ltc256_el_u4"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--shapes", default=DEFAULT_SHAPES)
    p.add_argument("--runs", type=int, default=5)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = _utc_now()
    if args.out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.out_dir}")
    phase0 = json.loads(PHASE0.read_text(encoding="utf-8"))
    ref = Genome.from_dict(phase0["retiming"]["t_ref"]["genome"])
    star = Genome.from_dict(phase0["retiming"]["t_star"]["genome"])
    if replace(ref, w_cache_policy=star.w_cache_policy, x_cache_policy=star.x_cache_policy,
               unroll_ptr_stride=star.unroll_ptr_stride) != star:
        raise RuntimeError("In the Phase 0 summary T* is not T_ref and three genes more")
    provenance = stage_provenance()
    if provenance["git_dirty"]:
        raise RuntimeError("Refusing: the git working tree is dirty; this run is recorded from a clean tree")
    gpu = gpu_telemetry.require()
    shapes = [tuple(int(n) for n in s.split("x")) for s in args.shapes.split(",")]
    names = ",".join(f"{m}x{k}" for m, k in shapes)
    genomes = {name: replace(ref, w_cache_policy=weights, x_cache_policy=activations, unroll_ptr_stride=stride)
               for name, (weights, activations, stride) in CANDIDATES.items()}
    if genomes[ALIASES["t_ref"]] != ref or genomes[ALIASES["t_star"]] != star:
        raise RuntimeError("The two ends of the cube are not the genomes of Phase 0")

    args.out_dir.mkdir(parents=True)
    with open_run_log(args.out_dir, raw_argv, utc_start, provenance), tempfile.TemporaryDirectory(prefix="stage_c_genes_") as tmp:
        print(json.dumps({"purpose": PURPOSE, "gpu": gpu, "shapes": [f"{m}x{k}" for m, k in shapes]}, indent=1))
        built = {"stock": BUILD_DIR / "q81_bench"}
        sources = {}
        for name, genome in genomes.items():
            source = args.out_dir / f"{name}.asm"
            source.write_text(render_candidate_asm(genome, sm120=False)[0], encoding="utf-8")
            sources[name] = {"file": source.name, "sha256_16": hashlib.sha256(source.read_bytes()).hexdigest()[:16],
                             "weights": genome.w_cache_policy, "activations": genome.x_cache_policy,
                             "pointer_stride": genome.unroll_ptr_stride}
            for alias, name_of in ALIASES.items():
                if name_of == name:
                    sources[name]["also"] = alias
            # Each into a folder of its own: the build writes fixed names into the folder it is given.
            (Path(tmp) / name).mkdir()
            built[name] = build(source, Path(tmp) / name)
        if len({s["sha256_16"] for s in sources.values()}) != len(sources):
            raise RuntimeError("Two combinations render to the same source")
        print(f"{len(built)} executables: the stock harness and {len(sources)} combinations, no two of the same source")

        sweeps = {}
        for name, exe in built.items():
            out = args.out_dir / f"{name}.json"
            print(f"\n== {name}", flush=True)
            sys.argv = ["shape_sweep.py", str(exe), "--shapes", names, "--runs", str(args.runs), "--out", str(out)]
            shape_sweep.main()
            sweeps[name] = json.loads(out.read_text(encoding="utf-8"))

        table = {}
        rejected = [f"{m}x{k}" for m, k in shapes if "rejected" in sweeps["stock"]["shapes"][f"{m}x{k}"]]
        for m, k in shapes:
            key = f"{m}x{k}"
            if key in rejected:
                continue
            row = {"engine": sweeps["stock"]["shapes"][key]["engine"], "bytes_160": sweeps["stock"]["shapes"][key]["bytes_160"]}
            for kernel in ("1w", "4w"):
                ns = {name: sweeps[name]["shapes"][key]["ns_per_launch"][kernel] for name in built}
                row[kernel] = {"ns": ns,
                               "vs_stock_pct": {name: (ns[name] / ns["stock"] - 1) * 100 for name in built},
                               "vs_t_ref_pct": {name: (ns[name] / ns[ALIASES["t_ref"]] - 1) * 100 for name in built}}
            table[key] = row
        summary = {
            "stage": "tstar_genes",
            "registration": {"registered": False, "purpose": PURPOSE},
            "phase0": {"git_head": phase0["provenance"]["git_head"], "freezing_commit": phase0["registration"]["freezing_commit"],
                       "verdict": phase0["verdict"], "decided_by": phase0["decided_by"]},
            "settings": {"shapes": [f"{m}x{k}" for m, k in shapes], "runs": args.runs, "rounds": sweeps["stock"]["rounds"],
                         "iters": sweeps["stock"]["iters"], "seed": sweeps["stock"]["seed"], "threshold": sweeps["stock"]["threshold"]},
            "combinations": sources,
            "benchmarks": {name: sweep["bench"] for name, sweep in sweeps.items()},
            "rejected_shapes": rejected,
            "table": table,
            "gpu": {"source": gpu_telemetry.source(), "start": gpu, "end": gpu_telemetry.sample()},
            "provenance": provenance,
            "utc_start": utc_start,
            "utc_end": _utc_now(),
        }
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

        order = list(built)
        print(f"\nus of the stock harness, T_ref and T*")
        print(f"{'shape':>11} {'k':3} {'stock':>8} {'T_ref':>8} {'T*':>8}")
        for key, row in table.items():
            for kernel in ("1w", "4w"):
                mark = "engine" if kernel == row["engine"] else ""
                print(f"{key:>11} {kernel:3} {row[kernel]['ns']['stock']/1e3:8.2f} {row[kernel]['ns'][ALIASES['t_ref']]/1e3:8.2f} "
                      f"{row[kernel]['ns'][ALIASES['t_star']]/1e3:8.2f}  {mark}")
        print(f"\nevery combination against T_ref, %")
        for kernel in ("1w", "4w"):
            print(f"\n{kernel}")
            print(f"{'combination':20} | " + " ".join(f"{key:>11}" for key in table))
            for name in order:
                print(f"{name:20} | " + " ".join(f"{table[key][kernel]['vs_t_ref_pct'][name]:+10.1f}%" for key in table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
