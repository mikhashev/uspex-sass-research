#!/usr/bin/env python3
"""Where the time of a decode step goes, kernel by kernel, on a profiling build of the engine.

The engine has a profiling build (`SASS_DEFINES=-DPROFILE_QMD`): every QMD of a chain releases
with the offset of its kernel in the kernel pack and the timestamp of the GPU at its completion,
and once a chain is over the engine writes those records, sixteen bytes each, to its file
descriptor 3; the time the host takes to select a token goes to descriptor 4. This driver runs
such a build on the setting of the parity calls of the end-to-end check (`--bench-pp`, `--tokens`,
`--seed`, `-n`): one prefill of the synthesized prompt, then a fixed number of decode steps. Per
engine and model it makes a number of calls, each with the two descriptors kept in the folder,
and reads from every trace the decode steps: a step is the records from one embedding QMD to the
next, and the time of a kernel is from the completion of the QMD before it to its own. The
stages are those of the engine's own `profile_qmd.py` (RMSNorm, Q, K and V, attention and RoPE,
O projection, Gate, Up and SwiGLU, Down projection, LM head, activation packing, select token);
the kernel names are read with `nm` from the kernel pack next to the engine.

The times are of a profiled build and say where the time goes; they are not the speed of the
engine and are not set against the times of the plain build.

Nothing here is judged beyond the stops: a call that exits with anything but 0, prints no perf
block or does not end in time, a line with Xid in the kernel log, and a trace that is short,
unordered or has no decode steps.

Usage: profile_decode.py --arm A=<asm-llm-gpu> [--arm C=<asm-llm-gpu>] --models <dir>
                         --names <a.gguf,b.gguf,...> --layers 28,28,36 [--rounds 2]
                         [--bench-pp 512 --tokens 128 --seed 42] [--gpu 0] --out-dir <dir>
                         [--engine-arg NAME=<words>]... [--keep-stdout] [--require-clean]

The engines are built by `make -C 00-engine/kernels/sm86/dense BUILD=build/profile
SASS_DEFINES=-DPROFILE_QMD SSE2=1` in the checkout of an arm; the binary is given here out of
the folder of that build, where the kernel pack lies next to it. With `--require-clean` the run
is refused, before its folder exists, unless the tree is clean and the checkout of every engine
is clean. The exit code is 0 when every call was made and read, and 3 when the run stopped.

One binary can be run under a second name with other words on its command line, `--arm F=<binary>
--engine-arg F=--kv-fp16`: the two arms are then the same engine two ways, read side by side.
What the engine prints as text is kept as it came, `<call>.stdout.bin`, with `--keep-stdout`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for folder in (HERE, REPO_ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import gpu_telemetry  # noqa: E402
import three_arms  # noqa: E402
from shakedown import PERF, without_paths  # noqa: E402
from stage_c_common import _utc_now, open_run_log, stage_provenance  # noqa: E402

STOPPED = 3
ARM = re.compile(r"^[A-Z]$")
RECORD = struct.Struct("<IIQ")             # the offset of the kernel in the pack, a word, the timestamp of the GPU in nanoseconds
MIN_STEPS = 16
# The engine under a shell, so that its descriptors 3 and 4 are files of the folder; exec makes the engine the process itself.
SCRIPT = 'exec "$0" "$@" 3>"$TRACE" 4>"$SELECT" 2>"$STDERR"'


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arm", action="append", required=True, metavar="NAME=BINARY", help="a profiling build, as many as wanted, as A=..., C=...")
    p.add_argument("--engine-arg", action="append", default=[], metavar="NAME=WORDS", help="words added to the command line of the engine of arm NAME, once for an arm given: F=--kv-fp16")
    p.add_argument("--keep-stdout", action="store_true", help="keep what the engine prints as text, <call>.stdout.bin, beside its descriptors")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--names", required=True, help="model files to run, comma-separated, smallest first")
    p.add_argument("--layers", required=True, help="the layers of every file, comma-separated, in the order of --names")
    p.add_argument("--rounds", type=int, default=2, help="calls of every engine on every model; the order of the engines turns between rounds")
    p.add_argument("--bench-pp", type=int, default=512)
    p.add_argument("--tokens", type=int, default=128, help="decode steps asked, the engine's -n")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--require-clean", action="store_true", help="refuse unless this tree is clean and the checkout of every engine is clean")
    return p.parse_args(argv)


def arms_of(values: list[str]) -> dict[str, Path]:
    """The engines by name, one capital letter each, in alphabetical order."""
    out: dict[str, Path] = {}
    for value in values:
        name, _, path = value.partition("=")
        if not ARM.match(name) or not path or name in out:
            raise ValueError(f"--arm takes NAME=BINARY with NAME one capital letter, once each; got {value!r}")
        out[name] = Path(path)
    return dict(sorted(out.items()))


def engine_args_of(values: list[str], arms: dict) -> dict[str, list[str]]:
    """The words added to the command line of an engine, by the name of its arm, in alphabetical order."""
    out: dict[str, list[str]] = {}
    for value in values:
        name, _, text = value.partition("=")
        if not ARM.match(name) or name not in arms or name in out or not text.strip():
            raise ValueError(f"--engine-arg takes NAME=WORDS, once, for an arm given with --arm, NAME one capital letter; got {value!r}")
        out[name] = shlex.split(text)
    return dict(sorted(out.items()))


def models_of(args: argparse.Namespace) -> list[tuple[Path, int]]:
    names = [n for n in args.names.split(",") if n]
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    if not names or len(names) != len(layers) or any(k <= 0 for k in layers) or len(set(names)) != len(names) or args.rounds < 1:
        raise ValueError("--names and --layers take the same number of entries, the layers positive, the files once each; --rounds at least 1")
    return [(args.models.resolve() / n, k) for n, k in zip(names, layers)]


def kernel_names(pack: Path) -> dict[int, str]:
    """The offset of a kernel in the pack to its name, read as the engine's own profile_qmd.py reads it."""
    names = {}
    listing = subprocess.run(["nm", "-n", str(pack)], capture_output=True, text=True, check=True).stdout
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] == "R" and fields[2].startswith("k_"):
            names[int(fields[0], 16)] = fields[2]
    return names


def graphs_of(data: bytes, names: dict[int, str]) -> list[list[tuple[str, int]]]:
    """The chains of a trace: (kernel name, timestamp) per record, a chain starting at every embedding kernel."""
    if len(data) % RECORD.size:
        raise ValueError(f"the trace has {len(data)} bytes, not a multiple of {RECORD.size}")
    out: list[list[tuple[str, int]]] = []
    previous = None
    for symbol, _, stamp in RECORD.iter_unpack(data):
        if not stamp or (previous is not None and stamp < previous):
            raise ValueError("incomplete or unordered QMD timestamps")
        previous = stamp
        name = names.get(symbol)
        if name is None:
            raise ValueError(f"a record names no kernel: offset {symbol:#x}")
        if name.startswith("k_embed"):
            out.append([])
        if not out:
            raise ValueError("trace starts after the embedding QMD")
        out[-1].append((name, stamp))
    return out


def decode_chains(graphs: list) -> list:
    """The chains of the decode steps: those of the length most chains have, when no other length comes near."""
    lengths = Counter(len(g) for g in graphs)
    common, count = lengths.most_common(1)[0]
    runner_up = lengths.most_common(2)[1][1] if len(lengths) > 1 else 0
    if count < MIN_STEPS or runner_up * 2 >= count:
        raise ValueError(f"the chains are {dict(sorted(lengths.items()))} records long; {count} of the common length against {runner_up}: no decode steps to read")
    return [g for g in graphs if len(g) == common]


def stage_of(name: str, state: dict, layers: int) -> str:
    """The stage of a kernel in a decode step, as the engine's profile_qmd.py sorts them; `state` carries the counters across the step."""
    if "rmsnorm" in name:
        state["norms"] += 1
        state["attention"] = state["swiglu"] = False
        return "RMSNorm"
    if "argmax" in name or "sample_candidates" in name:
        return "Select token"
    if state["norms"] > 2 * layers:
        return "LM head"
    if "rope" in name or "gqa" in name:
        state["attention"] = True
        return "Attention and RoPE"
    if "quant" in name or "pack_f16" in name:
        return "Activation packing"
    if state["norms"] % 2:
        return "O projection" if state["attention"] else "Q, K and V"
    if state["swiglu"]:
        return "Down projection"
    state["swiglu"] = "swiglu" in name
    return "Gate, Up and SwiGLU"


def per_step(chain: list, layers: int) -> tuple[dict[str, int], dict[str, int], int]:
    """(nanoseconds by stage, nanoseconds by kernel, nanoseconds from the embedding to the last kernel) of one decode step."""
    by_stage, by_kernel, total = Counter(), Counter(), 0
    state = {"norms": 0, "attention": False, "swiglu": False}
    for (name, stamp), (_, before) in zip(chain[1:], chain):
        took = stamp - before
        by_stage[stage_of(name, state, layers)] += took
        by_kernel[name] += took
        total += took
    return by_stage, by_kernel, total


def read_trace(data: bytes, names: dict[int, str], layers: int) -> dict:
    """One trace: its chains, and over its decode steps the time by stage and by kernel, in microseconds per step."""
    graphs = graphs_of(data, names)
    chains = decode_chains(graphs)
    stages, kernels, launches, totals = Counter(), Counter(), Counter(), []
    for chain in chains:
        by_stage, by_kernel, total = per_step(chain, layers)
        stages.update(by_stage)
        kernels.update(by_kernel)
        launches.update(name for name, _ in chain[1:])
        totals.append(total)
    n = len(chains)
    return {"chains": len(graphs), "chain_lengths": {str(k): v for k, v in sorted(Counter(len(g) for g in graphs).items())},
            "decode_steps": n, "records_per_step": len(chains[0]),
            "step_us": {"mean": statistics.mean(totals) / 1e3, "median": statistics.median(totals) / 1e3, "min": min(totals) / 1e3, "max": max(totals) / 1e3},
            "stage_us": {k: v / n / 1e3 for k, v in stages.items()},
            "kernel_us": {k: v / n / 1e3 for k, v in kernels.items()},
            "launches_per_step": {k: v / n for k, v in launches.items()}}


def combine(readings: list[dict]) -> dict:
    """Over the calls of one engine on one model: the mean of every figure per step, and the step's mean of every call."""
    n = len(readings)
    out = {"calls": n, "decode_steps": sum(r["decode_steps"] for r in readings), "records_per_step": readings[0]["records_per_step"],
           "step_us": {k: statistics.mean(r["step_us"][k] for r in readings) for k in ("mean", "median", "min", "max")},
           "step_us_by_call": [round(r["step_us"]["mean"], 1) for r in readings]}
    for what in ("stage_us", "kernel_us"):
        keys = Counter()
        for r in readings:
            keys.update(r[what].keys())
        out[what] = {k: sum(r[what].get(k, 0) for r in readings) / n for k, _ in keys.most_common()}
    launches = Counter()
    for r in readings:
        launches.update(r["launches_per_step"])
    out["launches_per_step"] = {k: v / n for k, v in launches.items()}
    total = sum(out["stage_us"].values())
    out["stage_share_pct"] = {k: 100 * v / total for k, v in out["stage_us"].items()}
    out["kernel_share_pct"] = {k: 100 * v / total for k, v in out["kernel_us"].items()}
    return out


def table(title: str, values: dict, share: dict, launches: dict | None = None) -> list[str]:
    """Lines of a table: microseconds per step, the share of the step, and the launches per step when there are."""
    out = [title, f"    {'':52s} {'us/step':>8s} {'share':>7s}" + (f" {'launches':>8s}" if launches is not None else "")]
    for name, value in values.items():
        line = f"    {name[:52]:52s} {value:8.2f} {share.get(name, 0.0):6.2f} %"
        out.append(line + (f" {launches.get(name, 0):8.1f}" if launches is not None else ""))
    return out


def one_call(engine: Path, model: Path, args: argparse.Namespace, stems: dict, log: three_arms.KernelLog, since: float, extra: tuple = ()) -> dict:
    """One call of the engine, its descriptors kept in the folder; the GPU is read before and after it. A call that does not end in time stops the run.
    `extra` goes on the command line of the engine after the driver's own words."""
    before = gpu_telemetry.sample()
    start = time.monotonic()
    env = dict(os.environ, TRACE=str(stems["trace"]), SELECT=str(stems["select"]), STDERR=str(stems["stderr"]))
    arguments = ["-m", str(model), "--gpu", str(args.gpu), "--bench-pp", str(args.bench_pp), "--tokens", "--seed", str(args.seed), "-n", str(args.tokens), *extra]
    try:
        # what the engine prints as text need not be well-formed UTF-8, so its stdout is kept as a hash and a length
        proc = subprocess.run(["sh", "-c", SCRIPT, str(engine), *arguments], capture_output=True, env=env, stdin=subprocess.DEVNULL,
                              timeout=args.timeout)
    except subprocess.TimeoutExpired:
        try:
            three_arms.guard(log, since)
        except three_arms.Stop as stop:
            raise three_arms.Stop(str(stop), model=model.name) from None
        raise three_arms.Stop(f"{engine.name} did not end in {args.timeout:g} s", model=model.name) from None
    wall = time.monotonic() - start
    after = gpu_telemetry.sample()
    three_arms.guard(log, since)
    stderr = stems["stderr"].read_text(encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise three_arms.Stop(f"{engine.name} exited with {proc.returncode} on {model.name}: {stderr[-300:]!r}", model=model.name)
    if not PERF.search(stderr):
        raise three_arms.Stop(f"{engine.name} printed no perf block on {model.name}: {stderr[-300:]!r}", model=model.name)
    perf = PERF.search(stderr)
    if args.keep_stdout:
        stems["stdout"].write_bytes(proc.stdout)
    return {"returncode": proc.returncode, "wall_s": round(wall, 3), "telemetry": {"before": before, "after": after},
            "perf": {"prefill_tokens": int(perf[1]), "prefill_ms": float(perf[2]), "decode_tokens": int(perf[4]), "decode_ms": float(perf[5])},
            "stdout_bytes": len(proc.stdout), "stdout_sha256": hashlib.sha256(proc.stdout).hexdigest(),
            "trace_bytes": stems["trace"].stat().st_size, "select_bytes": stems["select"].stat().st_size}


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = _utc_now()
    if args.out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.out_dir}")
    arms = {name: path.resolve() for name, path in arms_of(args.arm).items()}
    engine_args = engine_args_of(args.engine_arg, arms)
    models = models_of(args)
    missing = [str(m) for m, _ in models if not m.is_file()] + [str(e.with_name("kernels_sm86.o")) for e in arms.values() if not e.with_name("kernels_sm86.o").is_file()]
    if missing:
        raise FileNotFoundError(" ".join(missing))
    # The refusals come before the folder exists (CHECKLIST.md, "Run scripts"), and the snapshot of the tree is the one taken at the start.
    provenance = dict(stage_provenance())
    provenance["driver_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), HERE / "three_arms.py")}
    provenance["engines"] = three_arms.engines_record(arms)
    packs = {name: kernel_names(e.with_name("kernels_sm86.o")) for name, e in arms.items()}
    for name, names in packs.items():
        provenance["engines"][name]["kernels_in_pack"] = len(names)
    if args.require_clean:
        if provenance["git_dirty"]:
            raise RuntimeError("Refusing run: the working tree of this repository is not clean (--require-clean)")
        unclean = [f"{name}: {record['checkout_status'][:80] or '?'}" for name, record in provenance["engines"].items() if record["checkout_status"] != ""]
        if unclean:
            raise RuntimeError("Refusing run: the checkout of an engine is not clean (--require-clean): " + "; ".join(unclean))
    gpu = gpu_telemetry.require()
    redact = [*arms.values(), args.models.resolve(), args.out_dir.resolve()]
    recorded_argv = [without_paths(a, *redact) for a in raw_argv]
    setting = {"gpu": args.gpu, "bench_pp": args.bench_pp, "tokens": args.tokens, "seed": args.seed, "rounds": args.rounds, "engine_args": engine_args}

    args.out_dir.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:          # the journal's own output stays here: it carries the name of the host
        log = three_arms.KernelLog(Path(tmp))
        since = time.time() + 1.0                       # the log has been followed from two seconds ago; nothing is called for another second
        summary = {"stage": "profile_decode", "utc_start": utc_start, "engines": provenance["engines"], "setting": setting, "models": {}, "stopped": None}
        readings = {model.name: {name: [] for name in arms} for model, _ in models}
        report: list[str] = []
        with open_run_log(args.out_dir, recorded_argv, utc_start, provenance):
            print(json.dumps({"purpose": "where the time of a decode step goes, kernel by kernel, on profiling builds of the engine; not the speed of the engine",
                              "gpu": gpu, "engines": provenance["engines"], "setting": setting,
                              "models": [{"file": m.name, "layers": k} for m, k in models]}, indent=1))
            try:
                with (args.out_dir / "calls.jsonl").open("w", encoding="utf-8") as rows:
                    for model, layers in models:
                        found = summary["models"].setdefault(model.name, {"file": model.name, "bytes": model.stat().st_size, "sha256": three_arms.sha256_of(model), "layers": layers, "engines": {}})
                        print(f"\n== {model.name}, {model.stat().st_size / 1e9:.2f} GB, sha256 {found['sha256'][:16]}, {layers} layers", flush=True)
                        for round_no in range(args.rounds):
                            for name in (list(arms) if round_no % 2 == 0 else list(arms)[::-1]):
                                stem = args.out_dir / f"{model.stem}.{name}{round_no + 1}"
                                stems = {key: Path(f"{stem}.{ext}") for key, ext in (("trace", "fd3.bin"), ("select", "fd4.bin"), ("stderr", "stderr.txt"), ("stdout", "stdout.bin"))}
                                row = one_call(arms[name], model, args, stems, log, since, tuple(engine_args.get(name, ())))
                                row.update({"arm": name, "round": round_no + 1, "model": model.name, "trace": stems["trace"].name})
                                try:
                                    row["read"] = read_trace(stems["trace"].read_bytes(), packs[name], layers)
                                except ValueError as bad:
                                    raise three_arms.Stop(f"the trace of {name} on {model.name} cannot be read: {bad}", model=model.name) from None
                                readings[model.name][name].append(row["read"])
                                rows.write(json.dumps(three_arms.clean(row, *redact)) + "\n")
                                print(f"   {name} round {round_no + 1}: exit {row['returncode']}, {row['wall_s']} s; {row['read']['decode_steps']} decode steps of "
                                      f"{row['read']['records_per_step']} kernels, {row['read']['step_us']['mean']:.0f} us a step, embedding to the last kernel (profiled)",
                                      flush=True)
            except three_arms.Stop as stop:
                summary["stopped"] = str(stop)
                print(f"\nSTOPPED: {stop}", flush=True)
            while time.time() < since:
                time.sleep(0.1)
        summary["kernel_log"] = log.close(since, time.time(), args.out_dir / "kernel_log.txt")
    summary["utc_end"] = _utc_now()
    summary["gpu_end"] = {"source": gpu_telemetry.source(), "reading": gpu_telemetry.sample()}
    summary["provenance"] = provenance
    for model_name, model in summary["models"].items():
        # what was read before a stop stands in the summary and in the report; an engine without a call is not in them
        model["engines"] = {name: combine(found) for name, found in readings[model_name].items() if found}
        report.append(f"\n== {model['file']}")
        for name, e in model["engines"].items():
            report.append(f"    {name}: {e['step_us']['mean']:.0f} us a decode step, embedding to the last kernel (profiled; by call {e['step_us_by_call']}); "
                          f"{e['records_per_step']} kernels a step, {e['decode_steps']} steps read in {e['calls']} call(s)"
                          + (f"; with {' '.join(setting['engine_args'][name])}" if name in setting["engine_args"] else ""))
        for name, e in model["engines"].items():
            report += table(f"    {name}, by stage", e["stage_us"], e["stage_share_pct"])
        for name, e in model["engines"].items():
            report += table(f"    {name}, by kernel", e["kernel_us"], e["kernel_share_pct"], e["launches_per_step"])
    text = "\n".join(report) + "\n"
    (args.out_dir / "profile.txt").write_text(text, encoding="utf-8")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(text)
    print(f"written {args.out_dir.name}" + (f"; stopped: {summary['stopped']}" if summary["stopped"] else ""), flush=True)
    return 0 if summary["stopped"] is None else STOPPED


if __name__ == "__main__":
    raise SystemExit(main())
