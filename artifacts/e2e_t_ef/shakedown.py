#!/usr/bin/env python3
"""One engine against itself, end to end: the noise of the engine's own tokens per second.

Before two engines are compared in the engine's bench, the same binary is run again and
again on the same models: what two runs of one binary differ by is the least a difference
between two engines has to be to mean anything. Every model gets one call of the engine
before its runs, which is recorded and enters nothing, and every call gets a reading of
the GPU before and after it. What the engine prints is taken from its perf block on
stderr: prefill and decode, tokens, milliseconds and tokens per second.

Usage: shakedown.py --engine <asm-llm-gpu> --models <dir> --out-dir <dir>
                    [--names a.gguf,b.gguf] [--runs 10] [--bench-pp 512] [--bench-tg 128]
                    [--gpu 0] [--timeout 600]

The output folder gets calls.jsonl, the stderr of the first call on every model,
summary.json and run.log. Paths are not written into the records: the engine is named by
its file name and its sha256, a model by its file name, size and sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import gpu_telemetry  # noqa: E402
from stage_c_common import _utc_now, open_run_log, stage_provenance  # noqa: E402

PERF = re.compile(r"Prefill:\s+(\d+)\s+tok in\s+([\d.]+)\s+ms \(([\d.]+)\s+tok/s\)\s*Decode:\s+(\d+)\s+tok in\s+([\d.]+)\s+ms \(([\d.]+)\s+tok/s\)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--names", default="", help="model files to run, comma-separated; default: every .gguf of the folder, smallest first")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--bench-pp", type=int, default=512)
    p.add_argument("--bench-tg", type=int, default=128)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--timeout", type=float, default=600.0)
    return p.parse_args(argv)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def call(engine: Path, model: Path, setting: list[str], timeout: float) -> dict:
    before = gpu_telemetry.sample()
    start = time.monotonic()
    proc = subprocess.run([str(engine), "-m", str(model), *setting], capture_output=True, text=True, timeout=timeout)
    wall = time.monotonic() - start
    after = gpu_telemetry.sample()
    perf = PERF.search(proc.stderr)
    return {
        "returncode": proc.returncode, "wall_s": round(wall, 3), "stdout_bytes": len(proc.stdout.encode()), "stderr": proc.stderr,
        "perf": None if perf is None else {"prefill_tokens": int(perf[1]), "prefill_ms": float(perf[2]), "prefill_tps": float(perf[3]),
                                           "decode_tokens": int(perf[4]), "decode_ms": float(perf[5]), "decode_tps": float(perf[6])},
        "telemetry": {"before": before, "after": after},
    }


def without_paths(text: str, *paths: Path) -> str:
    for path in sorted(paths, key=lambda p: -len(str(p))):
        text = text.replace(str(path), path.name if path.is_file() else "<" + path.name + ">")
    return text.replace(str(Path.home()), "~")


def spread(values: list[float]) -> dict:
    """Median, least and greatest; and between neighbours: the median and the greatest difference in percent of the pair's mean."""
    pairs = [abs(a - b) / ((a + b) / 2) * 100 for a, b in zip(values, values[1:])]
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "runs": len(values),
            "neighbours_pct": {"median": statistics.median(pairs) if pairs else None, "max": max(pairs) if pairs else None, "pairs": len(pairs)}}


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = _utc_now()
    if args.out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.out_dir}")
    engine = args.engine.resolve()
    models = sorted((args.models.resolve() / n for n in args.names.split(",") if n), key=lambda p: p.name) if args.names \
        else sorted(args.models.resolve().glob("*.gguf"), key=lambda p: (p.stat().st_size, p.name))
    missing = [str(m) for m in models if not m.is_file()]
    if missing or not engine.is_file():
        raise FileNotFoundError(" ".join([*missing, str(engine)]))
    setting = ["--gpu", str(args.gpu), "--bench-pp", str(args.bench_pp), "--bench-tg", str(args.bench_tg)]
    recorded_argv = [without_paths(a, args.engine, args.models, args.out_dir) for a in raw_argv]
    provenance = dict(stage_provenance())
    folder = engine.parent.parent  # 00-engine of a checkout
    for name, git_args in (("engine_checkout_head", ["rev-parse", "HEAD"]), ("engine_checkout_status", ["status", "--porcelain"])):
        res = subprocess.run(["git", "-C", str(folder), *git_args], capture_output=True, text=True)
        provenance[name] = res.stdout.strip() if res.returncode == 0 else "not a git checkout"
    provenance["engine"] = {"file": engine.name, "sha256": sha256_of(engine), "bytes": engine.stat().st_size}
    gpu = gpu_telemetry.require()

    args.out_dir.mkdir(parents=True)
    with open_run_log(args.out_dir, recorded_argv, utc_start, provenance):
        print(json.dumps({"purpose": "one engine against itself: the noise of its tokens per second", "gpu": gpu,
                          "engine": provenance["engine"], "engine_checkout_head": provenance["engine_checkout_head"],
                          "setting": setting, "runs": args.runs, "models": [m.name for m in models]}, indent=1))
        summary = {"stage": "e2e_shakedown", "utc_start": utc_start, "engine": provenance["engine"],
                   "engine_checkout_head": provenance["engine_checkout_head"], "engine_checkout_clean": provenance["engine_checkout_status"] == "",
                   "setting": {"gpu": args.gpu, "bench_pp": args.bench_pp, "bench_tg": args.bench_tg, "runs": args.runs}, "models": {}}
        rows_path = args.out_dir / "calls.jsonl"
        with rows_path.open("w", encoding="utf-8") as rows:
            for model in models:
                info = {"file": model.name, "bytes": model.stat().st_size, "sha256": sha256_of(model)}
                print(f"\n== {model.name}, {info['bytes'] / 1e9:.2f} GB, sha256 {info['sha256'][:16]}", flush=True)
                # One call of the engine before the block of runs; recorded, and in no table.
                warm = call(engine, model, setting, args.timeout)
                (args.out_dir / f"{model.stem}.first_call.log").write_text(without_paths(warm.pop("stderr"), engine, model), encoding="utf-8")
                rows.write(json.dumps({"kind": "warmup", "model": model.name, **warm}) + "\n")
                print(f"warm-up: exit {warm['returncode']}, {warm['wall_s']} s, {warm['perf']}", flush=True)
                runs = []
                for i in range(args.runs):
                    row = call(engine, model, setting, args.timeout)
                    row.pop("stderr")
                    rows.write(json.dumps({"kind": "timed", "model": model.name, "run": i + 1, **row}) + "\n")
                    rows.flush()
                    runs.append(row)
                    print(f"run {i + 1:2}: exit {row['returncode']}, wall {row['wall_s']:7.3f} s, {row['perf']}", flush=True)
                ok = [r for r in runs if r["returncode"] == 0 and r["perf"]]
                summary["models"][model.name] = {
                    **info, "calls": len(runs), "ok": len(ok),
                    "prefill_tps": spread([r["perf"]["prefill_tps"] for r in ok]) if ok else None,
                    "decode_tps": spread([r["perf"]["decode_tps"] for r in ok]) if ok else None,
                    "wall_s": spread([r["wall_s"] for r in ok]) if ok else None,
                    "prefill_tokens": sorted({r["perf"]["prefill_tokens"] for r in ok}), "decode_tokens": sorted({r["perf"]["decode_tokens"] for r in ok}),
                }
        summary["utc_end"] = _utc_now()
        summary["gpu_end"] = {"source": gpu_telemetry.source(), "reading": gpu_telemetry.sample()}
        summary["provenance"] = provenance
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

        print(f"\n{'model':26} {'ok':>5} {'prefill tok/s':>26} {'decode tok/s':>26} {'noise pp, tg':>16} {'wall s':>7}")
        for name, m in summary["models"].items():
            if m["prefill_tps"] is None:
                print(f"{name:26} {m['ok']:5} no perf block")
                continue
            pp, tg = m["prefill_tps"], m["decode_tps"]
            print(f"{name:26} {m['ok']:5} {pp['median']:8.1f} ({pp['min']:7.1f}..{pp['max']:7.1f}) {tg['median']:8.2f} ({tg['min']:6.2f}..{tg['max']:6.2f}) "
                  f"{pp['neighbours_pct']['median']:6.2f}, {tg['neighbours_pct']['median']:5.2f} {m['wall_s']['median']:7.2f}")
        print("\nneighbours: the difference between two runs of one engine next to each other, in percent of their mean; median, then the greatest")
        for name, m in summary["models"].items():
            if m["prefill_tps"] is None:
                continue
            pp, tg = m["prefill_tps"]["neighbours_pct"], m["decode_tps"]["neighbours_pct"]
            print(f"{name:26} prefill {pp['median']:.2f} %, {pp['max']:.2f} %   decode {tg['median']:.2f} %, {tg['max']:.2f} %")
    return 0 if all(m["ok"] == m["calls"] and m["prefill_tps"] for m in summary["models"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
