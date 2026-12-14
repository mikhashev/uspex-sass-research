#!/usr/bin/env python3
"""One call of an engine per model outside the bench, on a fixed prompt, token ids printed.

Written for the first calls on a build that has never been compared with anything: what the
engine answers to a fixed question, its token ids, and the prompt's. The same call on other
engines gives their token ids for the comparison with this one's. Every call gets a reading of
the GPU before and after it. Nothing is judged here; the records are for reading.

The output folder gets, per model, the text the engine printed and its stderr with the paths
taken out, `calls.jsonl` with the token ids, and `summary.json`. Paths are not written into the
records: the engine is named by its file name and its sha256, a model by its file name.

With `--bench-pp N` the call is made on the engine's synthesized prompt of N tokens instead,
which is the parity call of the registration of the end-to-end check: its raw output can then be
read before the registered run, without waiting for it.

Usage: sanity.py --engine <asm-llm-gpu> --models <dir> --out-dir <dir>
                 [--prompt "What is the capital of France?" | --bench-pp 512] [-n 48] [--seed 42]
                 [--gpu 0] [--names a.gguf,b.gguf] [--timeout 600]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import gpu_telemetry  # noqa: E402
from stage_c_common import _utc_now, open_run_log, stage_provenance  # noqa: E402
from shakedown import sha256_of, without_paths  # noqa: E402

IDS = re.compile(r"(Prompt token IDs|Gen token IDs): ([0-9 ]*)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--prompt", default="What is the capital of France?")
    p.add_argument("--bench-pp", type=int, default=0, help="in place of the prompt: the engine's synthesized prompt of this many tokens")
    p.add_argument("-n", "--tokens-to-generate", type=int, default=48, help="the engine's -n")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--names", default="", help="model files to run, comma-separated; default: every .gguf of the folder, smallest first")
    p.add_argument("--timeout", type=float, default=600.0)
    return p.parse_args(argv)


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
    redact = [engine, args.models.resolve(), args.out_dir.resolve()]
    recorded_argv = [without_paths(a, *redact) for a in raw_argv]
    provenance = dict(stage_provenance())
    folder = engine.parent.parent  # 00-engine of a checkout
    for name, git_args in (("engine_checkout_head", ["rev-parse", "HEAD"]), ("engine_checkout_status", ["status", "--porcelain"])):
        res = subprocess.run(["git", "-C", str(folder), *git_args], capture_output=True, text=True)
        provenance[name] = res.stdout.strip() if res.returncode == 0 else "not a git checkout"
    provenance["engine"] = {"file": engine.name, "sha256": sha256_of(engine), "bytes": engine.stat().st_size}
    gpu = gpu_telemetry.require()
    prompt = ["--bench-pp", str(args.bench_pp)] if args.bench_pp else ["-p", args.prompt]
    setting = ["--gpu", str(args.gpu), "--tokens", "--seed", str(args.seed), *prompt, "-n", str(args.tokens_to_generate)]

    args.out_dir.mkdir(parents=True)
    with open_run_log(args.out_dir, recorded_argv, utc_start, provenance):
        print(json.dumps({"purpose": "one call per model outside the bench, on a fixed prompt or on the synthesized prompt of the bench: the text and the token ids",
                          "gpu": gpu, "engine": provenance["engine"], "engine_checkout_head": provenance["engine_checkout_head"],
                          "setting": setting, "models": [m.name for m in models]}, indent=1))
        summary = {"stage": "e2e_sanity", "utc_start": utc_start, "engine": provenance["engine"],
                   "engine_checkout_head": provenance["engine_checkout_head"], "engine_checkout_clean": provenance["engine_checkout_status"] == "",
                   "setting": {"gpu": args.gpu, "prompt": None if args.bench_pp else args.prompt, "bench_pp": args.bench_pp or None,
                               "n": args.tokens_to_generate, "seed": args.seed}, "models": {}}
        with (args.out_dir / "calls.jsonl").open("w", encoding="utf-8") as rows:
            for model in models:
                before = gpu_telemetry.sample()
                start = time.monotonic()
                # the decoded pieces of a synthesized prompt need not be well-formed UTF-8; nothing is to stop on that
                proc = subprocess.run([str(engine), "-m", str(model), *setting], capture_output=True, timeout=args.timeout)
                wall = time.monotonic() - start
                after = gpu_telemetry.sample()
                stderr = without_paths(proc.stderr.decode("utf-8", "replace"), *redact, model)
                # on the synthesized prompt the stdout is not a text to keep (it is whatever the tokens decode to):
                # its hash and its length are kept instead
                text = None if args.bench_pp else proc.stdout.decode("utf-8", "replace")
                if not args.bench_pp:
                    (args.out_dir / f"{model.stem}.stdout.txt").write_text(text, encoding="utf-8")
                (args.out_dir / f"{model.stem}.stderr.txt").write_text(stderr, encoding="utf-8")
                stdout = {"sha256": hashlib.sha256(proc.stdout).hexdigest(), "bytes": len(proc.stdout)}
                # one record per generation: "Gen token IDs: 1 2 3"
                ids: dict[str, list[list[int]]] = {}
                for label, found in IDS.findall(stderr):
                    ids.setdefault(label, []).append([int(t) for t in found.split()])
                row = {"model": model.name, "file_bytes": model.stat().st_size, "file_sha256": sha256_of(model),
                       "returncode": proc.returncode, "wall_s": round(wall, 3), "text": text, "stdout": stdout, "token_ids": ids,
                       "telemetry": {"before": before, "after": after}}
                rows.write(json.dumps(row) + "\n")
                rows.flush()
                gen = ids.get("Gen token IDs", [[]])[0]
                summary["models"][model.name] = {"file": model.name, "bytes": row["file_bytes"], "sha256": row["file_sha256"],
                                                 "returncode": proc.returncode, "wall_s": row["wall_s"], "text": text, "stdout": stdout,
                                                 "generated": len(gen), "sha256_of_generated_ids": hashlib.sha256(json.dumps(gen).encode()).hexdigest(),
                                                 "prompt_tokens": len(ids.get("Prompt token IDs", [[]])[0])}
                print(f"\n== {model.name}: exit {proc.returncode}, {row['wall_s']} s", flush=True)
                print(f"text: {text!r}" if text is not None else f"stdout: {stdout['bytes']} bytes, sha256 {stdout['sha256'][:16]}", flush=True)
                print(f"tokens: {len(gen)} generated; {summary['models'][model.name]['prompt_tokens']} in the prompt", flush=True)
    summary["utc_end"] = _utc_now()
    summary["gpu_end"] = {"source": gpu_telemetry.source(), "reading": gpu_telemetry.sample()}
    summary["provenance"] = provenance
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"\nwritten {args.out_dir.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
