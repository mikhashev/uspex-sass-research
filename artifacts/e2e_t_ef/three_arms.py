#!/usr/bin/env python3
"""Three or four engines on the engine's own bench: the stock engine, `A`, and the engines
compared with it (`B`: the kernels of the candidate; `C`: the rule of the search in the
dispatcher; `D`: both).

DRAFT, written before the registration of the end-to-end check: nothing in it is fixed until
the registration says so. Per model, in this order:

  parity   one call of every engine outside the bench, on the synthesized prompt of the bench
           (`--bench-pp`) or on a fixed prompt, token ids printed (`--tokens`), the stock
           engine's `A` taken as the reference. B against A (and D against C with a fourth
           engine) must give the same ids: same kernels by bytes or same dispatcher. C against A
           (and D against B) is recorded, not held: the rule moves shapes from the four-warp
           kernel to the one-warp kernel, which sums in another order;
  timed    one warm-up call of the stock engine, then blocks of one call per engine. The order
           inside a block turns through orders in which every engine stands once in each place
           and every pair of neighbours occurs as often as every other, since one call heats the
           card for the next: all six permutations with three engines, and ABDC, BCAD, CDBA,
           DACB with four; every call is one run of the engine's bench (`--bench-pp`,
           `--bench-tg`);
  summary  per engine the median, the least and the greatest of prefill and of decode time;
           per block the difference of each other engine against the stock engine, in percent
           of the stock engine; every call is kept in calls.jsonl, failed ones too.

Every call gets a reading of the GPU before and after it. What the engine prints is taken
from its perf block on stderr: prefill and decode, tokens, milliseconds and tokens per second.

Usage: three_arms.py --arm A=<asm-llm-gpu> --arm B=<asm-llm-gpu> --arm C=<asm-llm-gpu>
                     [--arm D=<asm-llm-gpu>] [--parity-prompt "..."]
                     --models <dir> --out-dir <dir> [--names a.gguf,b.gguf] [--blocks 12]
                     [--bench-pp 512] [--bench-tg 128] [--parity-tokens 128] [--gpu 0]
                     [--timeout 600]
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
from collections import Counter
from pathlib import Path

from shakedown import PERF, spread, without_paths

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import gpu_telemetry  # noqa: E402
from stage_c_common import _utc_now, open_run_log, stage_provenance  # noqa: E402

NAMES = ("A", "B", "C", "D")
# Orders balanced for what stands next to what, since one call heats the card for the next:
# every engine once in each place of an order, and every ordered pair of neighbours as often
# as every other. With four engines a Williams square; with three, all six permutations (no
# design of three orders is balanced).
ORDERS = {3: (("A", "B", "C"), ("B", "C", "A"), ("C", "A", "B"), ("A", "C", "B"), ("B", "A", "C"), ("C", "B", "A")),
          4: (("A", "B", "D", "C"), ("B", "C", "A", "D"), ("C", "D", "B", "A"), ("D", "A", "C", "B"))}
# What the parity calls are held to, and only recorded for. An engine whose kernels are the
# stock engine's by bytes and whose dispatcher is the same must give the stock engine's tokens;
# an engine that moves shapes from the four-warp kernel to the one-warp kernel sums in another
# order, and there the length of the common prefix is recorded.
STRICT = {3: (("B", "A"),), 4: (("B", "A"), ("D", "C"))}
RECORDED = {3: (("C", "A"),), 4: (("C", "A"), ("D", "B"))}


def balanced(orders) -> bool:
    names = sorted(orders[0])
    places = all(sorted(order) == names for order in orders) and all(len({order[i] for order in orders}) == len(names) for i in range(len(names)))
    pairs = Counter(a + b for order in orders for a, b in zip(order, order[1:]))
    return places and len(pairs) == len(names) * (len(names) - 1) and len(set(pairs.values())) == 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arm", action="append", required=True, metavar="NAME=BINARY", help="A=..., B=..., C=..., and D=... if there is a fourth")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--names", default="", help="model files to run, comma-separated; default: every .gguf of the folder, smallest first")
    p.add_argument("--blocks", type=int, default=12, help="blocks of one call per engine per model; a multiple of the number of orders (six with three engines, four with a fourth)")
    p.add_argument("--bench-pp", type=int, default=512)
    p.add_argument("--bench-tg", type=int, default=128)
    p.add_argument("--parity-tokens", type=int, default=128, help="tokens asked of every engine outside the bench")
    p.add_argument("--parity-seed", type=int, default=42, help="the seed passed with --tokens")
    p.add_argument("--parity-prompt", default="", help="a fixed prompt for the parity calls, in place of the synthesized prompt of the bench")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--timeout", type=float, default=600.0)
    return p.parse_args(argv)


def arms_of(values: list[str]) -> dict[str, Path]:
    """Three or four engines, by arm: A, B and C, with D if there is a fourth."""
    out: dict[str, Path] = {}
    for value in values:
        name, _, path = value.partition("=")
        if name not in NAMES or not path or name in out:
            raise ValueError(f"--arm takes NAME=BINARY with NAME one of {NAMES}, once each; got {value!r}")
        out[name] = Path(path)
    if len(out) not in ORDERS or tuple(sorted(out)) != NAMES[:len(out)]:
        raise ValueError("the engines are A, B and C, with D if there is a fourth; A is the stock engine")
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def run(engine: Path, arguments: list[str], timeout: float) -> dict:
    """One call of an engine, with the GPU read before and after; stdout and stderr kept."""
    before = gpu_telemetry.sample()
    start = time.monotonic()
    proc = subprocess.run([str(engine), *arguments], capture_output=True, text=True, timeout=timeout)
    wall = time.monotonic() - start
    after = gpu_telemetry.sample()
    return {"returncode": proc.returncode, "wall_s": round(wall, 3), "stdout": proc.stdout, "stderr": proc.stderr,
            "telemetry": {"before": before, "after": after}}


def token_ids(stdout: str) -> list[int]:
    """The token ids of a call with `--tokens`: every integer on stdout."""
    return [int(t) for t in re.findall(r"-?\d+", stdout)]


def difference(a: list[int], b: list[int]) -> dict:
    """How two token sequences differ: the first position at which they do, and how many tokens the first has more than the second."""
    first = None
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            first = i
            break
    return {"first_difference": first, "tokens_more": len(a) - len(b)}


def clean(record: dict, *paths: Path) -> dict:
    """A record with the paths taken out, as the shakedown keeps them."""
    return json.loads(without_paths(json.dumps(record), *paths))


def engines_record(arms: dict[str, Path]) -> dict:
    """Per arm: the file, its size and hash, and the head and the state of the checkout it was built in."""
    out = {}
    for name, engine in arms.items():
        engine = engine.resolve()
        if not engine.is_file():
            raise FileNotFoundError(str(engine))
        folder = engine.parent.parent  # 00-engine of a checkout
        record = {"file": engine.name, "sha256": sha256_of(engine), "bytes": engine.stat().st_size}
        for key, git_args in (("checkout_head", ["rev-parse", "HEAD"]), ("checkout_status", ["status", "--porcelain"])):
            res = subprocess.run(["git", "-C", str(folder), *git_args], capture_output=True, text=True)
            record[key] = res.stdout.strip() if res.returncode == 0 else "not a git checkout"
        out[name] = record
    return out


def parity(arms: dict[str, Path], model: Path, args: argparse.Namespace, redact: list[Path], rows) -> dict:
    """One call of every engine outside the bench: every engine against the stock engine's tokens, and the criteria on top."""
    prompt = ["-p", args.parity_prompt] if args.parity_prompt else ["--bench-pp", str(args.bench_pp)]
    setting = ["-m", str(model), "--gpu", str(args.gpu), *prompt, "--tokens", "--seed", str(args.parity_seed), "-n", str(args.parity_tokens)]
    tokens, exits, out = {}, {}, {}
    for name in arms:
        row = clean(run(arms[name], setting, args.timeout), *redact)
        ids = token_ids(row.pop("stdout"))
        row.pop("stderr")
        rows.write(json.dumps({"kind": "parity", "model": model.name, "arm": name, "setting": without_paths(" ".join(setting), *redact),
                               "token_ids": ids, **row}) + "\n")
        rows.flush()
        tokens[name], exits[name] = ids, row["returncode"]
        print(f"parity {name}: exit {row['returncode']}, {len(ids)} tokens", flush=True)
    for name in arms:
        same = tokens[name] == tokens["A"]
        out[name] = {"tokens": len(tokens[name]), "sha256_of_ids": hashlib.sha256(json.dumps(tokens[name]).encode()).hexdigest(),
                     "equal_to_A": same, **difference(tokens[name], tokens["A"])}
        if not same:
            d = out[name]
            how = f"first difference at token {d['first_difference']}" if d["first_difference"] is not None else \
                f"the common part is equal and {abs(d['tokens_more'])} tokens {'more' if d['tokens_more'] > 0 else 'fewer'} than A"
            print(f"parity {name}: DIFFERENT from A: {how}", flush=True)
    criteria = {}
    for kind, pairs in (("strict", STRICT[len(arms)]), ("recorded", RECORDED[len(arms)])):
        criteria[kind] = []
        for arm, against in pairs:
            equal = exits[arm] == 0 and exits[against] == 0 and tokens[arm] == tokens[against]
            criteria[kind].append({"arm": arm, "against": against, "equal": equal, **difference(tokens[arm], tokens[against])})
    criteria["strict_hold"] = all(c["equal"] for c in criteria["strict"])
    print(f"parity criteria: strict {[(c['arm'], c['against'], c['equal']) for c in criteria['strict']]}, hold: {criteria['strict_hold']}; "
          f"recorded {[(c['arm'], c['against'], c['first_difference']) for c in criteria['recorded']]}", flush=True)
    return {"against_A": out, "criteria": criteria}


def timed(arms: dict[str, Path], model: Path, args: argparse.Namespace, redact: list[Path], rows) -> list[dict]:
    """One warm-up call of the stock engine, then the blocks of one call per engine; every call kept."""
    setting = ["-m", str(model), "--gpu", str(args.gpu), "--bench-pp", str(args.bench_pp), "--bench-tg", str(args.bench_tg)]
    orders, blocks = ORDERS[len(arms)], []

    def call_of(name: str) -> dict:
        row = clean(run(arms[name], setting, args.timeout), *redact)
        row.pop("stdout")
        perf = PERF.search(row.pop("stderr"))
        row["perf"] = None if perf is None else {"prefill_tokens": int(perf[1]), "prefill_ms": float(perf[2]), "prefill_tps": float(perf[3]),
                                                 "decode_tokens": int(perf[4]), "decode_ms": float(perf[5]), "decode_tps": float(perf[6])}
        return row

    # The first call after the load is slower than the rest: one call of the stock engine before the first block, kept and in no table.
    warm = call_of("A")
    rows.write(json.dumps({"kind": "warmup", "model": model.name, "arm": "A", **warm}) + "\n")
    rows.flush()
    print(f"warm-up A: exit {warm['returncode']}, wall {warm['wall_s']:7.3f} s, {warm['perf']}", flush=True)
    for i in range(args.blocks):
        order = orders[i % len(orders)]
        block = {"block": i + 1, "order": list(order), "calls": {}}
        for name in order:
            row = block["calls"][name] = call_of(name)
            rows.write(json.dumps({"kind": "timed", "model": model.name, "block": i + 1, "arm": name, **row}) + "\n")
            rows.flush()
            print(f"block {i + 1:3} {''.join(order)} {name}: exit {row['returncode']}, wall {row['wall_s']:7.3f} s, {row['perf']}", flush=True)
        blocks.append(block)
    return blocks


def paired(blocks: list[dict], arm: str, field: str) -> dict | None:
    """Block by block: the other engine against the stock engine, in percent of the stock engine."""
    values = []
    for block in blocks:
        a, b = block["calls"]["A"].get("perf"), block["calls"][arm].get("perf")
        if a and b:
            values.append((b[field] - a[field]) / a[field] * 100)
    if not values:
        return None
    return {"base": "A", "median": statistics.median(values), "min": min(values), "max": max(values), "blocks": len(values),
            "faster_than_A": sum(v < 0 for v in values)}


def summarise(blocks: list[dict], names) -> dict:
    out = {}
    for name in names:
        ok = [b["calls"][name] for b in blocks if b["calls"][name]["returncode"] == 0 and b["calls"][name]["perf"]]
        out[name] = {"calls": len(blocks), "ok": len(ok)}
        for key in ("prefill_ms", "decode_ms", "decode_tps"):
            out[name][key] = spread([r["perf"][key] for r in ok]) if ok else None
        out[name]["wall_s"] = spread([r["wall_s"] for r in ok]) if ok else None
        if name != "A":
            for field in ("prefill_ms", "decode_ms"):
                out[name][f"against_A_{field}"] = paired(blocks, name, field)
    return out


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    utc_start = _utc_now()
    if args.out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.out_dir}")
    arms = {name: path.resolve() for name, path in arms_of(args.arm).items()}
    orders = ORDERS[len(arms)]
    if not balanced(orders):
        raise ValueError("the orders are not balanced")
    if args.blocks % len(orders):
        raise ValueError(f"--blocks must be a multiple of {len(orders)} for the orders to balance; got {args.blocks}")
    models = sorted((args.models.resolve() / n for n in args.names.split(",") if n), key=lambda p: p.name) if args.names \
        else sorted(args.models.resolve().glob("*.gguf"), key=lambda p: (p.stat().st_size, p.name))
    missing = [str(m) for m in models if not m.is_file()]
    if missing:
        raise FileNotFoundError(" ".join(missing))
    recorded_argv = [without_paths(a, *arms.values(), args.models, args.out_dir) for a in raw_argv]
    provenance = dict(stage_provenance())
    provenance["engines"] = engines_record(arms)
    gpu = gpu_telemetry.require()
    redact = [*arms.values(), args.models.resolve(), args.out_dir.resolve()]

    args.out_dir.mkdir(parents=True)
    with open_run_log(args.out_dir, recorded_argv, utc_start, provenance):
        print(json.dumps({"purpose": f"{len(arms)} engines on the engine's bench: the stock engine and the engines compared with it", "orders": [list(o) for o in orders],
                          "draft": True, "gpu": gpu, "engines": provenance["engines"], "setting": {"gpu": args.gpu, "bench_pp": args.bench_pp, "bench_tg": args.bench_tg,
                          "parity_tokens": args.parity_tokens, "parity_seed": args.parity_seed, "parity_prompt": args.parity_prompt or None, "blocks": args.blocks}, "models": [m.name for m in models]}, indent=1))
        summary = {"stage": "e2e_arms_draft", "utc_start": utc_start, "engines": provenance["engines"],
                   "setting": {"gpu": args.gpu, "bench_pp": args.bench_pp, "bench_tg": args.bench_tg, "parity_tokens": args.parity_tokens, "parity_seed": args.parity_seed, "parity_prompt": args.parity_prompt or None, "blocks": args.blocks},
                   "orders": [list(o) for o in orders], "strict": [list(x) for x in STRICT[len(arms)]], "recorded": [list(x) for x in RECORDED[len(arms)]],
                   "models": {}}
        rows_path = args.out_dir / "calls.jsonl"
        with rows_path.open("w", encoding="utf-8") as rows:
            for model in models:
                print(f"\n== {model.name}, {model.stat().st_size / 1e9:.2f} GB, sha256 {sha256_of(model)[:16]}", flush=True)
                summary["models"][model.name] = {"file": model.name, "bytes": model.stat().st_size, "sha256": sha256_of(model)}
                summary["models"][model.name]["parity"] = parity(arms, model, args, redact, rows)
                summary["models"][model.name]["timed"] = summarise(timed(arms, model, args, redact, rows), list(arms))
    summary["utc_end"] = _utc_now()
    summary["gpu_end"] = {"source": gpu_telemetry.source(), "reading": gpu_telemetry.sample()}
    summary["provenance"] = provenance
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"\nwritten {args.out_dir.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
