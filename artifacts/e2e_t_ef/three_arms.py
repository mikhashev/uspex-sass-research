#!/usr/bin/env python3
"""Three or four engines on the engine's own bench: the stock engine, `A`, and the engines
compared with it (`B`: the kernels of the candidate; `C`: the rule of the search in the
dispatcher; `D`: both).

DRAFT, written before the registration of the end-to-end check: nothing in it is fixed until
the registration says so. Per model, in this order:

  parity   one call of every engine outside the bench, on the synthesized prompt of the bench
           (`--bench-pp`) or on a fixed prompt, token ids printed (`--tokens`) and read from the
           engine's stderr, under its `Gen token IDs` header and nowhere else; the stderr of each
           call is kept in the folder; the stock engine's `A` taken as the reference. B against A
           (and D against C with a fourth engine) must give the same ids: same kernels by bytes
           or same dispatcher. C against A (and D against B) is recorded, not held: the rule
           moves shapes from the four-warp kernel to the one-warp kernel, which sums in another
           order;
  timed    one warm-up call of the stock engine, then blocks of one call per engine. The order
           inside a block turns through orders in which every engine stands once in each place
           and every pair of neighbours occurs as often as every other, since one call heats the
           card for the next: all six permutations with three engines, and ABDC, BCAD, CDBA,
           DACB with four; every call is one run of the engine's bench (`--bench-pp`,
           `--bench-tg`);
  summary  per engine the median, the least and the greatest of prefill and of decode time;
           per block the difference of each other engine against the stock engine, in percent
           of the stock engine; every call is kept in calls.jsonl.

The run stops, and says why in `summary.json` and with the exit code 3, on: a call that exits
with anything but 0, prints no perf block or does not end in time; a strict parity pair that
does not hold; a line with Xid in the kernel log since the start of the run. The kernel log is
followed from two seconds before the first call and, after every call, read from the journal
itself; it is kept in `kernel_log.txt` without the journal's prefix, the times in UTC. A call
is never dropped for its value.

Every call gets a reading of the GPU before and after it. What the engine prints is taken
from its perf block on stderr: prefill and decode, tokens, milliseconds and tokens per second.

With `--require-clean` the run is refused, before its folder exists, unless the tree of this
repository is clean, the registration reads FROZEN at the commit, the checkout of every engine
is a clean one (CHECKLIST.md, rules 1 and 2), and the sha256 of every engine's binary and of the
kernel pack next to it begins as the table of the registration says: a build of another hash is
not the registration. The provenance holds the commit, the state of the tree and the hashes of
the drivers as they were at the start. The models run smallest first, in whatever order they
are named.

Usage: three_arms.py --arm A=<asm-llm-gpu> --arm B=<asm-llm-gpu> --arm C=<asm-llm-gpu>
                     [--arm D=<asm-llm-gpu>] [--parity-prompt "..."] [--require-clean]
                     --models <dir> --out-dir <dir> [--names a.gguf,b.gguf] [--blocks 12]
                     [--bench-pp 512] [--bench-tg 512] [--parity-tokens 128] [--gpu 0]
                     [--timeout 600]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import socket
import statistics
import subprocess
import sys
import tempfile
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
# What the parity calls are held to, and only recorded for. An engine whose kernels give the
# stock engine's bits and whose dispatcher is the same must give the stock engine's tokens; an
# engine that moves shapes from the four-warp kernel to the one-warp kernel sums in another
# order, and there the length of the common prefix is recorded.
STRICT = {3: (("B", "A"),), 4: (("B", "A"), ("D", "C"))}
RECORDED = {3: (("C", "A"),), 4: (("C", "A"), ("D", "B"))}
STOPPED = 3
PREREG = "PREREG_E2E_T_EF.md"
# A row of the table of the arms in the registration: the arm, then how the sha256 of its
# binary and of its kernel pack begin.
ARM_ROW = re.compile(r"^\|\s*([A-Z])\s*\|[^|\n]*\|[^|\n]*\|\s*`([0-9a-f]+)\u2026`\s*\|\s*`([0-9a-f]+)\u2026`\s*\|", re.M)


class Stop(Exception):
    """The run stops here; the reason goes into the summary, and whatever was found so far with it."""

    def __init__(self, reason: str, **found):
        super().__init__(reason)
        self.found = found


def prereg_status(commit: str) -> str:
    """The status word of the registration as the commit has it: FROZEN, DRAFT or MISSING."""
    res = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{commit}:{PREREG}"], capture_output=True, text=True, check=False)
    for line in res.stdout.splitlines() if res.returncode == 0 else []:
        if line.startswith("**Status:**"):
            return line.split("**Status:**", 1)[1].strip().split()[0].strip(",").upper()
    return "MISSING"


def registered_engines(commit: str) -> dict[str, tuple[str, str]]:
    """Arm -> how the sha256 of its binary and of its kernel pack begin, from the table of the arms as the registration at the commit has it; empty when there is none."""
    res = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{commit}:{PREREG}"], capture_output=True, text=True, check=False)
    return {m[1]: (m[2], m[3]) for m in ARM_ROW.finditer(res.stdout)} if res.returncode == 0 else {}


def utc(stamp: float) -> str:
    return datetime.datetime.fromtimestamp(stamp, datetime.timezone.utc).strftime("%H:%M:%S") + f".{int(round((stamp % 1) * 1000)):03d}"


class KernelLog:
    """The kernel log, followed from before the first call and, after every call, read from the journal itself."""

    LINE = re.compile(r"^(\d+\.\d+)\s+\S+\s+kernel:\s+(.*)$")

    def __init__(self, folder: Path):
        self.handle = (folder / "journal_follow.log").open("w", encoding="utf-8")
        self.process = subprocess.Popen(["journalctl", "-kf", "--no-pager", "-o", "short-unix"], stdout=self.handle, stderr=subprocess.STDOUT)
        time.sleep(2.0)
        if self.process.poll() is not None:
            raise RuntimeError("the kernel log cannot be followed on this host, and the run stops on Xid lines: no run")

    def read(self, since: float) -> tuple[list[tuple[float, str]], list[str]]:
        """(time, message) of the kernel lines since `since`, asked of the journal itself so that nothing waits in a buffer; and the lines not understood."""
        text = subprocess.run(["journalctl", "-k", "--no-pager", "-o", "short-unix", "--since", f"@{int(since)}"], capture_output=True, text=True, check=True).stdout
        lines, other = [], []
        for line in text.splitlines():
            m = self.LINE.match(line)
            if m and float(m[1]) >= since:
                lines.append((float(m[1]), m[2]))
            elif line.strip() and not line.startswith("--"):
                other.append(line.replace(socket.gethostname(), "<host>"))
        return lines, other

    def close(self, since: float, end: float, out: Path) -> dict:
        self.process.terminate()
        self.process.wait(timeout=10)
        self.handle.close()
        lines, other = self.read(since)
        xid = sum("Xid" in message for _, message in lines)
        head = [f"# The kernel log from {utc(since)} to {utc(end)} on this day, the journal's prefix removed, the times in UTC.",
                f"# {len(lines)} lines; with Xid in them: {xid}; lines not understood: {len(other)}", ""]
        out.write_text("\n".join(head + [f"{utc(t)} {m}" for t, m in lines] + (["# not understood:"] + other if other else [])) + "\n", encoding="utf-8")
        return {"lines": len(lines), "xid": xid, "not_understood": len(other)}


def guard(log: KernelLog, since: float) -> None:
    """A line with Xid since the start of the run stops it."""
    lines, _ = log.read(since)
    with_xid = [message for _, message in lines if "Xid" in message]
    if with_xid:
        raise Stop(f"Xid in the kernel log: {with_xid[0][:200]}")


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
    p.add_argument("--bench-tg", type=int, default=512)
    p.add_argument("--parity-tokens", type=int, default=128, help="tokens asked of every engine outside the bench")
    p.add_argument("--parity-seed", type=int, default=42, help="the seed passed with --tokens")
    p.add_argument("--parity-prompt", default="", help="a fixed prompt for the parity calls, in place of the synthesized prompt of the bench")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--require-clean", action="store_true", help="refuse unless this tree is clean, the registration is FROZEN and every engine's checkout is clean")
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


def run(engine: Path, arguments: list[str], timeout: float, log: KernelLog, since: float) -> dict:
    """One call of an engine, with the GPU read before and after it; stdout and stderr kept. A call that does not end in time stops the run."""
    before = gpu_telemetry.sample()
    start = time.monotonic()
    try:
        # what the engine prints as text need not be well-formed UTF-8 (the decoded pieces of a synthesized prompt), so nothing stops on it
        proc = subprocess.run([str(engine), *arguments], capture_output=True, text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            guard(log, since)
        except Stop as stop:
            raise Stop(str(stop)) from None
        raise Stop(f"{engine.name} did not end in {timeout:g} s: {' '.join(arguments)}") from None
    wall = time.monotonic() - start
    after = gpu_telemetry.sample()
    guard(log, since)
    return {"returncode": proc.returncode, "wall_s": round(wall, 3), "stdout": proc.stdout, "stderr": proc.stderr,
            "telemetry": {"before": before, "after": after}}


# What the engine prints for a call with `--tokens`, on stderr, once the generation is over: the ids of the prompt
# under one header and those generated under another; stdout carries the decoded text only.
IDS = re.compile(r"^(Prompt token IDs|Gen token IDs): ([0-9 ]*)", re.M)


def token_ids(stderr: str) -> dict[str, list[int]]:
    """The token ids a call with `--tokens` printed on stderr, by the header they stand under; a header that is not there is not a key."""
    found: dict[str, list[int]] = {}
    for header, digits in IDS.findall(stderr):
        found.setdefault(header, []).extend(int(t) for t in digits.split())
    return found


def criteria_of(tokens: dict[str, list[int]]) -> dict:
    """The strict and the recorded pairs on the generated ids of the engines, and whether every strict pair holds."""
    criteria = {}
    for kind, pairs in (("strict", STRICT[len(tokens)]), ("recorded", RECORDED[len(tokens)])):
        criteria[kind] = [{"arm": arm, "against": against, "equal": tokens[arm] == tokens[against], **difference(tokens[arm], tokens[against])}
                          for arm, against in pairs]
    criteria["strict_hold"] = all(c["equal"] for c in criteria["strict"])
    return criteria


def difference(a: list[int], b: list[int]) -> dict:
    """How two token sequences differ: the first position at which they do, and how many tokens the first has more than the second."""
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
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
        pack = engine.with_name("kernels_sm86.o")     # the kernel pack the binary was linked from, in the folder of the build
        record["pack_sha256"] = sha256_of(pack) if pack.is_file() else None
        for key, git_args in (("checkout_head", ["rev-parse", "HEAD"]), ("checkout_status", ["status", "--porcelain"])):
            res = subprocess.run(["git", "-C", str(folder), *git_args], capture_output=True, text=True)
            record[key] = res.stdout.strip() if res.returncode == 0 else "not a git checkout"
        out[name] = record
    return out


def parity(arms: dict[str, Path], model: Path, args: argparse.Namespace, redact: list[Path], rows, log: KernelLog, since: float) -> dict:
    """One call of every engine outside the bench: every engine against the stock engine's tokens, and the criteria on top."""
    prompt = ["-p", args.parity_prompt] if args.parity_prompt else ["--bench-pp", str(args.bench_pp)]
    setting = ["-m", str(model), "--gpu", str(args.gpu), *prompt, "--tokens", "--seed", str(args.parity_seed), "-n", str(args.parity_tokens)]
    tokens, out, stderr = {}, {}, {}
    for name in arms:
        row = clean(run(arms[name], setting, args.timeout, log, since), *redact)
        stderr[name] = row.pop("stderr")
        row.pop("stdout")
        # the engine's stderr as it came, the paths taken out: what went from the engine to this driver can be read after the fact
        (Path(rows.name).parent / f"parity_{name}_{model.stem}.stderr.txt").write_text(stderr[name], encoding="utf-8")
        printed = token_ids(stderr[name])
        ids = printed.get("Gen token IDs", [])
        rows.write(json.dumps({"kind": "parity", "model": model.name, "arm": name, "setting": without_paths(" ".join(setting), *redact),
                               "token_ids": ids, "prompt_ids": printed.get("Prompt token IDs", []), **row}) + "\n")
        rows.flush()
        tokens[name] = ids
        print(f"parity {name}: exit {row['returncode']}, {len(ids)} tokens, {len(printed.get('Prompt token IDs', []))} prompt tokens", flush=True)
        if row["returncode"] != 0:
            raise Stop(f"the parity call of {name} on {model.name} exited {row['returncode']}")
    for name in arms:
        same = tokens[name] == tokens["A"]
        out[name] = {"tokens": len(tokens[name]), "sha256_of_ids": hashlib.sha256(json.dumps(tokens[name]).encode()).hexdigest(),
                     "equal_to_A": same, **difference(tokens[name], tokens["A"])}
        if not same:
            d = out[name]
            how = f"first difference at token {d['first_difference']}" if d["first_difference"] is not None else \
                f"the common part is equal and {abs(d['tokens_more'])} tokens {'more' if d['tokens_more'] > 0 else 'fewer'} than A"
            print(f"parity {name}: DIFFERENT from A: {how}", flush=True)
    criteria = criteria_of(tokens)
    print(f"parity criteria: strict {[(c['arm'], c['against'], c['equal']) for c in criteria['strict']]}, hold: {criteria['strict_hold']}; "
          f"recorded {[(c['arm'], c['against'], c['first_difference']) for c in criteria['recorded']]}", flush=True)
    result = {"against_A": out, "criteria": criteria}
    if not tokens["A"]:
        first = next((name for name in arms if tokens[name]), None)
        raise Stop(f"the stock engine printed no `Gen token IDs` on stderr outside the bench on {model.name}: nothing to hold the others to"
                   f"{f'; {first} printed {len(tokens[first])}' if first else ''}; the last lines of its stderr: {stderr['A'].strip()[-300:]!r}",
                   model=model.name, parity=result)
    if not criteria["strict_hold"]:
        bad = "; ".join(f"{c['arm']} against {c['against']} " + (
            f"first differs at token {c['first_difference']}" if c["first_difference"] is not None else
            f"has the same ids up to the shorter end and {abs(c['tokens_more'])} token{'s' if abs(c['tokens_more']) != 1 else ''} "
            f"{'more' if c['tokens_more'] > 0 else 'fewer'}") for c in criteria["strict"] if not c["equal"])
        raise Stop(f"strict parity does not hold on {model.name}: {bad}", model=model.name, parity=result)
    return result


def timed(arms: dict[str, Path], model: Path, args: argparse.Namespace, redact: list[Path], rows, log: KernelLog, since: float) -> list[dict]:
    """One warm-up call of the stock engine, then the blocks of one call per engine; every call kept before anything is judged."""
    setting = ["-m", str(model), "--gpu", str(args.gpu), "--bench-pp", str(args.bench_pp), "--bench-tg", str(args.bench_tg)]
    orders, blocks = ORDERS[len(arms)], []

    def call_of(name: str, kind: str, block: int | None = None) -> dict:
        row = clean(run(arms[name], setting, args.timeout, log, since), *redact)
        row.pop("stdout")
        perf = PERF.search(row.pop("stderr"))
        row["perf"] = None if perf is None else {"prefill_tokens": int(perf[1]), "prefill_ms": float(perf[2]), "prefill_tps": float(perf[3]),
                                                 "decode_tokens": int(perf[4]), "decode_ms": float(perf[5]), "decode_tps": float(perf[6])}
        rows.write(json.dumps({"kind": kind, "model": model.name, "arm": name, **({"block": block} if block else {}), **row}) + "\n")
        rows.flush()
        print(f"{kind} {block or ''} {name}: exit {row['returncode']}, wall {row['wall_s']:7.3f} s, {row['perf']}", flush=True)
        if row["returncode"] != 0 or row["perf"] is None:
            where = f"the {kind} call of {name} on {model.name}" + (f" in block {block}" if block else "")
            raise Stop(f"{where} exited {row['returncode']}" + ("" if row["perf"] else " and printed no perf block"))
        return row

    # The first call after the load is slower than the rest: one call of the stock engine before the first block, kept and in no table.
    call_of("A", "warmup")
    for i in range(args.blocks):
        order = orders[i % len(orders)]
        block = {"block": i + 1, "order": list(order), "calls": {}}
        for name in order:
            block["calls"][name] = call_of(name, "timed", i + 1)
        blocks.append(block)
    return blocks


def paired(blocks: list[dict], arm: str, field: str) -> dict | None:
    """Block by block: the other engine against the stock engine, in percent of the stock engine."""
    values = [(b["calls"][arm]["perf"][field] - b["calls"]["A"]["perf"][field]) / b["calls"]["A"]["perf"][field] * 100 for b in blocks]
    if not values:
        return None
    return {"base": "A", "median": statistics.median(values), "min": min(values), "max": max(values), "blocks": len(values),
            "faster_than_A": sum(v < 0 for v in values)}


def summarise(blocks: list[dict], names) -> dict:
    out = {}
    for name in names:
        ok = [b["calls"][name]["perf"] for b in blocks if name in b["calls"]]
        out[name] = {"calls": len(ok)}
        for key in ("prefill_ms", "decode_ms", "decode_tps"):
            out[name][key] = spread([r[key] for r in ok]) if ok else None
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
    given = [args.models.resolve() / n for n in args.names.split(",") if n]
    models = sorted(given or args.models.resolve().glob("*.gguf"), key=lambda p: (p.stat().st_size, p.name))
    missing = [str(m) for m in models if not m.is_file()]
    if missing:
        raise FileNotFoundError(" ".join(missing))
    recorded_argv = [without_paths(a, *arms.values(), args.models, args.out_dir) for a in raw_argv]
    provenance = dict(stage_provenance())
    provenance["drivers_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(__file__).with_name("shakedown.py"))}
    provenance["engines"] = engines_record(arms)
    provenance["prereg_e2e"] = {"file": PREREG, "status": prereg_status(str(provenance["git_head"]))}
    provenance["prereg_e2e"]["engines"] = registered_engines(str(provenance["git_head"]))
    # The refusions come before the folder exists (CHECKLIST.md, "Run scripts"), and the snapshot of the tree is the one taken at the start.
    if args.require_clean:
        if provenance["git_dirty"]:
            raise RuntimeError("Refusing run: the working tree of this repository is not clean (--require-clean)")
        if provenance["prereg_e2e"]["status"] != "FROZEN":
            raise RuntimeError(f"Refusing run: {PREREG} reads {provenance['prereg_e2e']['status']} at {str(provenance['git_head'])[:12]}, not FROZEN (--require-clean)")
        unclean = [f"{name}: {record['checkout_status'][:80] or '?'}" for name, record in provenance["engines"].items() if record["checkout_status"] != ""]
        if unclean:
            raise RuntimeError("Refusing run: the checkout of an engine is not clean (--require-clean): " + "; ".join(unclean))
        table = provenance["prereg_e2e"]["engines"]
        if not table:
            raise RuntimeError(f"Refusing run: the table of the engines was not read in {PREREG} at {str(provenance['git_head'])[:12]} (--require-clean)")
        wrong = []
        for name, record in provenance["engines"].items():
            if name not in table:
                wrong.append(f"{name}: the registration's table has no row for it")
                continue
            binary, pack = table[name]
            if not record["sha256"].startswith(binary):
                wrong.append(f"{name}: the binary's sha256 begins {record['sha256'][:16]}, the table {binary}")
            if not (record["pack_sha256"] or "").startswith(pack):
                wrong.append(f"{name}: the kernel pack's sha256 begins {(record['pack_sha256'] or 'none')[:16]}, the table {pack}")
        if wrong:
            raise RuntimeError("Refusing run: an engine is not the one of the registration (--require-clean): " + "; ".join(wrong))
    gpu = gpu_telemetry.require()
    redact = [*arms.values(), args.models.resolve(), args.out_dir.resolve()]
    setting = {"gpu": args.gpu, "bench_pp": args.bench_pp, "bench_tg": args.bench_tg, "parity_tokens": args.parity_tokens,
               "parity_seed": args.parity_seed, "parity_prompt": args.parity_prompt or None, "blocks": args.blocks}

    args.out_dir.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:          # the journal's own output stays here: it carries the name of the host
        log = KernelLog(Path(tmp))
        since = time.time() + 1.0                       # the log has been followed from two seconds ago; nothing is called for another second
        summary = {"stage": "e2e_arms", "utc_start": utc_start, "engines": provenance["engines"], "setting": setting,
                   "orders": [list(o) for o in orders], "strict": [list(x) for x in STRICT[len(arms)]], "recorded": [list(x) for x in RECORDED[len(arms)]],
                   "models": {}, "stopped": None}
        with open_run_log(args.out_dir, recorded_argv, utc_start, provenance):
            print(json.dumps({"purpose": f"{len(arms)} engines on the engine's bench: the stock engine and the engines compared with it",
                              "orders": summary["orders"], "strict": summary["strict"], "recorded": summary["recorded"], "gpu": gpu,
                              "engines": provenance["engines"], "setting": setting, "models": [m.name for m in models]}, indent=1))
            try:
                with (args.out_dir / "calls.jsonl").open("w", encoding="utf-8") as rows:
                    for model in models:
                        print(f"\n== {model.name}, {model.stat().st_size / 1e9:.2f} GB, sha256 {sha256_of(model)[:16]}", flush=True)
                        found = summary["models"].setdefault(model.name, {"file": model.name, "bytes": model.stat().st_size, "sha256": sha256_of(model)})
                        found["parity"] = parity(arms, model, args, redact, rows, log, since)
                        found["timed"] = summarise(timed(arms, model, args, redact, rows, log, since), list(arms))
            except Stop as stop:
                summary["stopped"] = str(stop)
                if stop.found.get("model") in summary["models"]:
                    summary["models"][stop.found["model"]].update(stop.found.get("parity") or {})
                print(f"\nSTOPPED: {stop}", flush=True)
            while time.time() < since:
                time.sleep(0.1)
        summary["kernel_log"] = log.close(since, time.time(), args.out_dir / "kernel_log.txt")
    summary["utc_end"] = _utc_now()
    summary["gpu_end"] = {"source": gpu_telemetry.source(), "reading": gpu_telemetry.sample()}
    summary["provenance"] = provenance
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"\nwritten {args.out_dir.name}" + (f"; stopped: {summary['stopped']}" if summary["stopped"] else ""), flush=True)
    return 0 if summary["stopped"] is None else STOPPED


if __name__ == "__main__":
    raise SystemExit(main())
