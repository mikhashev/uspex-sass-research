#!/usr/bin/env python3
"""The pair mode of the harness on two kernel packs: the stock kernels and the candidate's.

For each harness binary: one run of `q81_bench --pair-bitwise`, its stdout and stderr kept as
they came, and a table of what it said: per shape and `add_res`, how many output words of the
four-warp and the one-warp kernel differ on the same input, and by how much the worst pair does.
With `--seed` and `--shape` the same again on other inputs and on other shapes: each seed and
each shape asked for is a run of its own, the two combined.

The two packs are two binaries and share no buffer, so they are compared with each other
through what they print: with a harness that writes a digest of each output into the record,
per case whether the four-warp output, and whether the one-warp output, has the same digest in
the stock pack and in the candidate's. The same digest is the same bits, bar a collision.

Nothing is judged here beyond what the harness itself counts as a failure (a touched canary)
and the digests.

Usage: pair_bitwise.py --stock <q81_bench> --candidate <q81_bench> --out-dir <dir> [--gpu 0]
                      [--seed N[,N...]] [--shape MxK[,MxK...]] [--timeout 600]

The exit code is 1 when a harness run exits with anything but 0, and 2 when a digest differs
between the packs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from stage_c_common import _utc_now, open_run_log, stage_provenance  # noqa: E402
from shakedown import sha256_of, without_paths  # noqa: E402

PACKS = ("stock", "candidate")
KERNELS = ("digest_4w", "digest_1w")
WORD = {"digest_4w": "four-warp", "digest_1w": "one-warp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stock", type=Path, required=True, help="q81_bench built with the stock kernels")
    p.add_argument("--candidate", type=Path, required=True, help="q81_bench built with the candidate's kernels")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", default="", help="seeds, comma-separated: one more run per pack for each, with --seed")
    p.add_argument("--shape", default="", help="shapes as MxK, comma-separated: one more run per pack for each, with --shape")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--timeout", type=float, default=600.0)
    return p.parse_args(argv)


def good_shape(m_k: str) -> bool:
    parts = m_k.split("x")
    return len(parts) == 2 and all(p.isdigit() and int(p) > 0 for p in parts)


def runs(seed: str, shape: str) -> list[tuple[str, list[str], str]]:
    """(tag, options, what they say) of every run: the twelve shapes with the harness's own seed, then each seed and each shape asked for, the two combined."""
    seeds = [None, *(int(s) for s in seed.split(",") if s)]
    shapes = [None, *(s.strip() for s in shape.split(",") if s.strip())]
    out = []
    for one in seeds:
        for m_k in shapes:
            options = ["--seed", str(one)] if one is not None else []
            said = f"seed {one}" if one is not None else "the seed of the harness"
            tag = f"seed{one}" if one is not None else ""
            if m_k is not None:
                options += ["--shape", *m_k.split("x")]
                said += f", the shape {m_k}"
                tag += "_" if tag else ""
                tag += m_k.replace("x", "_")
            out.append((tag or "table", options, said))
    return out


def records(folder: Path, stem: str) -> list:
    """What a run printed: its JSON lines, the rest as it came."""
    lines = (folder / f"{stem}.stdout.jsonl").read_text(encoding="utf-8").splitlines()
    return [(json.loads(line) if line.startswith("{") else line) for line in lines if line.strip()]


def pairs_of(rows: list) -> list[dict]:
    return [r for r in rows if isinstance(r, dict) and r.get("kind") == "pair_bitwise"]


def case(r: dict) -> tuple:
    return r["M"], r["K"], r["add_res"]


def cell(r: dict) -> str:
    return f"{r['diff_words']} of {r['words']}, {r['max_abs']:.3e}"


def table_for(stocks: list[dict], candidates: list[dict], failed: int, other: int) -> tuple[list[str], bool]:
    """The table of a run, and whether a digest differs between the two packs in it."""
    table = ["shape        add_res | stock: words that differ, greatest difference | the candidate: words that differ, greatest difference | canaries"]
    by_case = {case(r): r for r in candidates}
    same = {k: 0 for k in KERNELS}
    compared = 0
    for a in stocks:
        b = by_case.get(case(a))
        if b is None:
            table.append(f"{case(a)}: no record in the candidate")
            continue
        table.append(f"{a['M']:5}x{a['K']:<5} {a['add_res']:7} | {cell(a):40} | {cell(b):46} | {a['canary_ok']}, {b['canary_ok']}")
        if not all(k in a and k in b for k in KERNELS):
            continue
        compared += 1
        for k in KERNELS:
            same[k] += a[k] == b[k]
    table.append(f"exit codes not 0: {failed}; lines that are not pair records: {other}")
    if stocks:
        table.append(f"digests compared in {compared} of {len(stocks)} cases" + ("" if compared else ": a record with the digests in both packs is needed for a case"))
        for k in KERNELS if compared else ():
            table.append(f"digest of the {WORD[k]} output the same in the two packs: {same[k]} of {compared} cases")
            table += [f"   differs, {WORD[k]}: {case(r)} stock {r[k]}, the candidate {by_case[case(r)][k]}" for r in stocks if case(r) in by_case and r[k] != by_case[case(r)][k]]
    differs = any(same[k] != compared for k in same)
    return table, differs


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    plan = runs(args.seed, args.shape)
    bad = [m_k.strip() for m_k in args.shape.split(",") if m_k.strip() and not good_shape(m_k.strip())]
    if bad:
        raise ValueError("--shape takes MxK with M and K positive: " + ", ".join(bad))
    utc_start = _utc_now()
    if args.out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.out_dir}")
    binaries = {"stock": args.stock.resolve(), "candidate": args.candidate.resolve()}
    missing = [str(b) for b in binaries.values() if not b.is_file()]
    if missing:
        raise FileNotFoundError(" ".join(missing))
    redact = [*binaries.values(), args.out_dir.resolve()]
    recorded_argv = [without_paths(a, *redact) for a in raw_argv]
    provenance = dict(stage_provenance())
    provenance["harness"] = {name: {"file": b.name, "sha256": sha256_of(b), "bytes": b.stat().st_size} for name, b in binaries.items()}
    provenance["runs"] = [{"tag": tag, "options": options} for tag, options, _ in plan]

    args.out_dir.mkdir(parents=True)
    report, failed, digest_differs = [], 0, False
    with open_run_log(args.out_dir, recorded_argv, utc_start, provenance):
        print(json.dumps({"purpose": "the two plain Q4_K kernels on the same input, their outputs compared word for word, on two kernel packs; the packs compared by the digests of the outputs",
                          "harness": provenance["harness"], "runs": provenance["runs"]}, indent=1))
        for tag, options, said in plan:
            rows, other, run_failed = {}, 0, 0
            for name in PACKS:
                proc = subprocess.run([str(binaries[name]), "--gpu", str(args.gpu), "--pair-bitwise", *options], capture_output=True, text=True, timeout=args.timeout)
                stem = name if tag == "table" else f"{name}.{tag}"
                (args.out_dir / f"{stem}.stdout.jsonl").write_text(proc.stdout, encoding="utf-8")
                (args.out_dir / f"{stem}.stderr.txt").write_text(without_paths(proc.stderr, *redact), encoding="utf-8")
                rows[name] = records(args.out_dir, stem)
                failed += proc.returncode != 0
                run_failed += proc.returncode != 0
                other += sum(1 for r in rows[name] if not (isinstance(r, dict) and r.get("kind") == "pair_bitwise"))
                print(f"{stem}: exit {proc.returncode}, {len(rows[name])} lines, {said}", flush=True)
            lines, differs = table_for(pairs_of(rows["stock"]), pairs_of(rows["candidate"]), run_failed, other)
            digest_differs |= differs
            report += [f"== {tag}"] + lines + [""]
        text = "\n".join(report)
        (args.out_dir / "report.txt").write_text(text, encoding="utf-8")
        print(text)
    return 1 if failed else (2 if digest_differs else 0)


if __name__ == "__main__":
    raise SystemExit(main())
