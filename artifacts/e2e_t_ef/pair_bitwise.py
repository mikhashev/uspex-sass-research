#!/usr/bin/env python3
"""The pair mode of the harness on two kernel packs: the stock kernels and the candidate's.

For each harness binary: one run of `q81_bench --pair-bitwise`, its stdout and stderr kept as
they came, and a table of what it said: per shape and `add_res`, how many output words of the
four-warp and the one-warp kernel differ on the same input, and by how much the worst pair does.
Nothing is judged here beyond what the harness itself counts as a failure (a touched canary).

Usage: pair_bitwise.py --stock <q81_bench> --candidate <q81_bench> --out-dir <dir> [--gpu 0] [--timeout 600]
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stock", type=Path, required=True, help="q81_bench built with the stock kernels")
    p.add_argument("--candidate", type=Path, required=True, help="q81_bench built with the candidate's kernels")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--timeout", type=float, default=600.0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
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

    args.out_dir.mkdir(parents=True)
    rows, failed = {}, 0
    with open_run_log(args.out_dir, recorded_argv, utc_start, provenance):
        print(json.dumps({"purpose": "the two plain Q4_K kernels on the same input, their outputs compared word for word, on two kernel packs",
                          "harness": provenance["harness"]}, indent=1))
        for name in PACKS:
            proc = subprocess.run([str(binaries[name]), "--gpu", str(args.gpu), "--pair-bitwise"], capture_output=True, text=True, timeout=args.timeout)
            (args.out_dir / f"{name}.stdout.jsonl").write_text(proc.stdout, encoding="utf-8")
            (args.out_dir / f"{name}.stderr.txt").write_text(without_paths(proc.stderr, *redact), encoding="utf-8")
            rows[name] = [(json.loads(line) if line.startswith("{") else line) for line in proc.stdout.splitlines() if line.strip()]
            failed += proc.returncode != 0
            print(f"{name}: exit {proc.returncode}, {len(rows[name])} lines", flush=True)
    def pairs_of(name: str) -> list[dict]:
        return [r for r in rows[name] if isinstance(r, dict) and r.get("kind") == "pair_bitwise"]

    def cell(r: dict) -> str:
        return f"{r['diff_words']} of {r['words']}, {r['max_abs']:.3e}"

    table = ["shape        add_res | stock: words that differ, greatest difference | the candidate: words that differ, greatest difference | canaries"]
    for key in [(r["M"], r["K"], r["add_res"]) for r in pairs_of("stock")]:
        a = next((r for r in pairs_of("stock") if (r["M"], r["K"], r["add_res"]) == key), None)
        b = next((r for r in pairs_of("candidate") if (r["M"], r["K"], r["add_res"]) == key), None)
        if a is None or b is None:
            table.append(f"{key}: no record in {'the stock pack' if a is None else 'the candidate'}")
            continue
        table.append(f"{a['M']:5}x{a['K']:<5} {a['add_res']:7} | {cell(a):40} | {cell(b):46} | {a['canary_ok']}, {b['canary_ok']}")
    table.append(f"exit codes not 0: {failed}; lines that are not pair records: "
                 f"{sum(1 for n in PACKS for r in rows[n] if not (isinstance(r, dict) and r.get('kind') == 'pair_bitwise'))}")
    text = "\n".join(table) + "\n"
    (args.out_dir / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
