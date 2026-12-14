#!/usr/bin/env python3
"""The token ids of other engines against the stock engine's, call by call and model by model.

Reads the `summary.json` of folders written by `sanity.py`: the reference is the stock engine,
`A`; the others are named engines compared with it. For each model and engine: whether the
generated ids are the reference's, the first position at which they differ, and how many tokens
it has more than the reference. Calls that did not exit 0 count as not equal. On top of that the
criteria agreed on before the calls: pairs that must be equal token for token (`--strict`), and
pairs for which the length of the common prefix is only recorded (`--recorded`). Without
arguments the pairs are the ones of the arms of the end-to-end check: B against A, and D against
C, strict; C against A, and D against B, recorded. Where ids differ, the reason is not in these
records.

Usage: sanity_compare.py --reference <dir of A> --engine B=<dir> --engine C=<dir> [--engine D=<dir>]
                         [--strict B:A ...] [--recorded C:A ...] [--out <file>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(folder: Path) -> tuple[dict, list[dict]]:
    """The summary of a sanity folder and its calls."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return summary, rows


def difference(a: list[int], b: list[int]) -> dict:
    """How two token sequences differ: the first position at which they do, and how many tokens the first has more than the second."""
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return {"first_difference": first, "tokens_more": len(a) - len(b)}


def generated(rows: list[dict], model: str) -> tuple[int, list[int]]:
    """The exit code of the engine's call on a model and the ids it generated."""
    row = next(r for r in rows if r["model"] == model)
    return row["returncode"], row["token_ids"].get("Gen token IDs", [[]])[0]


def head(summary: dict) -> str:
    h = summary["engine_checkout_head"]
    return h[:7] if len(h) == 40 else h


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ref_summary, ref_rows = load(args.reference)
    engines = {"A": (args.reference.name, ref_summary, ref_rows)}
    for value in args.engine:
        name, _, folder = value.partition("=")
        engines[name] = (Path(folder).name, *load(Path(folder)))
    others = [name for name in engines if name != "A"]
    strict = args.strict or ["B:A"] + (["D:C"] if "D" in engines else [])
    recorded = args.recorded or ["C:A"] + (["D:B"] if "D" in engines else [])
    out = [f"reference: A = {args.reference.name}, engine {ref_summary['engine']['sha256'][:16]}, checkout {head(ref_summary)}, "
           f"prompt {ref_summary['setting']['prompt']!r}, -n {ref_summary['setting']['n']}, seed {ref_summary['setting']['seed']}"]
    all_equal = True
    for model in ref_summary["models"]:
        out.append(f"== {model}")
        ref_exit, ref_ids = generated(ref_rows, model)
        for name in others:
            folder, summary, rows = engines[name]
            if summary["setting"] != ref_summary["setting"]:
                out.append(f"   {name} ({folder}): the setting differs from the reference's ({summary['setting']}); not compared.")
                all_equal = False
                continue
            code, ids = generated(rows, model)
            same = code == 0 and ref_exit == 0 and ids == ref_ids
            d = difference(ids, ref_ids)
            how = "the same ids as A" if same else (f"exit {code}" if code != 0 else
                   f"DIFFERENT from A: first difference at token {d['first_difference']}, {d['tokens_more']:+d} tokens against A")
            out.append(f"   {name} ({folder}): engine {summary['engine']['sha256'][:12]}, checkout {head(summary)}: {len(ids)} tokens, {how}")
        for kind, pairs in (("strict", strict), ("recorded", recorded)):
            for pair in pairs:
                arm, _, against = pair.partition(":")
                if arm not in engines or against not in engines:
                    out.append(f"   {kind} {arm} against {against}: no such engine here.")
                    all_equal = False
                    continue
                (exit_a, ids_a), (exit_b, ids_b) = generated(engines[arm][2], model), generated(engines[against][2], model)
                d = difference(ids_a, ids_b)
                if kind == "strict":
                    equal = exit_a == 0 and exit_b == 0 and ids_a == ids_b
                    all_equal &= equal
                    out.append(f"   strict   {arm} == {against}: {'yes' if equal else 'NO'}"
                               + ("" if equal else f" (first difference at token {d['first_difference']}, {d['tokens_more']:+d} tokens)"))
                else:
                    common = d["first_difference"] if d["first_difference"] is not None else min(len(ids_a), len(ids_b))
                    out.append(f"   recorded {arm} against {against}: common prefix {common} tokens ({len(ids_a)} against {len(ids_b)}); exits {exit_a}, {exit_b}")
    out.append("every strict pair gives the same ids on every model: " + str(all_equal))
    text = "\n".join(out) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if all_equal else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reference", type=Path, required=True, help="the folder of the stock engine, A")
    p.add_argument("--engine", action="append", default=[], metavar="NAME=DIR", help="another engine: B=..., C=..., D=...")
    p.add_argument("--strict", action="append", default=[], metavar="ARM:AGAINST", help="a pair that must give the same ids")
    p.add_argument("--recorded", action="append", default=[], metavar="ARM:AGAINST", help="a pair whose common prefix is recorded")
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
