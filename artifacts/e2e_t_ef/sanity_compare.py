#!/usr/bin/env python3
"""The token ids of other engines against the stock engine's, call by call and model by model.

Reads the `summary.json` of folders written by `sanity.py`: the first is the reference (the
stock engine), the others are compared with it. For each model and each other engine: whether
the generated ids are the reference's, the first position at which they differ, and how many
tokens it has more than the reference. Calls that did not exit 0 are named and count as not
equal. Nothing is judged beyond that: where the ids differ, the reason is not in these records.

Usage: sanity_compare.py --reference <dir> --other <dir> [--other <dir> ...] [--out <file>]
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ref_summary, ref_rows = load(args.reference)
    engines = {args.reference.name: (ref_summary, ref_rows)}
    for folder in args.other:
        engines[folder.name] = load(folder)
    head = lambda s: s['engine_checkout_head'][:7] if len(s['engine_checkout_head']) == 40 else s['engine_checkout_head']  # noqa: E731
    out = [f"reference: {args.reference.name}, engine {ref_summary['engine']['sha256'][:16]}, checkout {head(ref_summary)}, "
           f"prompt {ref_summary['setting']['prompt']!r}, -n {ref_summary['setting']['n']}, seed {ref_summary['setting']['seed']}"]
    all_equal = True
    for model in ref_summary["models"]:
        out.append(f"== {model}")
        for name, (summary, rows) in engines.items():
            if summary["setting"] != ref_summary["setting"]:
                out.append(f"   {name}: the setting differs from the reference's ({summary['setting']}); not compared.")
                all_equal = False
                continue
            row = next((r for r in rows if r["model"] == model), None)
            if row is None:
                out.append(f"   {name}: no call for this model.")
                all_equal = False
                continue
            ids = row["token_ids"].get("Gen token IDs", [[]])[0]
            ref_ids = next(r for r in ref_rows if r["model"] == model)["token_ids"].get("Gen token IDs", [[]])[0]
            same = row["returncode"] == 0 and ids == ref_ids
            all_equal &= same
            how = "the same ids" if same else ("exit " + str(row["returncode"]) if row["returncode"] != 0 else
                   f"DIFFERENT: first difference at token {difference(ids, ref_ids)['first_difference']}, "
                   f"{difference(ids, ref_ids)['tokens_more']:+d} tokens against the reference")
            out.append(f"   {name:24} engine {summary['engine']['sha256'][:12]}, checkout {head(summary)}: "
                       f"{len(ids)} tokens, {how}")
    out.append("every other engine gives the reference's ids on every model: " + str(all_equal))
    text = "\n".join(out) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if all_equal else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--other", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
