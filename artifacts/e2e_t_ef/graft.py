#!/usr/bin/env python3
"""Put the two plain Q4_K matvecs of a candidate file into the engine's kernel file, as text,
and prove on built objects that the result is the candidate.

The engine keeps the two kernels in `00-engine/kernels/sm86/dense/q4k/kernels_q4k_dp4a_sm86.asm`
after a comment block each. A candidate file, as `search/emitter.py` renders it, holds the same
two kernels between `k_matvec_q4_k_q8_1:` and `sass_kernels_end:`. `write` replaces the body of
each kernel in the engine's text with the body from the candidate file and adds the definitions
the candidate's bodies use and the engine's file and includes lack; nothing else moves.

`check` compares bytes: the two kernels in the engine's `kernels_sm86.o`, from each kernel's
label up to the next label, against the same ranges in a harness object built from the
candidate file.

Usage: graft.py write --stock <kernels_q4k_dp4a_sm86.asm> --candidate <candidate.asm>
                     --include <sass_sm86.inc> --include <sass_q4k_ext.inc> --out <file>
       graft.py check --engine-object <kernels_sm86.o> --candidate-object <candidate_kernels.o>
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

KERNELS = ("k_matvec_q4_k_q8_1", "k_matvec_q4_k_q8_1_4w")
FOLLOWER = "k_matvec_swiglu_q4_k_q8_1"
AFTER = "sass_kernels_end:"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write")
    w.add_argument("--stock", type=Path, required=True)
    w.add_argument("--candidate", type=Path, required=True)
    w.add_argument("--include", type=Path, action="append", default=[])
    w.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--engine-object", type=Path, required=True)
    c.add_argument("--candidate-object", type=Path, required=True)
    return p.parse_args(argv)


def one(lines: list[str], text: str) -> int:
    """The index of the one line equal to `text`."""
    hits = [i for i, line in enumerate(lines) if line == text]
    if len(hits) != 1:
        raise ValueError(f"{text!r} is on {len(hits)} lines, not one")
    return hits[0]


def bodies(lines: list[str], end: str) -> dict[str, list[str]]:
    """The body of each kernel: from the line after its label up to the next comment block or to `end`."""
    out = {}
    starts = [one(lines, k + ":") for k in KERNELS]
    for n, (name, start) in enumerate(zip(KERNELS, starts)):
        stop = starts[n + 1] if n + 1 < len(starts) else None
        i = start + 1
        while i < len(lines) and not (stop is not None and lines[i] == "align 256" and i + 1 == stop) and not (stop is None and lines[i] == end) \
                and not lines[i].startswith("; ===="):
            i += 1
        out[name] = lines[start + 1:i]
    return out


def definitions(candidate: list[str], used: str, known: str) -> list[str]:
    """The definitions at the top of the candidate file that the bodies use and the engine does not have."""
    out, i, top = [], 0, one(candidate, "section .rodata")
    while i < top:
        line = candidate[i]
        m = re.match(r"%(macro|define)\s+(\w+)", line)
        if m and re.search(rf"\b{m[2]}\b", used) and not re.search(rf"%(macro|define)\s+{m[2]}\b", known):
            j = i
            if m[1] == "macro":
                while not candidate[j].startswith("%endmacro"):
                    j += 1
            out.extend(candidate[i:j + 1])
        i += 1
    return out


def write(args: argparse.Namespace) -> int:
    stock, cand = args.stock.read_text(encoding="utf-8").split("\n"), args.candidate.read_text(encoding="utf-8").split("\n")
    new = bodies(cand, AFTER)
    old = bodies(stock, FOLLOWER + ":")
    if set(old) != set(KERNELS) or set(new) != set(KERNELS):
        raise ValueError("the kernels were not found in both files")
    # The stock file once more, each body swapped for the candidate's; every other line as it was.
    out, i = [], 0
    while i < len(stock):
        out.append(stock[i])
        if stock[i] in (k + ":" for k in KERNELS):
            k = stock[i][:-1]
            out.extend(new[k])
            i += 1 + len(old[k])
            continue
        i += 1
    known = args.stock.read_text(encoding="utf-8") + "".join(p.read_text(encoding="utf-8") for p in args.include)
    used = "\n".join("\n".join(new[k]) for k in KERNELS)
    extra = definitions(cand, used, known)
    if extra:
        at = max(i for i, line in enumerate(out) if line.startswith("%define ")) + 1
        out[at:at] = ["; From the candidate: the definitions its two kernels use."] + extra + [""]
    args.out.write_text("\n".join(out), encoding="utf-8")
    print(f"written {args.out.name}: kernel bodies of {len(old[KERNELS[0]])} and {len(old[KERNELS[1]])} lines replaced by "
          f"{len(new[KERNELS[0]])} and {len(new[KERNELS[1]])}; definitions added: {extra[0] if extra else 'none'}"
          + (f" and {len(extra) - 1} more lines" if len(extra) > 1 else ""))
    return 0


def rodata_symbols(obj: Path) -> tuple[dict[str, int], bytes]:
    """The labels of an object that lie in `.rodata`, with their offsets, and the bytes of `.rodata`."""
    elf = subprocess.run(["readelf", "-SW", str(obj)], capture_output=True, text=True, check=True).stdout
    index = next(int(m[1]) for line in elf.splitlines() if (m := re.match(r"\s*\[\s*(\d+)\]\s+\.rodata\b", line)))
    symbols = subprocess.run(["readelf", "-sW", str(obj)], capture_output=True, text=True, check=True).stdout
    out = {}
    for line in symbols.splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0].rstrip(":").isdigit() and fields[6] == str(index):
            out[fields[7]] = int(fields[1], 16)
    data = subprocess.run(["objcopy", "-O", "binary", "--only-section=.rodata", str(obj), "/dev/stdout"], capture_output=True, check=True).stdout
    return out, data


def kernels_of(obj: Path, last_stop: str) -> dict[str, bytes]:
    """The bytes from each kernel's label up to the next kernel's label; `last_stop` follows the second."""
    marks, data = rodata_symbols(obj)
    return {KERNELS[0]: data[marks[KERNELS[0]]:marks[KERNELS[1]]], KERNELS[1]: data[marks[KERNELS[1]]:marks[last_stop]]}


def check(args: argparse.Namespace) -> int:
    engine = kernels_of(args.engine_object, FOLLOWER)
    cand = kernels_of(args.candidate_object, AFTER[:-1])
    ok = True
    for name in KERNELS:
        a, b = engine[name], cand[name]
        same = a == b
        ok &= same
        print(f"{name}: engine {len(a)} bytes {hashlib.sha256(a).hexdigest()}; candidate {len(b)} bytes "
              f"{hashlib.sha256(b).hexdigest()}; {'equal' if same else 'DIFFERENT'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return write(args) if args.command == "write" else check(args)


if __name__ == "__main__":
    raise SystemExit(main())
