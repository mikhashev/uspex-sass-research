#!/usr/bin/env python3
"""Two builds of one assembly source, function by function.

Usage: compare_objects.py --before <object> --after <object> [--out <file>]

A function is what lies between two labels of the text section as the symbol table holds them,
the local ones (a dot in the name) left out. Two functions are the same when their instructions
are the same text for text once what may move without the code changing is taken out: where a
branch inside the function goes (kept as its distance from the start of the function), and
where a reference through the instruction pointer goes (read from the object's relocations and
named by the label of the data it points into, with the distance from that label). A branch to
another function is kept by name.

It says how many functions each build has, how many are the same, which differ and at which
instruction, and which stand in one build only. The exit code is 0 when the two are the same,
1 otherwise. Whether the new code is reached is not something this asks.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

SECTIONS = (".text", ".rodata", ".data", ".bss")
INS = re.compile(r"^\s*([0-9a-f]+):\s+(\S.*)$")
RELOC = re.compile(r"^\s*([0-9a-f]+):\s+(R_X86_64_\w+)\s+(\S+)\s*$")
TARGET = re.compile(r"\b(call|jmp|j[a-z]+)\s+([0-9a-f]+)\b")
ANNOTATION = re.compile(r"\s+<[^>]*>")
RIP = re.compile(r"0x[0-9a-f]+\(%rip\)")
NEXT = re.compile(r"\s+#\s*[0-9a-f]+$")


def listing(object: Path, *options: str) -> str:
    return subprocess.run(["objdump", *options, str(object)], capture_output=True, text=True, check=True).stdout


def labels(object: Path) -> dict[str, dict[int, str]]:
    """Per section, its labels by address: those of the section itself and the local ones left out."""
    out: dict[str, dict[int, str]] = {section: {} for section in SECTIONS}
    for line in listing(object, "-t").splitlines():
        tokens = line.split()
        if len(tokens) < 5 or section_of(tokens) is None:
            continue
        name = tokens[-1]
        if name.startswith(".") or "." in name:
            continue
        out[section_of(tokens)][int(tokens[0], 16)] = name
    return out


def section_of(tokens: list[str]) -> str | None:
    return next((t for t in tokens[1:-2] if t in SECTIONS), None)


def functions(object: Path) -> tuple[dict[str, list[str]], int]:
    """The functions by name, each a list of instruction texts with what may move taken out; and the count of instructions."""
    syms = labels(object)
    text_syms = syms[".text"]

    def named(section: str, offset: int) -> str:
        at = max((a for a in syms[section] if a <= offset), default=None)
        if at is None:
            return f"{section}+{offset:#x}"
        return syms[section][at] + (f"+{offset - at:#x}" if offset != at else "")

    def relocation(target: str) -> str:
        m = re.match(r"^(\.[a-z]+)([+-])0x([0-9a-f]+)$", target)
        if m and m[1] in syms:
            # the addend of a relocation is counted from the four bytes of the displacement
            return named(m[1], int(m[3], 16) * (1 if m[2] == "+" else -1) + 4)
        return target

    out: dict[str, list[str]] = {}
    count = 0
    lines = listing(object, "-d", "-r", "--no-show-raw-insn").splitlines()
    current, start, i = None, 0, 0
    while i < len(lines):
        m = INS.match(lines[i])
        if not m or RELOC.match(lines[i]):
            i += 1
            continue
        pc, body = int(m[1], 16), NEXT.sub("", ANNOTATION.sub("", m[2].strip()))     # what objdump adds: the next address, a symbol
        i += 1
        if pc in text_syms:
            current, start = text_syms[pc], pc
            out[current] = []
        if current is None:
            continue
        r = RELOC.match(lines[i]) if i < len(lines) else None
        if r and RIP.search(body):
            body, i = RIP.sub(f"[rip -> {relocation(r[3])}]", body), i + 1
        body = TARGET.sub(lambda t: text_syms.get(int(t[2], 16)) or f"+{int(t[2], 16) - start:#x}", body)
        while i < len(lines) and lines[i].startswith("\t") and not INS.match(lines[i]):
            body, i = body + " " + lines[i].strip(), i + 1
        out[current].append(body)
        count += 1
    return out, count


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    before, n_before = functions(args.before)
    after, n_after = functions(args.after)
    same = [name for name in before if name in after and before[name] == after[name]]
    different = [name for name in before if name in after and before[name] != after[name]]
    report = [f"before: {len(before)} functions, {n_before} instructions; after: {len(after)} functions, {n_after} instructions.",
              f"the same, instruction for instruction: {len(same)}"]
    for name in different:
        a, b = before[name], after[name]
        first = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        was = f"`{a[first]}`" if first < len(a) else "nothing"
        now = f"`{b[first]}`" if first < len(b) else "nothing"
        report.append(f"different: {name}: {len(a)} instructions before, {len(b)} after; the first that differs is number {first}: {was} before, {now} after")
    report.append("only before: " + (", ".join(name for name in before if name not in after) or "none"))
    report.append("only after: " + (", ".join(name for name in after if name not in before) or "none"))
    result = "\n".join(report) + "\n"
    if args.out:
        args.out.write_text(result, encoding="utf-8")
    print(result, end="")
    return 0 if not different and before.keys() == after.keys() else 1


if __name__ == "__main__":
    raise SystemExit(main())
