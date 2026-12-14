#!/usr/bin/env python3
"""For every kernel of the dense kernel pack: the highest register it touches, and the block
size and the register count the host code asks for it.

Written for the hang of the engine on one host: the kernel log showed `Out Of Range Register`
(Xid 13) on the compute channel at every attempt, and an isolated test on that host had shown
that with a register count of 48 the registers R46 and R47 raise that exception while R45 is
fine. So the table marks every kernel that touches one of the two registers below its count.

The registers are read with the engine's own decoder (`tools/sass-toolchain`); the block size
and the count are the last `mov rcx, N` and `mov r8d, N` before each `call alloc_qmd_slot` in
`gpu_model.asm`. Where a macro holds the setup, or the kernel is chosen through the matvec
dispatcher, the two columns are empty.

Usage: register_scan.py --engine <checkout> [--object <kernels_sm86.o>] [--out <file>]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

DISPATCHED = {"k_matvec_q4_k_q8_1": (128, 48), "k_matvec_q4_k_q8_1_4w": (128, 48),
              "k_matvec_q6_k_q8_1": (128, 48), "k_matvec_q6_k_q8_1_4w": (128, 48), "k_matvec_q8_0": (128, 40)}  # bake_decode_matvec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--object", type=Path)
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


def pack(obj: Path) -> tuple[list[tuple[int, str]], bytes]:
    """The kernel labels of `.rodata` with their offsets, and the bytes of `.rodata`."""
    elf = subprocess.run(["readelf", "-SW", str(obj)], capture_output=True, text=True, check=True).stdout
    index = next(int(m[1]) for line in elf.splitlines() if (m := re.match(r"\s*\[\s*(\d+)\]\s+\.rodata\b", line)))
    symbols = subprocess.run(["readelf", "-sW", str(obj)], capture_output=True, text=True, check=True).stdout
    marks = set()
    for line in symbols.splitlines():
        f = line.split()
        if len(f) >= 8 and f[0].rstrip(":").isdigit() and f[6] == str(index) and f[7].startswith("k_") and "." not in f[7]:
            marks.add((int(f[1], 16), f[7]))
    data = subprocess.run(["objcopy", "-O", "binary", "--only-section=.rodata", str(obj), "/dev/stdout"], capture_output=True, check=True).stdout
    return sorted(marks), data


def asks(source: str) -> dict[str, set[tuple[int, int]]]:
    """Per kernel: the (block size, register count) pairs found before a QMD is allocated for it."""
    lines, out = source.split("\n"), {}
    for i, line in enumerate(lines):
        if "call    alloc_qmd_slot" not in line:
            continue
        kernel = block = regs = None
        for x in lines[max(0, i - 140):i]:
            if k := re.search(r"lea\s+rsi, \[rel (k_\w+)\]", x):
                kernel = k[1]
            if b := re.search(r"mov\s+rcx, (\d+)", x):
                block = int(b[1])
            if r := re.search(r"mov\s+r8d, (\d+)", x):
                regs = int(r[1])
        if kernel:
            out.setdefault(kernel, set()).add((block, regs))
    return out


def highest(data: bytes, start: int, stop: int, codec) -> tuple[int, int]:
    """The highest register a kernel touches, and how many of its words the decoder does not know."""
    top, unknown = -1, 0
    for p in range(start, stop, 16):
        word = int.from_bytes(data[p:p + 16], "little")
        if not word:
            continue
        try:
            ins = codec.decode(word, p)
        except ValueError:
            unknown += 1
            continue
        used = {int(n) for n in re.findall(r"\bR(\d+)\b", ins.text())}
        for key, value in ins.values.items():
            if codec.FIELDS[key].kind == "reg" and value != 255 and ins.form.name.startswith(("LDG", "LDS")):
                used.update(range(value, value + (4 if ins.form.name.endswith(".128") else 2 if ins.form.name.endswith(".64") else 1)))
        top = max(top, max(used) if used else -1)
    return top, unknown


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dense = args.engine / "00-engine" / "kernels" / "sm86" / "dense"
    sys.path.insert(0, str(args.engine / "00-engine" / "tools" / "sass-toolchain"))
    import codec  # noqa: E402

    obj = args.object or dense / "build" / "kernels_sm86.o"
    kernels, data = pack(obj)
    asked = asks((dense / "gpu_model.asm").read_text(encoding="utf-8"))
    lines = [f"{obj.name} of the dense engine: {len(kernels)} kernels",
             f"{'kernel':40} {'highest register':>16}  {'block':>5} {'count':>5}  verdict"]
    flagged = []
    for i, (start, name) in enumerate(kernels):
        stop = kernels[i + 1][0] if i + 1 < len(kernels) else len(data)
        top, unknown = highest(data, start, stop, codec)
        pairs = sorted(asked.get(name, set())) or [DISPATCHED.get(name, (None, None))]
        for block, count in pairs:
            verdict = ""
            if count is not None:
                verdict = "touches a register below its count by less than two" if top >= count - 2 else "inside"
                if top >= count - 2:
                    flagged.append((name, top, block, count))
            lines.append(f"{name:40} {top:16}  {str(block) if block else '-':>5} {str(count) if count else '-':>5}  {verdict}" + (f"  ({unknown} words not decoded)" if unknown else ""))
    lines.append(f"\nkernels that touch a register below their count by less than two: {len(flagged)}")
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
