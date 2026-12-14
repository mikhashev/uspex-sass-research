#!/usr/bin/env python3
"""List the instructions of one kernel of a kernel pack with the engine's decoder.

Written to read the loop of the search's one-warp matvec by eye: which loads sit under a
predicate, where that predicate is written, where the round is left, and which barrier is
waited where. Each line holds the number of the instruction in the kernel, its offset, the text
the decoder gives (the predicate and the barrier mask included), and for a branch the number of
the instruction it goes to.

Usage: kernel_listing.py --engine <checkout> [--object <kernels_sm86.o>] [--toolchain <dir>]
                        --kernel <name> [--out <file>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from register_scan import pack


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--object", type=Path)
    p.add_argument("--toolchain", type=Path, help="a copy of the decoder; default: the checkout's")
    p.add_argument("--kernel", required=True)
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dense = args.engine / "00-engine" / "kernels" / "sm86" / "dense"
    sys.path.insert(0, str(args.toolchain or args.engine / "00-engine" / "tools" / "sass-toolchain"))
    import codec  # noqa: E402

    obj = args.object or dense / "build" / "kernels_sm86.o"
    kernels, data = pack(obj)
    index = [name for _, name in kernels].index(args.kernel)
    start = kernels[index][0]
    stop = kernels[index + 1][0] if index + 1 < len(kernels) else len(data)
    body = data[start:stop]
    instructions = list(codec.instructions(body[:len(body) - len(body) % 16]))
    lines = [f"{args.kernel} of {obj.name}: {len(body)} bytes, {len(instructions)} instructions"]
    for n, ins in enumerate(instructions):
        text = ins.text()
        if ins.form.name.startswith("BRA"):
            text += f"  -> instruction {ins.branch_target() // 16}"
        lines.append(f"{n:4}  +{ins.pc:#06x}  {text}")
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
