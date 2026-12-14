#!/usr/bin/env python3
"""Rewrites the header load of the two wx_xds pipelines so that the kernel runs
under the engine's launch. The emitter brings the second header in with one
128-bit load into R44:R47. On SM86 the last two registers of the launch's count
are not the kernel's, and at the engine's 48 the launch never comes back. The
same 16 bytes as two 64-bit loads, into R44:R45 and R26:R27, which nothing else
of the baseline genome uses, run and give the same bits
(artifacts/stage_b_candidates/README.md).

The emitter no longer brings the header in that way: it carries it in R14:R15
and the 128-bit load in R24:R27, and the pipeline runs at 48 as it is emitted
(artifacts/stage_b_candidates/native/). The script stays for the sources the
records of refit/ were made from, the ones with R44:R47.

Usage: split_header_load.py <candidate_kernels.asm> <out.asm>

The input must be in the emitter's text form: one such load in each kernel, and
no other use of R46, R47, R26 or R27. Anything else stops with exit 1.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HEADER_LOAD = re.compile(r"^(\s*)S_LDG_E_128(\s+)R44, (R\d+), (\d+), (CTRL_WR_RD_WAIT\([^)]*\))(.*?)(, PRED_P\d+)?\s*$")


def split_loads(source: str) -> tuple[str, int, int]:
    """The rewritten source, the number of header loads split, the number of uses rewritten."""
    out, loads, uses = [], 0, 0
    for line in source.split("\n"):
        match = HEADER_LOAD.match(line)
        if match:
            indent, space, addr, offset, ctrl, tail, pred = match.groups()
            pred = pred or ""
            out.append(f"{indent}S_LDG_E_64{space}R44, {addr}, {offset}, {ctrl}{tail}{pred}")
            out.append(f"{indent}S_LDG_E_64{space}R26, {addr}, {int(offset) + 8}, {ctrl}{tail}{pred}")
            loads += 1
            continue
        new = re.sub(r"\bR46\b", "R26", line)
        new = re.sub(r"\bR47\b", "R27", new)
        uses += new != line
        out.append(new)
    return "\n".join(out), loads, uses


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__.splitlines()[0])
        return 2
    source = Path(sys.argv[1]).read_text(encoding="utf-8")
    code = "\n".join(line.split(";", 1)[0] for line in source.splitlines())
    taken = sorted(set(re.findall(r"\bR2[67]\b", code)))
    if taken:
        print(f"{sys.argv[1]}: uses {', '.join(taken)}; the second half of the header has nowhere to go")
        return 1
    text, loads, uses = split_loads(source)
    left = re.findall(r"\bR4[67]\b", "\n".join(line.split(";", 1)[0] for line in text.splitlines()))
    if loads != 2 or uses != 4 or left:
        print(f"{sys.argv[1]}: {loads} header loads split, {uses} uses rewritten, {left} left; expected 2 and 4 of a wx_xds pipeline")
        return 1
    Path(sys.argv[2]).write_text(text, encoding="utf-8")
    print(f"{sys.argv[2]}: the header of both kernels comes in as two 64-bit loads, into R44:R45 and R26:R27")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
