#!/usr/bin/env python3
"""Fixed-latency GPR RAW and scoreboard wait-before-read checkers for SM86/SM120 SASS."""

from __future__ import annotations

import re
import sys
from collections import deque

from paths import LLM_ASM_DIR

LLM_DENSE_DIR = LLM_ASM_DIR / "00-engine" / "kernels" / "sm86" / "dense"
if str(LLM_DENSE_DIR) not in sys.path:
    sys.path.insert(0, str(LLM_DENSE_DIR))

import audit_sass  # type: ignore

# `IDP` is mapped to `FMA` conservatively pending direct hardware microbenchmarking.
FMA_FAMILIES = frozenset({"FFMA", "FMUL", "FADD", "HFMA2", "HMUL2", "IDP"})
ALU_FAMILIES = frozenset(
    {
        "IADD3",
        "LOP3",
        "SHF",
        "SHL",
        "SHR",
        "PRMT",
        "ISETP",
        "FSETP",
        "FMNMX",
        "VIMNMX",
        "F2FP",
        "LEA",
        "MOV",
        "SEL",
        "FSEL",
        "I2IP",
        "POPC",
        "FLO",
        "BREV",
        "VOTE",
    }
)
TENSOR_FAMILIES = frozenset({"HMMA", "IMMA"})
SHFL_FAMILIES = frozenset({"SHFL"})
SCOREBOARD_SPECIAL = frozenset({"S2R", "CS2R", "B2R", "LEPC", "S2UR"})


def _classify_pipe(op: str) -> str:
    family = op.split(".")[0]
    if op.startswith("IMAD.WIDE"):
        return "IMAD_WIDE"
    if op.startswith("HADD2"):
        return "HADD2"
    if family == "IMAD" or family in FMA_FAMILIES:
        return "FMA"
    if family in ALU_FAMILIES:
        return "ALU"
    if family in TENSOR_FAMILIES:
        return "TENSOR"
    if family in SHFL_FAMILIES:
        return "SHFL"
    if family in audit_sass.MEMORY:
        return "MEMORY"
    return "OTHER"


def _required_latency(prod_pipe: str, cons_pipe: str, sm120: bool) -> int | None:
    """Return required RAW latency in cycles, or None (fail closed) on unknown pipes."""
    if prod_pipe == "OTHER" or cons_pipe == "OTHER":
        return None
    cons_eff = "FMA" if cons_pipe == "IMAD_WIDE" else cons_pipe
    if prod_pipe == "IMAD_WIDE":
        return 5 if sm120 else 6
    if prod_pipe == "HADD2":
        if cons_eff == "TENSOR":
            return 7 if sm120 else 8
        return 5 if sm120 else 8
    if cons_eff == "TENSOR" and prod_pipe in ("FMA", "ALU"):
        return 7 if sm120 else 6
    if prod_pipe == "FMA" and cons_eff == "FMA":
        return 4
    if (prod_pipe == "FMA" and cons_eff == "ALU") or (prod_pipe == "ALU" and cons_eff == "FMA"):
        return 5
    if prod_pipe == "ALU" and cons_eff == "ALU":
        return 5 if sm120 else 4
    if prod_pipe in ("FMA", "ALU") and cons_eff in ("MEMORY", "SHFL"):
        return 5 if sm120 else 6
    return None


def _guard_of(text: str):
    m = re.match(r"@(!?)(P[0-6T])\s", text)
    if not m or (m[2] == "PT" and not m[1]):
        return None
    return (m[2], m[1] == "!")


def _exclusive_guards(g1, g2) -> bool:
    return bool(g1 and g2 and g1[0] == g2[0] and g1[1] != g2[1])


def check_fixed_latency(
    instructions: dict[int, str],
    raw: bytes,
    start: int,
    end: int,
    sm120: bool = False,
) -> list[tuple[int, int, int, int, int, str]]:
    """Return sorted (writer_pc, consumer_pc, reg, actual_cycles, required_cycles, pair_kind)."""
    decoded = audit_sass.decode_kernel(instructions, start, end)

    def stall_of(pc: int) -> int:
        return (int.from_bytes(raw[pc + 8 : pc + 16], "little") >> 41) & 0xF

    def wr_bar_of(pc: int) -> int:
        return (int.from_bytes(raw[pc + 8 : pc + 16], "little") >> 46) & 0x7

    def inside_successors(pc: int) -> list[int]:
        return [t for t in audit_sass.successors(pc, instructions[pc]) if start <= t < end]

    max_req = 8
    violations: set[tuple[int, int, int, int, int, str]] = set()

    for writer in range(start, end, 16):
        w_text = instructions[writer]
        if w_text.startswith("@!PT "):
            continue
        w_op, w_dests, _, _ = decoded[writer]
        w_fam = w_op.split(".")[0]
        if audit_sass.LATE_READER.match(w_op) or w_fam in SCOREBOARD_SPECIAL or wr_bar_of(writer) < 7 or not w_dests:
            continue
        w_pipe = _classify_pipe(w_op)
        w_guard = _guard_of(w_text)
        w_stall = stall_of(writer)
        for reg in set(w_dests):
            best: dict[tuple[int, bool], int] = {}
            q: deque[tuple[int, int, bool]] = deque()
            for tgt in inside_successors(writer):
                if w_stall < max_req:
                    state = (tgt, w_guard is not None)
                    best[state] = w_stall
                    q.append((tgt, w_stall, w_guard is not None))

            while q:
                pc, cyc, guard_valid = q.popleft()
                if best.get((pc, guard_valid), max_req + 1) < cyc:
                    continue
                c_text = instructions[pc]
                if c_text.startswith("@!PT "):
                    nxt_cyc = cyc + stall_of(pc)
                    if nxt_cyc < max_req:
                        for tgt in inside_successors(pc):
                            st = (tgt, guard_valid)
                            if nxt_cyc < best.get(st, max_req):
                                best[st] = nxt_cyc
                                q.append((tgt, nxt_cyc, guard_valid))
                    continue

                c_op, c_dests, c_sources, c_written = decoded[pc]
                c_guard = _guard_of(c_text)
                exclusive = guard_valid and _exclusive_guards(w_guard, c_guard)

                if not exclusive and reg in c_sources:
                    c_pipe = _classify_pipe(c_op)
                    req = _required_latency(w_pipe, c_pipe, sm120=sm120)
                    if req is None:
                        violations.add((writer, pc, reg, cyc, -1, f"UNKNOWN_PIPE:{w_op}->{c_op}"))
                    elif cyc < req:
                        violations.add((writer, pc, reg, cyc, req, f"{w_pipe}->{c_pipe}"))

                if reg in c_dests and c_guard is None:
                    continue

                next_guard_valid = guard_valid and not (w_guard and w_guard[0] in c_written)
                nxt_cyc = cyc + stall_of(pc)
                if nxt_cyc < max_req:
                    for tgt in inside_successors(pc):
                        st = (tgt, next_guard_valid)
                        if nxt_cyc < best.get(st, max_req):
                            best[st] = nxt_cyc
                            q.append((tgt, nxt_cyc, next_guard_valid))

    return sorted(violations)


def check_wait_before_read(
    instructions: dict[int, str],
    raw: bytes,
    start: int,
    end: int,
) -> list[tuple[int, int, int, int, str]]:
    """Verify every scoreboard-tracked GPR write waits before first unmasked read along all CFG paths."""
    decoded = audit_sass.decode_kernel(instructions, start, end)

    def wr_bar_of(pc: int) -> int:
        return (int.from_bytes(raw[pc + 8 : pc + 16], "little") >> 46) & 0x7

    def wait_mask_of(pc: int) -> int:
        return (int.from_bytes(raw[pc + 8 : pc + 16], "little") >> 52) & 0x3F

    def inside_successors(pc: int) -> list[int]:
        return [t for t in audit_sass.successors(pc, instructions[pc]) if start <= t < end]

    violations: set[tuple[int, int, int, int, str]] = set()
    for writer in range(start, end, 16):
        w_text = instructions[writer]
        if w_text.startswith("@!PT "):
            continue
        w_op, w_dests, _, _ = decoded[writer]
        if not w_dests:
            continue
        w_fam = w_op.split(".")[0]
        wb = wr_bar_of(writer)
        needs_bar = bool(audit_sass.LATE_READER.match(w_op) or w_fam in SCOREBOARD_SPECIAL)
        if needs_bar and wb == 7:
            for reg in set(w_dests):
                violations.add((writer, writer, reg, -1, f"MISSING_WR_BARRIER:{w_op}"))
            continue
        if wb >= 7:
            continue

        bar_bit = 1 << wb
        w_guard = _guard_of(w_text)
        for reg in set(w_dests):
            visited: set[tuple[int, bool]] = set()
            q: deque[tuple[int, bool]] = deque()
            for tgt in inside_successors(writer):
                st = (tgt, w_guard is not None)
                visited.add(st)
                q.append(st)

            while q:
                pc, guard_valid = q.popleft()
                c_text = instructions[pc]
                if c_text.startswith("@!PT "):
                    for tgt in inside_successors(pc):
                        st = (tgt, guard_valid)
                        if st not in visited:
                            visited.add(st)
                            q.append(st)
                    continue

                if wait_mask_of(pc) & bar_bit:
                    continue

                c_op, c_dests, c_sources, c_written = decoded[pc]
                c_guard = _guard_of(c_text)
                exclusive = guard_valid and _exclusive_guards(w_guard, c_guard)
                if not exclusive and reg in c_sources:
                    violations.add((writer, pc, reg, wb, f"MISSING_WAIT:B{wb}:{w_op}->{c_op}"))
                    continue

                if reg in c_dests and c_guard is None:
                    continue

                next_guard_valid = guard_valid and not (w_guard and w_guard[0] in c_written)
                for tgt in inside_successors(pc):
                    st = (tgt, next_guard_valid)
                    if st not in visited:
                        visited.add(st)
                        q.append(st)

    return sorted(violations)
