"""Pure-NASM SASS kernel emitter, IR static verifier, and ELF64 builder for Q4_K x Q8_1."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
from typing import Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_fixed_latency import _required_latency  # noqa: E402
from paths import DENSE_DIR, HTTP_SERVER_DIR, SHARED_DIR, find_tool  # noqa: E402
from search.dag import COMPUTE_OPS  # noqa: E402
from search.genome import Genome  # noqa: E402

HEADER_PREAMBLE = """bits 64
default rel

%include "sass_sm86.inc"
%include "q4k/sass_q4k_ext.inc"

%define F32_ZERO                0x00000000
%define F32_MAGIC_B0            0x4b000000
%define F32_NEG_MAGIC_B0        0xcb000000
%define F32_MAGIC_B1            0x47000000
%define F32_NEG_MAGIC_B1        0xc7000000
%define SASS_CTRL_REUSE(st, yld, wr, rd, wt, ru) (SASS_CTRL(st, yld, wr, rd, wt) | (((ru) & 15) << 58))

%macro S_LDG_HINT 5-6 PRED_PT
    dq (0x0981 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq ((%4) | (%5))
%endmacro

section .rodata

global sass_kernels_start
global sass_kernels_end
global k_matvec_q4_k_q8_1
global k_matvec_q4_k_q8_1_4w

%macro S_Q4K_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

align 256
sass_kernels_start:
"""


@dataclass(frozen=True)
class IRInsn:
    """Single SASS instruction for static CFG verification and NASM emission."""

    line: str
    op: str
    pipe: str
    dsts: tuple[int, ...] = ()
    srcs: tuple[int, ...] = ()
    pred_writes: tuple[str, ...] = ()
    pred_guard: tuple[str, bool] | None = None
    stall: int = 1
    noyld: int = 1
    wr_bar: int = 7
    rd_bar: int = 7
    wait_mask: int = 0
    reuse_mask: int = 0
    label: str | None = None
    branch_target: str | None = None
    is_exit: bool = False
    is_bra: bool = False
    is_var_latency: bool = False
    has_rd_consumer: bool = False


def _ctrl_expr(
    stall: int,
    noyld: int,
    wr_bar: int = 7,
    rd_bar: int = 7,
    wait_mask: int = 0,
    reuse_mask: int = 0,
) -> str:
    if reuse_mask:
        return f"SASS_CTRL_REUSE({stall}, {noyld}, {wr_bar}, {rd_bar}, {wait_mask}, {reuse_mask})"
    if wr_bar == 7 and rd_bar == 7 and wait_mask == 0:
        return f"CTRL_ALU({stall})" if noyld == 1 else f"CTRL_YLD({stall})"
    if wr_bar == 7 and rd_bar == 7 and noyld == 1:
        return f"CTRL_WAIT({wait_mask}, {stall})"
    if wr_bar == 7 and rd_bar == 7 and noyld == 0:
        return f"CTRL_WAIT_YLD({wait_mask}, {stall})"
    return f"SASS_CTRL({stall}, {noyld}, {wr_bar}, {rd_bar}, {wait_mask})"


def _resolve_noyld(genome: Genome, stall: int, wait_mask: int, default_noyld: int = 1) -> int:
    if stall >= 12:
        return 0
    if genome.yield_mode == "yield_on_wait" and wait_mask != 0:
        return 0
    if genome.yield_mode == "yield_on_high_stall" and stall >= 5:
        return 0
    return default_noyld


def _physical_compute_reg_map(genome: Genome) -> dict[str, int]:
    rmap: dict[str, int] = {"R2": 2, "R4": 4, "R5": 5, "ACC": 29}
    for i in range(8):
        rmap[f"T{i}"] = 36 + genome.reg_perm[i]
    return rmap


def _emit_compute_block(
    genome: Genome,
    hdr_reg: int,
    qs_reg: int,
    x_reg: int,
    xds_reg: int,
    bar_map: dict[str, int],
    *,
    sm120: bool = False,
) -> list[IRInsn]:
    """Emit reordered 24-instruction DP4A compute block with barriers and .reuse bits."""
    rmap = _physical_compute_reg_map(genome)
    rmap.update(
        {
            "HDR0": hdr_reg,
            "HDR1": hdr_reg + 1,
            "QS": qs_reg,
            "X0": x_reg,
            "X1": x_reg + 1,
            "XDS0": xds_reg,
            "XDS1": xds_reg + 1,
            "XDS2": xds_reg + 2,
            "XDS3": xds_reg + 3,
        }
    )

    waited: set[int] = set()
    staged: list[tuple[int, int, int, tuple[tuple[int, int], ...]]] = []
    for op_idx in genome.compute_order:
        spec = COMPUTE_OPS[op_idx]
        wmask = 0
        for s in spec.srcs:
            b = bar_map.get(s)
            if b is not None and b not in waited:
                wmask |= 1 << b
                waited.add(b)
        stall = genome.stall_overrides[op_idx]
        if sm120 and spec.pipe == "ALU":
            pass
        noyld = _resolve_noyld(genome, stall, wmask, default_noyld=1)
        slot_phys = tuple((bit, rmap[lreg]) for bit, lreg in spec.slot_srcs)
        staged.append((op_idx, stall, wmask, slot_phys))

    # Auto-.reuse: mark slot bit when same physical GPR appears again in same slot before overwrite.
    reuse_masks = [0] * len(staged)
    if genome.reuse_mode == "auto_reuse":
        for i in range(len(staged)):
            op_idx, _, _, slots_i = staged[i]
            dst_i = rmap[COMPUTE_OPS[op_idx].dst]
            mask = 0
            for bit, preg in slots_i:
                if preg == dst_i:
                    continue
                for j in range(i + 1, len(staged)):
                    op_j, _, _, slots_j = staged[j]
                    if any(b2 == bit and r2 == preg for b2, r2 in slots_j):
                        mask |= bit
                        break
                    if rmap[COMPUTE_OPS[op_j].dst] == preg:
                        break
            reuse_masks[i] = mask

    out: list[IRInsn] = []
    for idx_in_block, (op_idx, stall, wmask, _) in enumerate(staged):
        spec = COMPUTE_OPS[op_idx]
        noyld = _resolve_noyld(genome, stall, wmask, default_noyld=1)
        ctrl = _ctrl_expr(stall, noyld, 7, 7, wmask, reuse_masks[idx_in_block])
        d = rmap[spec.dst]
        line = _format_compute_insn(spec.template, d, rmap, ctrl)
        srcs = tuple(rmap[s] for s in spec.srcs)
        out.append(
            IRInsn(
                line=line,
                op=spec.op_name,
                pipe=spec.pipe,
                dsts=(d,),
                srcs=srcs,
                stall=stall,
                noyld=noyld,
                wait_mask=wmask,
                reuse_mask=reuse_masks[idx_in_block],
            )
        )
    return out


def _format_compute_insn(tmpl: str, dst: int, rmap: dict[str, int], ctrl: str) -> str:
    h0, h1, qs = rmap["HDR0"], rmap["HDR1"], rmap["QS"]
    x0, x1 = rmap["X0"], rmap["X1"]
    xd0, xd1, xd2, xd3 = rmap["XDS0"], rmap["XDS1"], rmap["XDS2"], rmap["XDS3"]
    r2, r4, r5 = rmap["R2"], rmap["R4"], rmap["R5"]
    t0, t1, t2, t3 = rmap["T0"], rmap["T1"], rmap["T2"], rmap["T3"]
    t4, t5, t6, t7 = rmap["T4"], rmap["T5"], rmap["T6"], rmap["T7"]
    acc = rmap["ACC"]
    table = {
        "shf_r_u32_i": f"    S_SHF_R_U32_I   R{dst}, R{qs}, 4, {ctrl}",
        "lop3_and_qs": f"    S_LOP3_I        R{dst}, R{qs}, 0x0f0f0f0f, LOP3_AND, {ctrl}",
        "lop3_and_sc0": f"    S_LOP3_I        R{dst}, R{h1}, 0xff, LOP3_AND, {ctrl}",
        "prmt_sc1": f"    S_PRMT_I        R{dst}, R{h1}, 0x4441, RZ, {ctrl}",
        "lop3_and_t1": f"    S_LOP3_I        R{dst}, R{t1}, 0x0f0f0f0f, LOP3_AND, {ctrl}",
        "idp4a_lo": f"    S_IDP4A_S8      R{dst}, R{t0}, R{x0}, RZ, {ctrl}",
        "prmt_m0": f"    S_PRMT_I        R{dst}, R{h1}, 0x7652, R{r4}, {ctrl}",
        "prmt_m1": f"    S_PRMT_I        R{dst}, R{h1}, 0x7634, R{r5}, {ctrl}",
        "idp4a_hi": f"    S_IDP4A_S8      R{dst}, R{t1}, R{x1}, RZ, {ctrl}",
        "imad_dot0": f"    S_IMAD_R        R{dst}, R{t0}, R{t4}, R{r2}, {ctrl}",
        "f16_to_f32_h0": f"    S_F16_TO_F32_H0 R{dst}, R{h0}, {ctrl}",
        "f16_to_f32_h1": f"    S_F16_TO_F32_H1 R{dst}, R{h0}, {ctrl}",
        "fadd_m0": f"    S_FADD_I        R{dst}, R{t5}, F32_NEG_MAGIC_B0, {ctrl}",
        "fadd_m1": f"    S_FADD_I        R{dst}, R{t7}, F32_NEG_MAGIC_B1, {ctrl}",
        "imad_dot1": f"    S_IMAD_R        R{dst}, R{t1}, R{t6}, R{r2}, {ctrl}",
        "fadd_dot0": f"    S_FADD_I        R{dst}, R{t0}, 0xcb400000, {ctrl}",
        "fadd_dot1": f"    S_FADD_I        R{dst}, R{t1}, 0xcb400000, {ctrl}",
        "fmul_dot0": f"    S_FMUL_R        R{dst}, R{t0}, R{xd0}, {ctrl}",
        "fmul_m0": f"    S_FMUL_R        R{dst}, R{t5}, R{xd1}, {ctrl}",
        "fmul_m1": f"    S_FMUL_R        R{dst}, R{t7}, R{xd3}, {ctrl}",
        "fadd_min": f"    S_FADD_R        R{dst}, R{t5}, R{t7}, {ctrl}",
        "ffma_dots": f"    S_FFMA_R        R{dst}, R{t1}, R{xd2}, R{t0}, {ctrl}",
        "ffma_acc_pos": f"    S_FFMA_R        R{dst}, R{t2}, R{t0}, R{acc}, {ctrl}",
        "ffma_acc_neg": f"    S_FFMA_NEGA_R   R{dst}, R{t3}, R{t5}, R{acc}, {ctrl}",
    }
    return table[tmpl]


_LDG_BASE_HI: dict[str, int] = {
    "hdr": 0x0C1E1B00,
    "qs": 0x0C1E1900,
    "xq": 0x0C1E1B00,
    "xds": 0x0C1E1D00,
}
_LDG_ADDR_REG: dict[str, tuple[int, int]] = {
    "hdr": (6, 32),
    "qs": (10, 128),
    "xq": (8, 256),
    "xds": (12, 64),
}
_CACHE_POLICY_DELTA: dict[str, int] = {
    "plain": 0,
    "ef": -0x00100000,
    "el": 0x00100000,
    "lu": 0x00200000,
    "na": 0x00400000,
    "constant": 0x00008000,
    "ltc128": 0x00000020,
    "ltc256": 0x00000030,
    "ef_ltc128": -0x00100000 + 0x00000020,
    "ef_ltc256": -0x00100000 + 0x00000030,
    "na_ltc256": 0x00400000 + 0x00000030,
    "el_ltc128": 0x00100000 + 0x00000020,
    "const_el": 0x00008000 + 0x00100000,
}


def _emit_ldg_slot(
    kind: str,
    dst_reg: int,
    wr_bar: int,
    stall: int,
    *,
    pred: str | None = None,
    imm: int = 0,
    policy: str = "plain",
    genome: Genome,
) -> IRInsn:
    noyld = _resolve_noyld(genome, stall, 0, default_noyld=1)
    pred_macro = f", PRED_{pred}" if pred else ""
    pred_guard = (pred, False) if pred else None
    ctrl_arg = f"CTRL_WR_RD_WAIT({wr_bar}, 0, 0, {stall})"
    addr_reg, _ = _LDG_ADDR_REG[kind]
    if policy == "plain" and imm == 0:
        mnem = {"hdr": "S_LDG_E_64", "qs": "S_LDG_E", "xq": "S_LDG_E_64", "xds": "S_LDG_E_128"}[kind]
        line = f"    {mnem:<15s} R{dst_reg}, R{addr_reg}, 0, {ctrl_arg}{pred_macro}"
    else:
        hi_bits = _LDG_BASE_HI[kind] + _CACHE_POLICY_DELTA[policy]
        pred_hint = f", PRED_{pred}" if pred else ""
        line = f"    S_LDG_HINT      R{dst_reg}, R{addr_reg}, {imm}, 0x{hi_bits:08x}, {ctrl_arg}{pred_hint}"

    dst_count = {"hdr": 2, "qs": 1, "xq": 2, "xds": 4}[kind]
    op_name = {"hdr": "LDG.E.64", "qs": "LDG.E", "xq": "LDG.E.64", "xds": "LDG.E.128"}[kind]
    return IRInsn(
        line,
        op_name,
        "MEMORY",
        tuple(range(dst_reg, dst_reg + dst_count)),
        (addr_reg, addr_reg + 1),
        pred_guard=pred_guard,
        stall=stall,
        noyld=noyld,
        wr_bar=wr_bar,
        rd_bar=0,
        is_var_latency=True,
        has_rd_consumer=True,
    )


def _emit_cnt_step(is_4w: bool, cnt_reg: int) -> list[IRInsn]:
    if not is_4w:
        return [
            IRInsn(
                f"    S_IADD3_I           R{cnt_reg}, R{cnt_reg}, -1, RZ, CTRL_ALU(PAD120(4, 1))",
                "IADD3", "ALU", (cnt_reg,), (cnt_reg,), stall=4,
            ),
            IRInsn(
                f"    S_ISETP_U32_I       CMP_NE, P1, R{cnt_reg}, 0, CTRL_YLD(13)",
                "ISETP", "ALU", (), (cnt_reg,), pred_writes=("P1",), stall=13, noyld=0,
            ),
        ]
    return [
        IRInsn(
            f"    S_IADD3_I           R{cnt_reg}, R{cnt_reg}, 4, RZ, CTRL_ALU(PAD120(4, 1))",
            "IADD3", "ALU", (cnt_reg,), (cnt_reg,), stall=4,
        ),
        IRInsn(
            f"    S_ISETP_U32_R       CMP_LT, P1, R{cnt_reg}, R22, CTRL_YLD(13)",
            "ISETP", "ALU", (), (cnt_reg, 22), pred_writes=("P1",), stall=13, noyld=0,
        ),
    ]


def _emit_advance(step_mult: int, is_4w: bool, cnt_reg: int) -> list[IRInsn]:
    insns = [
        IRInsn(
            f"    S_IMAD_WIDE_U32_I   R6, R21, {32 * step_mult}, R6, CTRL_WAIT(1, 1)",
            "IMAD.WIDE.U32", "IMAD_WIDE", (6, 7), (21, 6, 7), stall=1, wait_mask=1,
        ),
        IRInsn(
            f"    S_IMAD_WIDE_U32_I   R10, R21, {128 * step_mult}, R10, CTRL_ALU(1)",
            "IMAD.WIDE.U32", "IMAD_WIDE", (10, 11), (21, 10, 11), stall=1,
        ),
        IRInsn(
            f"    S_IMAD_WIDE_U32_I   R8, R21, {256 * step_mult}, R8, CTRL_ALU(1)",
            "IMAD.WIDE.U32", "IMAD_WIDE", (8, 9), (21, 8, 9), stall=1,
        ),
        IRInsn(
            f"    S_IMAD_WIDE_U32_I   R12, R21, {64 * step_mult}, R12, CTRL_ALU(1)",
            "IMAD.WIDE.U32", "IMAD_WIDE", (12, 13), (21, 12, 13), stall=1,
        ),
    ]
    insns.extend(_emit_cnt_step(is_4w, cnt_reg))
    return insns


def _emit_loop(genome: Genome, *, is_4w: bool, tag: str, sm120: bool = False) -> list[IRInsn]:
    """Emit loop for selected pipeline_mode using stage-separated double buffering."""
    cnt_reg = 3
    step_mult = 4 if is_4w else 1
    pm = genome.pipeline_mode
    l_stalls = genome.load_stalls
    insns: list[IRInsn] = []

    def _bar_map(bw: int, bx: int, bxds: int) -> dict[str, int]:
        return {
            "HDR0": bw, "HDR1": bw, "QS": bw,
            "X0": bx, "X1": bx,
            "XDS0": bxds, "XDS1": bxds, "XDS2": bxds, "XDS3": bxds,
        }

    def _build_loads(
        kinds: Sequence[str],
        regs: dict[str, int],
        bars: dict[str, int],
        pred: str | None = None,
        stall_map: dict[str, int] | None = None,
        *,
        imm_idx: int = 0,
        ensure_bar_ready: bool = False,
    ) -> list[tuple[str, IRInsn]]:
        idx_map = {k: i for i, k in enumerate(("hdr", "qs", "xq", "xds"))}
        active = [k for k in genome.load_order if k in kinds]
        out_loads: list[tuple[str, IRInsn]] = []
        for pos, k in enumerate(active):
            st = stall_map[k] if stall_map else l_stalls[idx_map[k]]
            if ensure_bar_ready and pos == len(active) - 1:
                st = max(2, st)
            policy = genome.w_cache_policy if k in ("hdr", "qs") else genome.x_cache_policy
            imm = imm_idx * _LDG_ADDR_REG[k][1] * step_mult
            out_loads.append((k, _emit_ldg_slot(k, regs[k], bars[k], st, pred=pred, imm=imm, policy=policy, genome=genome)))
        return out_loads

    def _emit_load_group(
        kinds: Sequence[str],
        regs: dict[str, int],
        bars: dict[str, int],
        pred: str | None = None,
        stall_map: dict[str, int] | None = None,
        *,
        imm_idx: int = 0,
        ensure_bar_ready: bool = False,
    ) -> None:
        for _, l_ins in _build_loads(
            kinds, regs, bars, pred, stall_map, imm_idx=imm_idx, ensure_bar_ready=ensure_bar_ready
        ):
            insns.append(l_ins)

    if pm == "baseline_w_pp":
        # Exact upstream barrier & load structure.
        _emit_load_group(
            ("hdr", "qs", "xq", "xds"),
            {"hdr": 16, "qs": 20, "xq": 30, "xds": 32},
            {"hdr": 1, "qs": 1, "xq": 3, "xds": 4},
            ensure_bar_ready=True,
        )
        insns.extend(_emit_advance(step_mult, is_4w, cnt_reg))
        insns.append(IRInsn(f".{tag}_lp:", "LABEL", "OTHER", label=f".{tag}_lp"))

        _emit_load_group(
            ("hdr", "qs"),
            {"hdr": 24, "qs": 28},
            {"hdr": 2, "qs": 2},
            pred="P1",
            stall_map={"hdr": l_stalls[0], "qs": max(2, l_stalls[1]) if genome == Genome.baseline() else l_stalls[1]},
        )
        insns.extend(_emit_compute_block(genome, 16, 20, 30, 32, _bar_map(1, 3, 4), sm120=sm120))
        insns.append(
            IRInsn(f"    S_BRA .{tag}_done, PRED_NP1, CTRL_ALU(5)", "BRA", "ALU", pred_guard=("P1", True), stall=5, branch_target=f".{tag}_done", is_bra=True)
        )
        _emit_load_group(("xq", "xds"), {"xq": 30, "xds": 32}, {"xq": 3, "xds": 4}, ensure_bar_ready=True)
        insns.extend(_emit_advance(step_mult, is_4w, cnt_reg))

        _emit_load_group(
            ("hdr", "qs"),
            {"hdr": 16, "qs": 20},
            {"hdr": 1, "qs": 1},
            pred="P1",
            stall_map={"hdr": l_stalls[0], "qs": max(2, l_stalls[1]) if genome == Genome.baseline() else l_stalls[1]},
        )
        insns.extend(_emit_compute_block(genome, 24, 28, 30, 32, _bar_map(2, 3, 4), sm120=sm120))
        insns.append(
            IRInsn(f"    S_BRA .{tag}_done, PRED_NP1, CTRL_ALU(5)", "BRA", "ALU", pred_guard=("P1", True), stall=5, branch_target=f".{tag}_done", is_bra=True)
        )
        _emit_load_group(("xq", "xds"), {"xq": 30, "xds": 32}, {"xq": 3, "xds": 4}, ensure_bar_ready=True)
        insns.extend(_emit_advance(step_mult, is_4w, cnt_reg))
        insns.append(IRInsn(f"    S_BRA .{tag}_lp, PRED_PT, CTRL_ALU(5)", "BRA", "ALU", stall=5, branch_target=f".{tag}_lp", is_bra=True))
        insns.append(IRInsn(f".{tag}_done:", "LABEL", "OTHER", label=f".{tag}_done"))
        return insns

    if pm == "x_pp":
        # Double-buffers W (1/2) and X (3/5) across stages; Xds synchronous on bar 4.
        _emit_load_group(
            ("hdr", "qs", "xq", "xds"),
            {"hdr": 16, "qs": 20, "xq": 30, "xds": 32},
            {"hdr": 1, "qs": 1, "xq": 3, "xds": 4},
            ensure_bar_ready=True,
        )
        insns.extend(_emit_advance(step_mult, is_4w, cnt_reg))
        insns.append(IRInsn(f".{tag}_lp:", "LABEL", "OTHER", label=f".{tag}_lp"))

        _emit_load_group(
            ("hdr", "qs", "xq"),
            {"hdr": 24, "qs": 28, "xq": 18},
            {"hdr": 2, "qs": 2, "xq": 5},
            pred="P1",
        )
        insns.extend(_emit_compute_block(genome, 16, 20, 30, 32, _bar_map(1, 3, 4), sm120=sm120))
        insns.append(
            IRInsn(f"    S_BRA .{tag}_done, PRED_NP1, CTRL_ALU(5)", "BRA", "ALU", pred_guard=("P1", True), stall=5, branch_target=f".{tag}_done", is_bra=True)
        )
        _emit_load_group(("xds",), {"xds": 32}, {"xds": 4}, ensure_bar_ready=True)
        insns.extend(_emit_advance(step_mult, is_4w, cnt_reg))

        _emit_load_group(
            ("hdr", "qs", "xq"),
            {"hdr": 16, "qs": 20, "xq": 30},
            {"hdr": 1, "qs": 1, "xq": 3},
            pred="P1",
        )
        insns.extend(_emit_compute_block(genome, 24, 28, 18, 32, _bar_map(2, 5, 4), sm120=sm120))
        insns.append(
            IRInsn(f"    S_BRA .{tag}_done, PRED_NP1, CTRL_ALU(5)", "BRA", "ALU", pred_guard=("P1", True), stall=5, branch_target=f".{tag}_done", is_bra=True)
        )
        _emit_load_group(("xds",), {"xds": 32}, {"xds": 4}, ensure_bar_ready=True)
        insns.extend(_emit_advance(step_mult, is_4w, cnt_reg))
        insns.append(IRInsn(f"    S_BRA .{tag}_lp, PRED_PT, CTRL_ALU(5)", "BRA", "ALU", stall=5, branch_target=f".{tag}_lp", is_bra=True))
        insns.append(IRInsn(f".{tag}_done:", "LABEL", "OTHER", label=f".{tag}_done"))
        return insns

    # wx_xds_pp and wx_xds_pp_split: full 2-stage double buffering for W, X, and Xds within R0..R47.
    if pm == "wx_xds_pp":
        bars_a = {"hdr": 1, "qs": 1, "xq": 3, "xds": 3}
        bars_b = {"hdr": 2, "qs": 2, "xq": 4, "xds": 4}
        cmap_a = _bar_map(1, 3, 3)
        cmap_b = _bar_map(2, 4, 4)
    else:
        bars_a = {"hdr": 1, "qs": 1, "xq": 1, "xds": 3}
        bars_b = {"hdr": 2, "qs": 2, "xq": 2, "xds": 4}
        cmap_a = _bar_map(1, 1, 3)
        cmap_b = _bar_map(2, 2, 4)

    regs_a = {"hdr": 16, "qs": 20, "xq": 30, "xds": 32}
    regs_b = {"hdr": 14, "qs": 28, "xq": 18, "xds": 24}
    unroll = genome.unroll_ptr_stride

    def _emit_stage(
        next_regs: dict[str, int],
        next_bars: dict[str, int],
        curr_regs: dict[str, int],
        curr_cmap: dict[str, int],
        imm_idx: int,
    ) -> None:
        loads = _build_loads(("hdr", "qs", "xq", "xds"), next_regs, next_bars, pred="P1", imm_idx=imm_idx)
        comp = _emit_compute_block(
            genome, curr_regs["hdr"], curr_regs["qs"], curr_regs["xq"], curr_regs["xds"], curr_cmap, sm120=sm120
        )
        lp = genome.load_placement
        if lp == "split_wx_mid":
            w_loads = [l for k, l in loads if k in ("hdr", "qs")]
            x_loads = [l for k, l in loads if k in ("xq", "xds")]
            insns.extend(w_loads)
            insns.extend(comp[:12])
            insns.extend(x_loads)
            insns.extend(comp[12:])
        elif lp == "staggered_2x2":
            insns.extend(l for _, l in loads[:2])
            insns.extend(comp[:8])
            insns.extend(l for _, l in loads[2:])
            insns.extend(comp[8:])
        else:
            insns.extend(l for _, l in loads)
            insns.extend(comp)

    _emit_load_group(("hdr", "qs", "xq", "xds"), regs_a, bars_a, ensure_bar_ready=(unroll == 1))
    if unroll == 1:
        insns.extend(_emit_advance(step_mult, is_4w, cnt_reg))
    else:
        insns.extend(_emit_cnt_step(is_4w, cnt_reg))

    insns.append(IRInsn(f".{tag}_lp:", "LABEL", "OTHER", label=f".{tag}_lp"))
    num_stages = 2 if unroll == 1 else unroll
    for s in range(num_stages):
        is_a = (s % 2) == 0
        curr_r, curr_c = (regs_a, cmap_a) if is_a else (regs_b, cmap_b)
        next_r, next_b = (regs_b, bars_b) if is_a else (regs_a, bars_a)
        imm_idx = 0 if (unroll == 1 or s == num_stages - 1) else (s + 1)
        _emit_stage(next_r, next_b, curr_r, curr_c, imm_idx)
        insns.append(
            IRInsn(f"    S_BRA .{tag}_done, PRED_NP1, CTRL_ALU(5)", "BRA", "ALU", pred_guard=("P1", True), stall=5, branch_target=f".{tag}_done", is_bra=True)
        )
        if unroll == 1:
            insns.extend(_emit_advance(step_mult, is_4w, cnt_reg))
        elif s == num_stages - 2:
            insns.extend(_emit_advance(unroll * step_mult, is_4w, cnt_reg))
        else:
            insns.extend(_emit_cnt_step(is_4w, cnt_reg))
    insns.append(IRInsn(f"    S_BRA .{tag}_lp, PRED_PT, CTRL_ALU(5)", "BRA", "ALU", stall=5, branch_target=f".{tag}_lp", is_bra=True))
    insns.append(IRInsn(f".{tag}_done:", "LABEL", "OTHER", label=f".{tag}_done"))
    return insns


def _emit_kernel_1w(genome: Genome, *, sm120: bool = False) -> list[IRInsn]:
    insns = [
        IRInsn("align 256", "DIRECTIVE", "OTHER"),
        IRInsn("k_matvec_q4_k_q8_1:", "LABEL", "OTHER", label="k_matvec_q4_k_q8_1"),
        IRInsn("    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)", "S2R", "OTHER", (0,), stall=4, wr_bar=0, is_var_latency=True),
        IRInsn("    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)", "S2R", "OTHER", (1,), stall=4, wr_bar=1, is_var_latency=True),
        IRInsn("    S_MOV_C0            R2,  0x178, CTRL_ALU(1)", "MOV", "ALU", (2,), stall=1),
        IRInsn("    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)", "MOV", "ALU", (3,), stall=1),
        IRInsn("    S_MOV_C0            R4,  0x180, CTRL_ALU(1)", "MOV", "ALU", (4,), stall=1),
        IRInsn("    S_MOV_C0            R6,  0x168, CTRL_ALU(1)", "MOV", "ALU", (6,), stall=1),
        IRInsn("    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)", "MOV", "ALU", (7,), stall=1),
        IRInsn("    S_MOV_C0            R8,  0x170, CTRL_ALU(1)", "MOV", "ALU", (8,), stall=1),
        IRInsn("    S_MOV_C0            R9,  0x174, CTRL_ALU(1)", "MOV", "ALU", (9,), stall=1),
        IRInsn("    S_MOV_C0            R12, 0x188, CTRL_ALU(1)", "MOV", "ALU", (12,), stall=1),
        IRInsn("    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)", "MOV", "ALU", (13,), stall=1),
        IRInsn("    S_MOV_I             R21, 1, CTRL_ALU(1)", "MOV", "ALU", (21,), stall=1),
        IRInsn("    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)", "MOV", "ALU", (29,), stall=4),
        IRInsn("    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 2)", "SHF", "ALU", (5,), (0,), stall=2, wait_mask=3),
        IRInsn("    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)", "LOP3", "ALU", (0,), (0,), stall=6),
        IRInsn("    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)", "IMAD", "FMA", (1,), (1, 5), stall=6),
        IRInsn("    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)", "ISETP", "ALU", (), (1, 2), pred_writes=("P0",), stall=13, noyld=0),
        IRInsn("    S_EXIT              PRED_P0, CTRL_ALU(4)", "EXIT", "OTHER", pred_guard=("P0", False), stall=4, is_exit=True),
        IRInsn("    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)", "IMAD.WIDE", "IMAD_WIDE", (6, 7), (1, 4, 6, 7), stall=6),
        IRInsn("    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)", "IMAD", "FMA", (5,), (0,), stall=6),
        IRInsn("    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)", "IMAD.WIDE", "IMAD_WIDE", (10, 11), (5, 6, 7), stall=2),
        IRInsn("    S_SHF_R_U32_I       R5, R3, 1, CTRL_ALU(1)", "SHF", "ALU", (5,), (3,), stall=1),
        IRInsn("    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(6)", "SHF", "ALU", (18,), (0,), stall=6),
        IRInsn("    S_IMAD_I            R5, R18, 8, R5, CTRL_ALU(6)", "IMAD", "FMA", (5,), (18, 5), stall=6),
        IRInsn("    S_IMAD_WIDE_U32_I   R6, R5, 1, R6, CTRL_ALU(6)", "IMAD.WIDE", "IMAD_WIDE", (6, 7), (5, 6, 7), stall=6),
        IRInsn("    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)", "SHF", "ALU", (5,), (0,), stall=1),
        IRInsn("    S_SHL_I R14, R0, 3, CTRL_ALU(6)", "IMAD", "FMA", (14,), (0,), stall=6),
        IRInsn("    S_IMAD_WIDE_U32_I   R8,  R14, 1, R8, CTRL_ALU(1)", "IMAD.WIDE", "IMAD_WIDE", (8, 9), (14, 8, 9), stall=1),
        IRInsn("    S_IMAD_WIDE_U32_I   R12, R5, 16, R12, CTRL_ALU(2)", "IMAD.WIDE", "IMAD_WIDE", (12, 13), (5, 12, 13), stall=2),
        IRInsn("    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)", "SHF", "ALU", (3,), (3,), stall=1),
        IRInsn("    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)", "MOV", "ALU", (2,), stall=1),
        IRInsn("    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)", "MOV", "ALU", (4,), stall=1),
        IRInsn("    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)", "MOV", "ALU", (5,), stall=6),
    ]
    insns.extend(_emit_loop(genome, is_4w=False, tag="q4d1", sm120=sm120))
    for d in (16, 8, 4, 2, 1):
        insns.extend(
            [
                IRInsn(f"    S_SHFL_BFLY     R20, R29, {d}, CTRL_WR_WAIT(1, WB120(2), 4)", "SHFL", "SHFL", (20,), (29,), stall=4, wr_bar=1, is_var_latency=True, has_rd_consumer=True),
                IRInsn("    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)", "FADD", "FMA", (29,), (29, 20), stall=6, wait_mask=2),
            ]
        )
    insns.extend(
        [
            IRInsn("    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)", "ISETP", "ALU", (), (0,), pred_writes=("P0",), stall=13, noyld=0),
            IRInsn("    S_EXIT              PRED_P0, CTRL_ALU(4)", "EXIT", "OTHER", pred_guard=("P0", False), stall=4, is_exit=True),
            IRInsn("    S_MOV_C0            R6,  0x160, CTRL_WAIT(WB120(1), 1)", "MOV", "ALU", (6,), stall=1),
            IRInsn("    S_MOV_C0            R7,  0x164, CTRL_ALU(1)", "MOV", "ALU", (7,), stall=1),
            IRInsn("    S_MOV_C0            R14, 0x184, CTRL_ALU(6)", "MOV", "ALU", (14,), stall=6),
            IRInsn("    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)", "IMAD.WIDE", "IMAD_WIDE", (6, 7), (1, 6, 7), stall=6),
            IRInsn("    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)", "ISETP", "ALU", (), (14,), pred_writes=("P2",), stall=13, noyld=0),
            IRInsn("    S_BRA               .q4d1_st, PRED_P2, CTRL_ALU(5)", "BRA", "ALU", pred_guard=("P2", False), stall=5, branch_target=".q4d1_st", is_bra=True),
            IRInsn("    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)", "LDG.E", "MEMORY", (20,), (6, 7), stall=4, wr_bar=1, is_var_latency=True),
            IRInsn("    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)", "FADD", "FMA", (29,), (29, 20), stall=6, wait_mask=2),
            IRInsn(".q4d1_st:", "LABEL", "OTHER", label=".q4d1_st"),
            IRInsn("    S_STG_E             R6, 0, R29, CTRL_ALU(6)", "STG.E", "MEMORY", (), (6, 7, 29), stall=6),
            IRInsn("    S_EXIT              PRED_PT, CTRL_ALU(5)", "EXIT", "OTHER", stall=5, is_exit=True),
            IRInsn("    S_END_KERNEL", "DIRECTIVE", "OTHER"),
            IRInsn("    S_Q4K_PAD_256", "DIRECTIVE", "OTHER"),
        ]
    )
    return insns


def _emit_kernel_4w(genome: Genome, *, sm120: bool = False) -> list[IRInsn]:
    insns = [
        IRInsn("align 256", "DIRECTIVE", "OTHER"),
        IRInsn("k_matvec_q4_k_q8_1_4w:", "LABEL", "OTHER", label="k_matvec_q4_k_q8_1_4w"),
        IRInsn("    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)", "S2R", "OTHER", (0,), stall=4, wr_bar=0, is_var_latency=True),
        IRInsn("    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)", "S2R", "OTHER", (1,), stall=4, wr_bar=1, is_var_latency=True),
        IRInsn("    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)", "MOV", "ALU", (3,), stall=1),
        IRInsn("    S_MOV_C0            R4,  0x180, CTRL_ALU(1)", "MOV", "ALU", (4,), stall=1),
        IRInsn("    S_MOV_C0            R6,  0x168, CTRL_ALU(1)", "MOV", "ALU", (6,), stall=1),
        IRInsn("    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)", "MOV", "ALU", (7,), stall=1),
        IRInsn("    S_MOV_C0            R8,  0x170, CTRL_ALU(1)", "MOV", "ALU", (8,), stall=1),
        IRInsn("    S_MOV_C0            R9,  0x174, CTRL_ALU(1)", "MOV", "ALU", (9,), stall=1),
        IRInsn("    S_MOV_C0            R12, 0x188, CTRL_ALU(1)", "MOV", "ALU", (12,), stall=1),
        IRInsn("    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)", "MOV", "ALU", (13,), stall=1),
        IRInsn("    S_MOV_I             R21, 1, CTRL_ALU(1)", "MOV", "ALU", (21,), stall=1),
        IRInsn("    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)", "MOV", "ALU", (29,), stall=4),
        IRInsn("    S_SHF_R_U32_I       R23, R0, 5, CTRL_WAIT(3, 2)", "SHF", "ALU", (23,), (0,), stall=2, wait_mask=3),
        IRInsn("    S_LOP3_I            R0,  R0, 31, LOP3_AND, CTRL_ALU(6)", "LOP3", "ALU", (0,), (0,), stall=6),
        IRInsn("    S_SHF_R_U32_I       R22, R3, 8, CTRL_ALU(6)", "SHF", "ALU", (22,), (3,), stall=6),
        IRInsn("    S_ISETP_U32_R       CMP_GE, P0, R23, R22, CTRL_YLD(13)", "ISETP", "ALU", (), (23, 22), pred_writes=("P0",), stall=13, noyld=0),
        IRInsn("    S_BRA               .q4d4_reduce, PRED_P0, CTRL_ALU(5)", "BRA", "ALU", pred_guard=("P0", False), stall=5, branch_target=".q4d4_reduce", is_bra=True),
        IRInsn("    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)", "IMAD.WIDE", "IMAD_WIDE", (6, 7), (1, 4, 6, 7), stall=6),
        IRInsn("    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)", "IMAD", "FMA", (5,), (0,), stall=6),
        IRInsn("    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(2)", "IMAD.WIDE", "IMAD_WIDE", (10, 11), (5, 6, 7), stall=2),
        IRInsn("    S_SHF_R_U32_I       R5, R3, 1, CTRL_ALU(1)", "SHF", "ALU", (5,), (3,), stall=1),
        IRInsn("    S_SHF_R_U32_I       R18, R0, 3, CTRL_ALU(6)", "SHF", "ALU", (18,), (0,), stall=6),
        IRInsn("    S_IMAD_I            R5, R18, 8, R5, CTRL_ALU(6)", "IMAD", "FMA", (5,), (18, 5), stall=6),
        IRInsn("    S_IMAD_WIDE_U32_I   R6, R5, 1, R6, CTRL_ALU(6)", "IMAD.WIDE", "IMAD_WIDE", (6, 7), (5, 6, 7), stall=6),
        IRInsn("    S_IMAD_WIDE_U32_I   R6, R23, 32, R6, CTRL_ALU(1)", "IMAD.WIDE", "IMAD_WIDE", (6, 7), (23, 6, 7), stall=1),
        IRInsn("    S_IMAD_WIDE_U32_I   R10, R23, 128, R10, CTRL_ALU(6)", "IMAD.WIDE", "IMAD_WIDE", (10, 11), (23, 10, 11), stall=6),
        IRInsn("    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)", "SHF", "ALU", (5,), (0,), stall=1),
        IRInsn("    S_SHL_I R14, R0, 3, CTRL_ALU(6)", "IMAD", "FMA", (14,), (0,), stall=6),
        IRInsn("    S_IMAD_I            R14, R23, 256, R14, CTRL_ALU(6)", "IMAD", "FMA", (14,), (23, 14), stall=6),
        IRInsn("    S_IMAD_WIDE_U32_I   R8,  R14, 1, R8, CTRL_ALU(1)", "IMAD.WIDE", "IMAD_WIDE", (8, 9), (14, 8, 9), stall=1),
        IRInsn("    S_IMAD_I            R15, R23, 64, RZ, CTRL_ALU(6)", "IMAD", "FMA", (15,), (23,), stall=6),
        IRInsn("    S_IMAD_I            R15, R5, 16, R15, CTRL_ALU(6)", "IMAD", "FMA", (15,), (5, 15), stall=6),
        IRInsn("    S_IMAD_WIDE_U32_I   R12, R15, 1, R12, CTRL_ALU(2)", "IMAD.WIDE", "IMAD_WIDE", (12, 13), (15, 12, 13), stall=2),
        IRInsn("    S_MOV_R             R3, R23, CTRL_ALU(1)", "MOV", "ALU", (3,), (23,), stall=1),
        IRInsn("    S_MOV_I             R2, 0x4b400000, CTRL_ALU(1)", "MOV", "ALU", (2,), stall=1),
        IRInsn("    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)", "MOV", "ALU", (4,), stall=1),
        IRInsn("    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)", "MOV", "ALU", (5,), stall=6),
    ]
    insns.extend(_emit_loop(genome, is_4w=True, tag="q4d4", sm120=sm120))
    insns.append(IRInsn(".q4d4_reduce:", "LABEL", "OTHER", label=".q4d4_reduce"))
    for d in (16, 8, 4, 2, 1):
        insns.extend(
            [
                IRInsn(f"    S_SHFL_BFLY     R20, R29, {d}, CTRL_WR_WAIT(1, WB120(2), 4)", "SHFL", "SHFL", (20,), (29,), stall=4, wr_bar=1, is_var_latency=True, has_rd_consumer=True),
                IRInsn("    S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)", "FADD", "FMA", (29,), (29, 20), stall=6, wait_mask=2),
            ]
        )
    insns.extend(
        [
            IRInsn("    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)", "ISETP", "ALU", (), (0,), pred_writes=("P0",), stall=13, noyld=0),
            IRInsn("    S_SHL_I             R5, R23, 2, CTRL_ALU(6)", "IMAD", "FMA", (5,), (23,), stall=6),
            IRInsn("    S_STS               R5, 0, R29, CTRL_RD(RB120(4), 4), PRED_P0", "STS", "MEMORY", (), (5, 29), pred_guard=("P0", False), stall=4, has_rd_consumer=True),
            IRInsn("    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)", "BAR", "OTHER", stall=6),
            IRInsn("    S_ISETP_U32_I       CMP_NE, P0, R23, 0, CTRL_YLD(13)", "ISETP", "ALU", (), (23,), pred_writes=("P0",), stall=13, noyld=0),
            IRInsn("    S_EXIT              PRED_P0, CTRL_ALU(4)", "EXIT", "OTHER", pred_guard=("P0", False), stall=4, is_exit=True),
            IRInsn("    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)", "ISETP", "ALU", (), (0,), pred_writes=("P0",), stall=13, noyld=0),
            IRInsn("    S_EXIT              PRED_P0, CTRL_ALU(4)", "EXIT", "OTHER", pred_guard=("P0", False), stall=4, is_exit=True),
            IRInsn("    S_LDS               R20, RZ, 0,  CTRL_WR(0, 1)", "LDS", "MEMORY", (20,), (), stall=1, wr_bar=0, is_var_latency=True),
            IRInsn("    S_LDS               R21, RZ, 4,  CTRL_WR(1, 1)", "LDS", "MEMORY", (21,), (), stall=1, wr_bar=1, is_var_latency=True),
            IRInsn("    S_LDS               R22, RZ, 8,  CTRL_WR(2, 1)", "LDS", "MEMORY", (22,), (), stall=1, wr_bar=2, is_var_latency=True),
            IRInsn("    S_LDS               R23, RZ, 12, CTRL_WR(3, 4)", "LDS", "MEMORY", (23,), (), stall=4, wr_bar=3, is_var_latency=True),
            IRInsn("    S_MOV_C0            R6,  0x160, CTRL_WAIT(WB120(1), 1)", "MOV", "ALU", (6,), stall=1),
            IRInsn("    S_MOV_C0            R7,  0x164, CTRL_ALU(1)", "MOV", "ALU", (7,), stall=1),
            IRInsn("    S_MOV_C0            R14, 0x184, CTRL_ALU(4)", "MOV", "ALU", (14,), stall=4),
            IRInsn("    S_FADD_R            R29, R20, R21, CTRL_WAIT(15, 1)", "FADD", "FMA", (29,), (20, 21), stall=1, wait_mask=15),
            IRInsn("    S_FADD_R            R22, R22, R23, CTRL_ALU(4)", "FADD", "FMA", (22,), (22, 23), stall=4),
            IRInsn("    S_FADD_R            R29, R29, R22, CTRL_ALU(6)", "FADD", "FMA", (29,), (29, 22), stall=6),
            IRInsn("    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)", "IMAD.WIDE", "IMAD_WIDE", (6, 7), (1, 6, 7), stall=6),
            IRInsn("    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)", "ISETP", "ALU", (), (14,), pred_writes=("P2",), stall=13, noyld=0),
            IRInsn("    S_BRA               .q4d4_st, PRED_P2, CTRL_ALU(5)", "BRA", "ALU", pred_guard=("P2", False), stall=5, branch_target=".q4d4_st", is_bra=True),
            IRInsn("    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)", "LDG.E", "MEMORY", (20,), (6, 7), stall=4, wr_bar=1, is_var_latency=True),
            IRInsn("    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)", "FADD", "FMA", (29,), (29, 20), stall=6, wait_mask=2),
            IRInsn(".q4d4_st:", "LABEL", "OTHER", label=".q4d4_st"),
            IRInsn("    S_STG_E             R6, 0, R29, CTRL_ALU(6)", "STG.E", "MEMORY", (), (6, 7, 29), stall=6),
            IRInsn("    S_EXIT              PRED_PT, CTRL_ALU(5)", "EXIT", "OTHER", stall=5, is_exit=True),
            IRInsn("    S_END_KERNEL", "DIRECTIVE", "OTHER"),
            IRInsn("    S_Q4K_PAD_256", "DIRECTIVE", "OTHER"),
        ]
    )
    return insns


def verify_ir_static(ir_insns: list[IRInsn], *, sm120: bool = False) -> list[str]:
    """Verify fixed-latency RAW, wait-before-read, rd_bar, yield/stall, guard, and R<48 on IR."""
    real = [ins for ins in ir_insns if ins.op not in ("LABEL", "DIRECTIVE")]
    label_to_idx: dict[str, int] = {}
    real_idx = 0
    for ins in ir_insns:
        if ins.op == "LABEL" and ins.label:
            label_to_idx[ins.label] = real_idx
        elif ins.op != "DIRECTIVE":
            real_idx += 1

    errors: list[str] = []
    n = len(real)

    def succs(i: int) -> list[int]:
        ins = real[i]
        if ins.is_exit and (ins.pred_guard is None):
            return []
        out: list[int] = []
        if ins.is_bra:
            assert ins.branch_target is not None
            tgt = label_to_idx[ins.branch_target]
            out.append(tgt)
            if ins.pred_guard is not None and i + 1 < n:
                out.append(i + 1)
            return out
        if i + 1 < n:
            out.append(i + 1)
        return out

    # 1. Register ceiling (<46 leaves SM86's top 2 hardware GPRs free under regs=48) and stall/yield legality.
    for i, ins in enumerate(real):
        for r in ins.dsts + ins.srcs:
            if r != 255 and not (0 <= r < 46):
                errors.append(f"REG_CAP:{i}:R{r}")
        if (ins.stall >= 12 or (sm120 and ins.stall == 0)) and ins.noyld == 1:
            errors.append(f"ILLEGAL_STALL_YIELD:{i}:{ins.op}:stall={ins.stall}:noyld={ins.noyld}")
        if ins.is_var_latency and ins.wr_bar >= 7:
            errors.append(f"MISSING_WR_BAR:{i}:{ins.op}")
        bmask = (1 << ins.wr_bar if ins.wr_bar < 7 else 0) | (1 << ins.rd_bar if ins.rd_bar < 7 else 0)
        if bmask and ins.stall < 2:
            for t in succs(i):
                if real[t].wait_mask & bmask:
                    errors.append(f"BAR_VISIBILITY:{i}->{t}:stall={ins.stall}<2")

    # 2. Fixed-latency RAW & ISETP->@P guard distance.
    max_req = 13
    for w in range(n):
        wins = real[w]
        if wins.is_var_latency or not wins.dsts:
            if not wins.pred_writes:
                continue
        if wins.is_var_latency:
            continue
        for reg in set(wins.dsts):
            best: dict[tuple[int, bool], int] = {}
            q: deque[tuple[int, int, bool]] = deque()
            for t in succs(w):
                if wins.stall < 8:
                    st = (t, wins.pred_guard is not None)
                    best[st] = wins.stall
                    q.append((t, wins.stall, wins.pred_guard is not None))
            while q:
                c, cyc, gvalid = q.popleft()
                if best.get((c, gvalid), 99) < cyc:
                    continue
                cins = real[c]
                excl = bool(
                    gvalid
                    and wins.pred_guard
                    and cins.pred_guard
                    and wins.pred_guard[0] == cins.pred_guard[0]
                    and wins.pred_guard[1] != cins.pred_guard[1]
                )
                if not excl and reg in cins.srcs:
                    req = _required_latency(wins.pipe, cins.pipe, sm120=sm120)
                    if req is None:
                        errors.append(f"UNKNOWN_PIPE:{wins.op}->{cins.op}")
                    elif cyc < req:
                        errors.append(f"RAW:{w}({wins.op})->{c}({cins.op}):R{reg}:{cyc}<{req}")
                if reg in cins.dsts and cins.pred_guard is None:
                    continue
                ngv = gvalid and not (wins.pred_guard and wins.pred_guard[0] in cins.pred_writes)
                ncyc = cyc + cins.stall
                if ncyc < 8:
                    for t in succs(c):
                        st = (t, ngv)
                        if ncyc < best.get(st, 8):
                            best[st] = ncyc
                            q.append((t, ncyc, ngv))

        # Predicate guard distance (>= 13 on SM120, check on both for safety).
        for pwrite in wins.pred_writes:
            best_p: dict[int, int] = {}
            qp: deque[int] = deque()
            for t in succs(w):
                if wins.stall < max_req:
                    best_p[t] = wins.stall
                    qp.append(t)
            while qp:
                c = qp.popleft()
                cyc = best_p[c]
                cins = real[c]
                if cins.pred_guard and cins.pred_guard[0] == pwrite and cyc < 13:
                    errors.append(f"SHORT_GUARD:{w}->{c}:{pwrite}:{cyc}<13")
                if pwrite in cins.pred_writes and cins.pred_guard is None:
                    continue
                ncyc = cyc + cins.stall
                if ncyc < max_req:
                    for t in succs(c):
                        if ncyc < best_p.get(t, max_req):
                            best_p[t] = ncyc
                            qp.append(t)

    # 3. Wait-before-read for write barriers + rd_bar before address overwrite.
    for w in range(n):
        wins = real[w]
        if wins.wr_bar < 7 and wins.dsts:
            bbit = 1 << wins.wr_bar
            for reg in set(wins.dsts):
                vis: set[tuple[int, bool]] = set()
                qw: deque[tuple[int, bool]] = deque()
                for t in succs(w):
                    st = (t, wins.pred_guard is not None)
                    vis.add(st)
                    qw.append(st)
                while qw:
                    c, gv = qw.popleft()
                    cins = real[c]
                    if cins.wait_mask & bbit:
                        continue
                    excl = bool(
                        gv
                        and wins.pred_guard
                        and cins.pred_guard
                        and wins.pred_guard[0] == cins.pred_guard[0]
                        and wins.pred_guard[1] != cins.pred_guard[1]
                    )
                    if not excl and reg in cins.srcs:
                        errors.append(f"MISSING_WAIT:B{wins.wr_bar}:{w}->{c}:R{reg}")
                        continue
                    if reg in cins.dsts and cins.pred_guard is None:
                        continue
                    ngv = gv and not (wins.pred_guard and wins.pred_guard[0] in cins.pred_writes)
                    for t in succs(c):
                        st = (t, ngv)
                        if st not in vis:
                            vis.add(st)
                            qw.append(st)

        if sm120 and wins.rd_bar < 7 and wins.srcs:
            rbit = 1 << wins.rd_bar
            for reg in set(wins.srcs):
                vis_r: set[tuple[int, bool]] = set()
                qr: deque[tuple[int, bool]] = deque()
                for t in succs(w):
                    st = (t, wins.pred_guard is not None)
                    vis_r.add(st)
                    qr.append(st)
                while qr:
                    c, gv = qr.popleft()
                    cins = real[c]
                    if cins.wait_mask & rbit:
                        continue
                    excl = bool(
                        gv
                        and wins.pred_guard
                        and cins.pred_guard
                        and wins.pred_guard[0] == cins.pred_guard[0]
                        and wins.pred_guard[1] != cins.pred_guard[1]
                    )
                    if not excl and reg in cins.dsts:
                        errors.append(f"RD_RACE:B{wins.rd_bar}:{w}->{c}:R{reg}")
                        continue
                    ngv = gv and not (wins.pred_guard and wins.pred_guard[0] in cins.pred_writes)
                    for t in succs(c):
                        st = (t, ngv)
                        if st not in vis_r:
                            vis_r.add(st)
                            qr.append(st)

    return sorted(set(errors))


def render_candidate_asm(genome: Genome, *, sm120: bool = False) -> tuple[str, list[IRInsn], list[IRInsn]]:
    """Render candidate_kernels.asm source for 1w and 4w alongside their IR."""
    k1 = _emit_kernel_1w(genome, sm120=sm120)
    k4 = _emit_kernel_4w(genome, sm120=sm120)
    lines = [HEADER_PREAMBLE]
    lines.extend(ins.line for ins in k1)
    lines.append("")
    lines.extend(ins.line for ins in k4)
    lines.append("")
    lines.append("sass_kernels_end:")
    return "\n".join(lines) + "\n", k1, k4


def _parse_elf64_rodata_and_syms(obj_path: Path) -> tuple[bytes, dict[str, tuple[int, int]]]:
    data = obj_path.read_bytes()
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    secs = []
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_name, sh_type, _, _, sh_offset, sh_size, sh_link, _, _, sh_entsize = struct.unpack_from(
            "<IIQQQQIIQQ", data, off
        )
        secs.append((idx, sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize))
    _, _, _, shstr_off, shstr_sz, _, _ = secs[e_shstrndx]
    shstr = data[shstr_off : shstr_off + shstr_sz]

    def _name(pos: int) -> str:
        end = shstr.find(b"\x00", pos)
        return shstr[pos:end].decode("utf-8", errors="replace")

    rodata_entry = next(s for s in secs if _name(s[1]) == ".rodata")
    rodata_idx, _, _, ro_off, ro_sz, _, _ = rodata_entry
    rodata = data[ro_off : ro_off + ro_sz]

    sym_entry = next(s for s in secs if s[2] == 2)
    _, _, _, sym_off, sym_sz, str_link, entsz = sym_entry
    _, _, _, str_off, str_sz, _, _ = secs[str_link]
    strtab = data[str_off : str_off + str_sz]
    syms: list[tuple[int, str]] = []
    step = entsz or 24
    for i in range(sym_sz // step):
        st_name, st_info, _, st_shndx, st_value, _ = struct.unpack_from("<IBBHQQ", data, sym_off + i * step)
        if st_shndx == rodata_idx and st_name and (st_info >> 4) == 1:
            end = strtab.find(b"\x00", st_name)
            syms.append((st_value, strtab[st_name:end].decode("utf-8", errors="replace")))
    syms.sort()

    k_entries = [(off, nm) for off, nm in syms if nm.startswith("k_")]
    ranges: dict[str, tuple[int, int]] = {}
    for i, (start, nm) in enumerate(k_entries):
        end = k_entries[i + 1][0] if i + 1 < len(k_entries) else len(rodata)
        for soff, snm in syms:
            if start < soff < end and snm == "sass_kernels_end":
                end = soff
                break
        ranges[nm] = (start, end)
    return rodata, ranges


def assemble_candidate(
    genome: Genome,
    out_dir: Path,
    *,
    sm120: bool = False,
    nasm_path: Path | None = None,
) -> tuple[bool, Path | None, dict[str, bytes] | None, str, str]:
    """Run static IR check + NASM assembly and return (ok, obj_path, slices, sha256, reason)."""
    asm_src, k1, k4 = render_candidate_asm(genome, sm120=sm120)
    errs = verify_ir_static(k1, sm120=sm120) + verify_ir_static(k4, sm120=sm120)
    if errs:
        return False, None, None, "", f"ir_static:{','.join(errs[:4])}"

    out_dir.mkdir(parents=True, exist_ok=True)
    asm_path = out_dir / "candidate_kernels.asm"
    obj_path = out_dir / "candidate_kernels.o"
    asm_path.write_text(asm_src, encoding="utf-8")

    nasm = nasm_path or find_tool("nasm", "NASM_EXE")
    cmd = [
        str(nasm),
        "-Werror",
        "-f",
        "elf64",
        "-I",
        f"{DENSE_DIR}/",
        "-I",
        f"{HTTP_SERVER_DIR}/",
        "-I",
        f"{SHARED_DIR}/",
    ]
    if sm120:
        cmd.append("-DSASS_SM120")
    cmd.extend(["-o", str(obj_path), str(asm_path)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return False, None, None, "", f"nasm_fail:{res.stderr.strip()[:200]}"

    rodata, ranges = _parse_elf64_rodata_and_syms(obj_path)
    slices = {name: rodata[s:e] for name, (s, e) in ranges.items()}
    sha = hashlib.sha256(rodata).hexdigest()
    return True, obj_path, slices, sha, "ok"
