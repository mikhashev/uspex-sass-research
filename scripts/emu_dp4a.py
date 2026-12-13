#!/usr/bin/env python3
"""DP4A Q4_K x Q8_1 CPU emulator wrapper (extending sass_emu.py with op_IDP) + FP64 oracle."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

from paths import QWEN35_TESTS_DIR

if str(QWEN35_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(QWEN35_TESTS_DIR))

import sass_emu  # type: ignore


def _op_IDP(self, w, m, o, g, mask, ins):
    """Emulate IDP.4A.S8.S8 Rd, Ra, Rb, Rc (signed 8-bit 4-way dot + accumulate)."""
    assert "4A" in m and m.count("S8") >= 2, ins.text
    a = self.src(w, o[1]).view(np.int8).reshape(sass_emu.WARP, 4).astype(np.int32)
    b = self.src(w, o[2]).view(np.int8).reshape(sass_emu.WARP, 4).astype(np.int32)
    c = self.src(w, o[3]).view(np.int32)
    res = ((a * b).sum(axis=1, dtype=np.int32) + c).view(sass_emu.U32)
    self.setr(w, o[0], res, g)


sass_emu.Cta.op_IDP = _op_IDP


def pack_q4_k_planar(M: int, K: int, blocks: list[tuple[np.float16, np.float16, np.ndarray, np.ndarray, np.ndarray]]) -> bytes:
    """Pack M*n_blks synthetic GGML Q4_K blocks into dense planar device layout (160 B/block).

    Each block tuple is (d_f16, dmin_f16, sc[8] uint8 0..63, m[8] uint8 0..63, qs[128] uint8).
    Matches `gguf_loader.asm:1051-1099` (`pack_q4k_row`):
      row[0 : K/2]           = concatenated qs[128] across n_blks
      row[K/2 : K/2 + 32*nb] = 4 x 8B groups/block: <HHBBBB(d, dmin, sc[2c], sc[2c+1], m[2c], m[2c+1])
    """
    n_blks = K // 256
    assert len(blocks) == M * n_blks
    out = bytearray(M * n_blks * 160)
    hdr_off_in_row = K // 2
    for row in range(M):
        row_base = row * n_blks * 160
        for blk in range(n_blks):
            d_f16, dmin_f16, sc, m, qs = blocks[row * n_blks + blk]
            out[row_base + blk * 128 : row_base + (blk + 1) * 128] = bytes(qs.astype(np.uint8).tobytes())
            d_u16 = int(np.float16(d_f16).view(np.uint16))
            dmin_u16 = int(np.float16(dmin_f16).view(np.uint16))
            for c in range(4):
                off = row_base + hdr_off_in_row + blk * 32 + c * 8
                struct.pack_into(
                    "<HHBBBB",
                    out,
                    off,
                    d_u16,
                    dmin_u16,
                    int(sc[2 * c]) & 0x3F,
                    int(sc[2 * c + 1]) & 0x3F,
                    int(m[2 * c]) & 0x3F,
                    int(m[2 * c + 1]) & 0x3F,
                )
    return bytes(out)


def pack_q8_1_paired(xq_s8: np.ndarray, d_x: np.ndarray, s_x8: np.ndarray) -> tuple[bytes, bytes]:
    """Pack Q8_1 activations into `Q8_PAIR_OFFSET` layout (`kernels_q4k_dp4a_sm86.asm:41-50`)."""
    K = len(xq_s8)
    assert K % 256 == 0
    packed_xq = bytearray(K)
    for idx in range(K):
        p = (idx & 0xFFFFFFC3) | ((idx >> 3) & 4)
        p = p + ((idx & 0x1C) * 2)
        packed_xq[p] = int(xq_s8[idx]) & 0xFF
    n_q8_blks = K // 32
    xds = bytearray(n_q8_blks * 8)
    for b in range(n_q8_blks):
        struct.pack_into("<ff", xds, b * 8, float(np.float32(d_x[b])), float(np.float32(s_x8[b])))
    return bytes(packed_xq), bytes(xds)


def ref_matvec_q4_k_q8_1_fp64(
    M: int,
    K: int,
    blocks: list[tuple[np.float16, np.float16, np.ndarray, np.ndarray, np.ndarray]],
    xq_s8: np.ndarray,
    d_x: np.ndarray,
    s_x8: np.ndarray,
    y_init: np.ndarray | None = None,
) -> np.ndarray:
    """Exact FP64 reference matching GGML Q4_K x Q8_1 block-wise formula."""
    n_blks = K // 256
    xq_i64 = xq_s8.astype(np.int64)
    out = np.zeros(M, dtype=np.float64)
    for row in range(M):
        acc = 0.0
        for blk in range(n_blks):
            d_f16, dmin_f16, sc, m, qs = blocks[row * n_blks + blk]
            d = float(np.float32(d_f16))
            dmin = float(np.float32(dmin_f16))
            blk_base = blk * 256
            for c in range(4):
                qs_c = qs[c * 32 : (c + 1) * 32]
                q_lo = (qs_c & 0x0F).astype(np.int64)
                q_hi = (qs_c >> 4).astype(np.int64)
                x_lo = xq_i64[blk_base + c * 64 : blk_base + c * 64 + 32]
                x_hi = xq_i64[blk_base + c * 64 + 32 : blk_base + c * 64 + 64]

                qb0 = blk * 8 + 2 * c
                qb1 = qb0 + 1
                dx0, sx0 = float(np.float32(d_x[qb0])), float(np.float32(s_x8[qb0]))
                dx1, sx1 = float(np.float32(d_x[qb1])), float(np.float32(s_x8[qb1]))

                dot0 = float(np.sum(q_lo * x_lo))
                dot1 = float(np.sum(q_hi * x_hi))
                # s_x8 stores (sum of 32 x_fp32) * 0.125 = sum_x / 8, and m_q4k applies to sum_x = 8 * s_x8
                acc += d * float(sc[2 * c]) * dx0 * dot0 + d * float(sc[2 * c + 1]) * dx1 * dot1
                acc -= dmin * (float(m[2 * c]) * 8.0 * sx0 + float(m[2 * c + 1]) * 8.0 * sx1)
        if y_init is not None:
            acc += float(y_init[row])
        out[row] = acc
    return out.astype(np.float32)


def run_kernel_emu(
    dis_path: Path,
    kernel_name: str,
    M: int,
    K: int,
    w_bytes: bytes,
    xq_bytes: bytes,
    xds_bytes: bytes,
    add_res: int = 0,
    y_init: np.ndarray | None = None,
    canary_floats: int = 64,
) -> tuple[np.ndarray, bool]:
    """Run assembled SASS kernel in `sass_emu`, guarding `y` with before/after canaries."""
    k = sass_emu.Kernels(str(dis_path))
    k.syms = {kernel_name: 0}
    mem = sass_emu.Memory()

    def _alloc_bytes(blob: bytes) -> int:
        va = mem.alloc(len(blob))
        mem.write(va, blob)
        return va

    canary = np.full(canary_floats, np.uint32(0xDEADBEEF), dtype=np.uint32).tobytes()
    y_data = (np.zeros(M, dtype=np.float32) if y_init is None else y_init.astype(np.float32)).tobytes()
    y_buf_va = _alloc_bytes(canary + y_data + canary)
    y_va = y_buf_va + len(canary)

    w_va = _alloc_bytes(w_bytes)
    xq_va = _alloc_bytes(xq_bytes)
    xds_va = _alloc_bytes(xds_bytes)

    row_stride = (K // 256) * 160
    params = struct.pack("<QQQIIIIQ", y_va, w_va, xq_va, M, K, row_stride, add_res, xds_va)

    is_4w = kernel_name.endswith("_4w")
    grid_x = M if is_4w else (M + 3) // 4
    k.launch(kernel_name, grid=(grid_x, 1, 1), block=128, params=params, mem=mem, shmem=0x400, regs=48)

    full_y = mem.get(y_buf_va, np.uint32, 2 * canary_floats + M)
    pre_ok = np.array_equal(full_y[:canary_floats], np.full(canary_floats, 0xDEADBEEF, dtype=np.uint32))
    post_ok = np.array_equal(full_y[canary_floats + M :], np.full(canary_floats, 0xDEADBEEF, dtype=np.uint32))
    y_out = full_y[canary_floats : canary_floats + M].view(np.float32)
    return y_out, bool(pre_ok and post_ok)
