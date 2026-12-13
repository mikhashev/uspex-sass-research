#!/usr/bin/env python3
"""Unit tests for fixed-latency GPR RAW and wait-before-read checkers (SM86 and SM120)."""

import os
import re
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from paths import ARTIFACTS_DIR, LLM_ASM_DIR, resolve_llm_asm_dir  # noqa: E402

LLM_DENSE_DIR = LLM_ASM_DIR / "00-engine" / "kernels" / "sm86" / "dense"
if str(LLM_DENSE_DIR) not in sys.path:
    sys.path.insert(0, str(LLM_DENSE_DIR))

import audit_sass  # type: ignore  # noqa: E402
from check_fixed_latency import check_fixed_latency, check_wait_before_read  # noqa: E402


def _set_stall(raw: bytearray, pc: int, new_stall: int) -> None:
    hi = int.from_bytes(raw[pc + 8 : pc + 16], "little")
    hi = (hi & ~(0xF << 41)) | ((new_stall & 0xF) << 41)
    raw[pc + 8 : pc + 16] = hi.to_bytes(8, "little")


def _set_wr_bar(raw: bytearray, pc: int, new_bar: int) -> None:
    hi = int.from_bytes(raw[pc + 8 : pc + 16], "little")
    hi = (hi & ~(0x7 << 46)) | ((new_bar & 0x7) << 46)
    raw[pc + 8 : pc + 16] = hi.to_bytes(8, "little")


def _set_wait_mask(raw: bytearray, pc: int, new_mask: int) -> None:
    hi = int.from_bytes(raw[pc + 8 : pc + 16], "little")
    hi = (hi & ~(0x3F << 52)) | ((new_mask & 0x3F) << 52)
    raw[pc + 8 : pc + 16] = hi.to_bytes(8, "little")


class FixedLatencyTests(unittest.TestCase):
    def _load(self, name: str):
        raw = bytearray((ARTIFACTS_DIR / f"{name}.bin").read_bytes())
        dis = (ARTIFACTS_DIR / f"{name}.dis").read_text(encoding="utf-8")
        insns = audit_sass.parse_disassembly(dis)
        return raw, insns

    def test_cross_platform_import(self):
        for py_file in SCRIPTS_DIR.glob("*.py"):
            txt = py_file.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"[A-Za-z]:\\Users\\|[A-Za-z]:/Users/", txt), f"Hardcoded user path in {py_file.name}")
        old = os.environ.get("LLM_ASM_DIR")
        try:
            os.environ["LLM_ASM_DIR"] = str(LLM_ASM_DIR)
            self.assertEqual(resolve_llm_asm_dir(), LLM_ASM_DIR.resolve())
        finally:
            if old is None:
                os.environ.pop("LLM_ASM_DIR", None)
            else:
                os.environ["LLM_ASM_DIR"] = old
        self.assertTrue(LLM_DENSE_DIR.is_dir(), f"Missing {LLM_DENSE_DIR}; set LLM_ASM_DIR if needed")
        self.assertTrue(ARTIFACTS_DIR.is_dir())

    def test_baselines_pass_cleanly(self):
        for kname in ("k_matvec_q4_k_q8_1_4w", "k_matvec_q4_k_q8_1"):
            raw86, ins86 = self._load(f"{kname}_sm86")
            self.assertEqual(check_fixed_latency(ins86, bytes(raw86), 0, len(raw86), sm120=False), [])

            raw120, ins120 = self._load(f"{kname}_sm120")
            self.assertEqual(check_fixed_latency(ins120, bytes(raw120), 0, len(raw120), sm120=True), [])

    def test_wait_before_read_baselines_pass(self):
        for kname in ("k_matvec_q4_k_q8_1_4w", "k_matvec_q4_k_q8_1"):
            for arch in ("sm86", "sm120"):
                raw, insns = self._load(f"{kname}_{arch}")
                self.assertEqual(check_wait_before_read(insns, bytes(raw), 0, len(raw)), [], f"{kname}_{arch}")

    def test_wait_before_read_catches_all_barrier_mutations(self):
        # SM120: 0x2f0 LDG.E.64 R30 (wr=3) -> 0x3e0 IDP.4A.S8.S8 (wait=B3)
        # SM86:  0x270 LDG.E.64 R30 (wr=3) -> 0x360 IDP.4A.S8.S8 (wait=B3)
        cases = (
            ("k_matvec_q4_k_q8_1_4w_sm120", 0x2F0, 0x3E0),
            ("k_matvec_q4_k_q8_1_4w_sm86", 0x270, 0x360),
        )
        for name, w_pc, c_pc in cases:
            base_raw, insns = self._load(name)
            self.assertIn("LDG.E.64 R30", insns[w_pc])
            orig_wb = (int.from_bytes(base_raw[w_pc + 8 : w_pc + 16], "little") >> 46) & 7
            orig_wait = (int.from_bytes(base_raw[c_pc + 8 : c_pc + 16], "little") >> 52) & 0x3F
            self.assertTrue(orig_wait & (1 << orig_wb), f"{name}: expected wait bit B{orig_wb} at 0x{c_pc:x}")

            # 1) Clear wait bit on consumer
            r1 = bytearray(base_raw)
            _set_wait_mask(r1, c_pc, orig_wait & ~(1 << orig_wb))
            v1 = check_wait_before_read(insns, bytes(r1), 0, len(r1))
            self.assertTrue(any(w == w_pc and c == c_pc and kind.startswith("MISSING_WAIT:") for w, c, _, _, kind in v1), (name, v1))

            # 2) Move wait to wrong barrier bit
            wrong_bar = (orig_wb + 1) % 6
            r2 = bytearray(base_raw)
            _set_wait_mask(r2, c_pc, (orig_wait & ~(1 << orig_wb)) | (1 << wrong_bar))
            v2 = check_wait_before_read(insns, bytes(r2), 0, len(r2))
            self.assertTrue(any(w == w_pc and c == c_pc and kind.startswith("MISSING_WAIT:") for w, c, _, _, kind in v2), (name, v2))

            # 3) Move writer wr barrier to wrong barrier
            r3 = bytearray(base_raw)
            _set_wr_bar(r3, w_pc, wrong_bar)
            v3 = check_wait_before_read(insns, bytes(r3), 0, len(r3))
            self.assertTrue(any(w == w_pc and kind.startswith(f"MISSING_WAIT:B{wrong_bar}:") for w, _, _, _, kind in v3), (name, v3))

            # 4) Strip writer barrier altogether (wr=7)
            r4 = bytearray(base_raw)
            _set_wr_bar(r4, w_pc, 7)
            v4 = check_wait_before_read(insns, bytes(r4), 0, len(r4))
            self.assertTrue(any(w == w_pc and kind.startswith("MISSING_WR_BARRIER:") for w, _, _, _, kind in v4), (name, v4))

    def test_strip_pad120_caught_on_sm120_allowed_on_sm86(self):
        raw, insns = self._load("k_matvec_q4_k_q8_1_4w_sm120")
        for pc in (0x350, 0x580, 0x7B0):
            self.assertIn("IADD3 R3", insns[pc])
            _set_stall(raw, pc, 4)

        v_sm120 = check_fixed_latency(insns, bytes(raw), 0, len(raw), sm120=True)
        self.assertEqual(len(v_sm120), 3)
        self.assertEqual(
            [(w, c, r, cyc, req) for (w, c, r, cyc, req, _) in v_sm120],
            [(0x350, 0x360, 3, 4, 5), (0x580, 0x590, 3, 4, 5), (0x7B0, 0x7C0, 3, 4, 5)],
        )
        self.assertEqual(check_fixed_latency(insns, bytes(raw), 0, len(raw), sm120=False), [])

    def test_fadd_to_shfl_short_stall_caught(self):
        raw, insns = self._load("k_matvec_q4_k_q8_1_4w_sm120")
        for pc in (0x7F0, 0x810, 0x830, 0x850):
            self.assertIn("FADD R29", insns[pc])
            _set_stall(raw, pc, 1)

        v_sm120 = check_fixed_latency(insns, bytes(raw), 0, len(raw), sm120=True)
        shfl_v = [item for item in v_sm120 if item[5] == "FMA->SHFL"]
        self.assertEqual(
            [(w, c, r, cyc, req) for (w, c, r, cyc, req, _) in shfl_v],
            [(0x7F0, 0x800, 29, 1, 5), (0x810, 0x820, 29, 1, 5), (0x830, 0x840, 29, 1, 5), (0x850, 0x860, 29, 1, 5)],
        )

    def test_sm86_tightened_floors(self):
        # FADD -> SHFL (6), IMAD.WIDE -> IMAD.WIDE (6), and FADD -> STG.E (6) on SM86
        raw, insns = self._load("k_matvec_q4_k_q8_1_4w_sm86")
        self.assertIn("IMAD.WIDE.U32 R6", insns[0x170])
        self.assertIn("FADD R29", insns[0x770])
        self.assertIn("FADD R29", insns[0x960])
        _set_stall(raw, 0x170, 4)
        _set_stall(raw, 0x770, 4)
        _set_stall(raw, 0x960, 4)
        v = check_fixed_latency(insns, bytes(raw), 0, len(raw), sm120=False)
        self.assertTrue(any(w == 0x170 and c == 0x180 and req == 6 for w, c, _, cyc, req, _ in v if cyc == 4), v)
        self.assertTrue(any(w == 0x770 and req == 6 and k == "FMA->SHFL" for w, _, _, cyc, req, k in v if cyc == 4), v)
        self.assertTrue(any(w == 0x960 and req == 6 and k == "FMA->MEMORY" for w, _, _, cyc, req, k in v if cyc == 4), v)

    def test_unknown_pipe_fails_closed(self):
        insns = {0x00: "IADD3 R4, PT, PT, R1, 0x1, RZ", 0x10: "MUFU.RCP R5, R4", 0x20: "EXIT"}
        raw = bytearray(48)
        for pc in (0x00, 0x10, 0x20):
            raw[pc + 8 : pc + 16] = ((1 << 41) | (7 << 46)).to_bytes(8, "little")
        v = check_fixed_latency(insns, bytes(raw), 0, len(raw), sm120=True)
        self.assertEqual(len(v), 1)
        self.assertEqual(v[0][:5], (0x00, 0x10, 4, 1, -1))
        self.assertEqual(v[0][5], "UNKNOWN_PIPE:IADD3->MUFU.RCP")

    def test_short_fma_and_imad_wide_caught(self):
        raw, insns = self._load("k_matvec_q4_k_q8_1_4w_sm120")
        self.assertIn("FFMA R36", insns[0x4E0])
        _set_stall(raw, 0x4E0, 3)
        v = check_fixed_latency(insns, bytes(raw), 0, len(raw), sm120=True)
        self.assertTrue(any(item[:5] == (0x4E0, 0x4F0, 36, 3, 4) for item in v), v)

        raw2, insns2 = self._load("k_matvec_q4_k_q8_1_4w_sm120")
        self.assertIn("IMAD.WIDE.U32 R12", insns2[0x280])
        for pc in range(0x280, 0x300, 16):
            _set_stall(raw2, pc, 0)
        _set_stall(raw2, 0x280, 4)
        v2 = check_fixed_latency(insns2, bytes(raw2), 0, len(raw2), sm120=True)
        self.assertTrue(
            any(w == 0x280 and c == 0x300 and r in (12, 13) and cyc == 4 and req == 5 for w, c, r, cyc, req, _ in v2),
            v2,
        )

    def test_exclusive_predicates_not_flagged(self):
        insns = {0x00: "@P2 IADD3 R4, PT, PT, R1, 0x1, RZ", 0x10: "@!P2 IADD3 R5, PT, PT, R4, 0x2, RZ", 0x20: "EXIT"}
        raw = bytearray(48)
        for pc in (0x00, 0x10, 0x20):
            raw[pc + 8 : pc + 16] = ((1 << 41) | (7 << 46)).to_bytes(8, "little")
        _set_stall(raw, 0x20, 5)
        self.assertEqual(check_fixed_latency(insns, bytes(raw), 0, len(raw), sm120=True), [])


if __name__ == "__main__":
    unittest.main()
