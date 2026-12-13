#!/usr/bin/env python3
"""Unit tests for Stage B fixed-latency GPR RAW checker (SM86 and SM120)."""

import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from paths import ARTIFACTS_DIR, LLM_ASM_DIR  # noqa: E402

LLM_DENSE_DIR = LLM_ASM_DIR / "00-engine" / "kernels" / "sm86" / "dense"
if str(LLM_DENSE_DIR) not in sys.path:
    sys.path.insert(0, str(LLM_DENSE_DIR))

import audit_sass  # type: ignore  # noqa: E402
from check_fixed_latency import check_fixed_latency  # noqa: E402


def _set_stall(raw: bytearray, pc: int, new_stall: int) -> None:
    hi = int.from_bytes(raw[pc + 8 : pc + 16], "little")
    hi = (hi & ~(0xF << 41)) | ((new_stall & 0xF) << 41)
    raw[pc + 8 : pc + 16] = hi.to_bytes(8, "little")


class FixedLatencyTests(unittest.TestCase):
    def _load(self, name: str):
        raw = bytearray((ARTIFACTS_DIR / f"{name}.bin").read_bytes())
        dis = (ARTIFACTS_DIR / f"{name}.dis").read_text(encoding="utf-8")
        insns = audit_sass.parse_disassembly(dis)
        return raw, insns

    def test_cross_platform_import(self):
        import os
        import re
        from paths import resolve_llm_asm_dir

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

    def test_strip_pad120_caught_on_sm120_allowed_on_sm86(self):
        raw, insns = self._load("k_matvec_q4_k_q8_1_4w_sm120")
        for pc in (0x350, 0x580, 0x7B0):
            self.assertIn("IADD3 R3", insns[pc])
            _set_stall(raw, pc, 4)

        v_sm120 = check_fixed_latency(insns, bytes(raw), 0, len(raw), sm120=True)
        self.assertEqual(len(v_sm120), 3)
        self.assertEqual(
            [(w, c, r, cyc, req) for (w, c, r, cyc, req, _) in v_sm120],
            [
                (0x350, 0x360, 3, 4, 5),
                (0x580, 0x590, 3, 4, 5),
                (0x7B0, 0x7C0, 3, 4, 5),
            ],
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
            [
                (0x7F0, 0x800, 29, 1, 5),
                (0x810, 0x820, 29, 1, 5),
                (0x830, 0x840, 29, 1, 5),
                (0x850, 0x860, 29, 1, 5),
            ],
        )

    def test_unknown_pipe_fails_closed(self):
        insns = {
            0x00: "IADD3 R4, PT, PT, R1, 0x1, RZ",
            0x10: "MUFU.RCP R5, R4",
            0x20: "EXIT",
        }
        raw = bytearray(48)
        for pc, wr in ((0x00, 7), (0x10, 7), (0x20, 7)):
            hi = (1 << 41) | (wr << 46)
            raw[pc + 8 : pc + 16] = hi.to_bytes(8, "little")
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
        insns = {
            0x00: "@P2 IADD3 R4, PT, PT, R1, 0x1, RZ",
            0x10: "@!P2 IADD3 R5, PT, PT, R4, 0x2, RZ",
            0x20: "EXIT",
        }
        raw = bytearray(48)
        for pc in (0x00, 0x10, 0x20):
            hi = (1 << 41) | (7 << 46)
            raw[pc + 8 : pc + 16] = hi.to_bytes(8, "little")
        _set_stall(raw, 0x20, 5)
        self.assertEqual(check_fixed_latency(insns, bytes(raw), 0, len(raw), sm120=True), [])


if __name__ == "__main__":
    unittest.main()
