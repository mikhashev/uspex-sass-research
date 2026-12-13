#!/usr/bin/env python3
"""Correctness gate tests for k_matvec_q4_k_q8_1_4w and k_matvec_q4_k_q8_1 across SM86 and SM120."""

import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from paths import ARTIFACTS_DIR  # noqa: E402
from emu_dp4a import pack_q4_k_planar, pack_q8_1_paired, ref_matvec_q4_k_q8_1_fp64, run_kernel_emu  # noqa: E402


def _make_random_case(rng: np.random.Generator, M: int, K: int, mode: str = "random"):
    n_blks = K // 256
    blocks = []
    for _ in range(M * n_blks):
        if mode == "zeros":
            d = np.float16(0.0)
            dmin = np.float16(0.0)
            sc = np.zeros(8, dtype=np.uint8)
            m = np.zeros(8, dtype=np.uint8)
            qs = np.zeros(128, dtype=np.uint8)
        elif mode == "cancel":
            d = np.float16(0.5)
            dmin = np.float16(0.25)
            sc = np.full(8, 3, dtype=np.uint8)
            m = np.full(8, 2, dtype=np.uint8)
            qs = np.tile(np.array([0x55, 0xAA], dtype=np.uint8), 64)
        else:
            d = np.float16(rng.uniform(0.01, 0.25))
            dmin = np.float16(rng.uniform(0.0, 0.2))
            sc = rng.integers(0, 64, size=8, dtype=np.uint8)
            m = rng.integers(0, 64, size=8, dtype=np.uint8)
            qs = rng.integers(0, 256, size=128, dtype=np.uint8)
        blocks.append((d, dmin, sc, m, qs))

    if mode == "zeros":
        xq = np.zeros(K, dtype=np.int8)
        d_x = np.zeros(K // 32, dtype=np.float32)
        s_x8 = np.zeros(K // 32, dtype=np.float32)
    elif mode == "cancel":
        xq = np.tile(np.array([20, -20], dtype=np.int8), K // 2)
        d_x = np.full(K // 32, np.float32(np.float16(0.125)), dtype=np.float32)
        s_x8 = np.zeros(K // 32, dtype=np.float32)
    else:
        xq = rng.integers(-127, 128, size=K, dtype=np.int8)
        d_x = np.float16(rng.uniform(0.01, 0.1, size=K // 32)).astype(np.float32)
        raw_sums = xq.reshape(K // 32, 32).sum(axis=1).astype(np.float32) * d_x
        s_x8 = np.float16(raw_sums).astype(np.float32) * np.float32(0.125)
    return blocks, xq, d_x, s_x8


class EmuDp4aTests(unittest.TestCase):
    def _verify_kernel(
        self, kernel_name: str, M: int, K: int, mode: str = "random", add_res: int = 0, seed: int = 42
    ):
        rng = np.random.default_rng(seed)
        blocks, xq, d_x, s_x8 = _make_random_case(rng, M, K, mode=mode)
        w_bytes = pack_q4_k_planar(M, K, blocks)
        xq_bytes, xds_bytes = pack_q8_1_paired(xq, d_x, s_x8)
        y_init = rng.normal(0.0, 1.0, size=M).astype(np.float32) if add_res else None
        ref = ref_matvec_q4_k_q8_1_fp64(M, K, blocks, xq, d_x, s_x8, y_init=y_init)

        for arch in ("sm86", "sm120"):
            dis_path = ARTIFACTS_DIR / f"{kernel_name}_{arch}.dis"
            got, canary_ok = run_kernel_emu(
                dis_path, kernel_name, M, K, w_bytes, xq_bytes, xds_bytes, add_res=add_res, y_init=y_init
            )
            self.assertTrue(canary_ok, f"Canary corrupted for {kernel_name} ({arch}) M={M} K={K}")
            self.assertTrue(np.all(np.isfinite(got)), f"Non-finite output for {kernel_name} ({arch})")

            if mode == "zeros":
                self.assertTrue(np.array_equal(got, np.zeros(M, dtype=np.float32)), f"{arch}: {got}")
                continue
            diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
            max_abs = float(diff.max())
            rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(ref.astype(np.float64))), 1e-5))
            max_ref = max(1.0, float(np.abs(ref).max()))
            self.assertLessEqual(rel_l2, 1e-5, f"{kernel_name} ({arch}) M={M} K={K} rel_l2={rel_l2}")
            self.assertLessEqual(
                max_abs, 1e-5 * max_ref, f"{kernel_name} ({arch}) M={M} K={K} max_abs={max_abs} max_ref={max_ref}"
            )

    def test_zeros_exact(self):
        for kn in ("k_matvec_q4_k_q8_1_4w", "k_matvec_q4_k_q8_1"):
            self._verify_kernel(kn, M=4, K=256, mode="zeros")

    def test_unit_scale_strict_abs(self):
        rng = np.random.default_rng(999)
        for kn in ("k_matvec_q4_k_q8_1_4w", "k_matvec_q4_k_q8_1"):
            blocks, xq, d_x, s_x8 = _make_random_case(rng, M=4, K=512, mode="random")
            blocks = [(np.float16(1e-3), np.float16(5e-4), sc, m, qs) for (_, _, sc, m, qs) in blocks]
            d_x = np.full_like(d_x, np.float32(np.float16(1e-3)))
            raw_sums = xq.reshape(512 // 32, 32).sum(axis=1).astype(np.float32) * d_x
            s_x8 = np.float16(raw_sums).astype(np.float32) * np.float32(0.125)
            w_bytes = pack_q4_k_planar(4, 512, blocks)
            xq_bytes, xds_bytes = pack_q8_1_paired(xq, d_x, s_x8)
            ref = ref_matvec_q4_k_q8_1_fp64(4, 512, blocks, xq, d_x, s_x8)
            for arch in ("sm86", "sm120"):
                got, canary_ok = run_kernel_emu(
                    ARTIFACTS_DIR / f"{kn}_{arch}.dis", kn, 4, 512, w_bytes, xq_bytes, xds_bytes
                )
                self.assertTrue(canary_ok)
                diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
                max_abs = float(diff.max())
                rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(ref.astype(np.float64))), 1e-5))
                self.assertLessEqual(max_abs, 1e-4, f"{kn} ({arch}) unit-scale max_abs={max_abs}")
                self.assertLessEqual(rel_l2, 1e-5, f"{kn} ({arch}) unit-scale rel_l2={rel_l2}")

    def test_broken_kernel_rejected(self):
        import tempfile

        rng = np.random.default_rng(123)
        blocks, xq, d_x, s_x8 = _make_random_case(rng, M=4, K=512, mode="random")
        w_bytes = pack_q4_k_planar(4, 512, blocks)
        xq_bytes, xds_bytes = pack_q8_1_paired(xq, d_x, s_x8)
        ref = ref_matvec_q4_k_q8_1_fp64(4, 512, blocks, xq, d_x, s_x8)
        with tempfile.TemporaryDirectory() as tmpdir:
            for arch in ("sm86", "sm120"):
                orig = (ARTIFACTS_DIR / f"k_matvec_q4_k_q8_1_4w_{arch}.dis").read_text(encoding="utf-8")
                self.assertIn("0x7652", orig)
                broken = orig.replace("0x7652", "0x7653", 1)
                broken_path = Path(tmpdir) / f"broken_{arch}.dis"
                broken_path.write_text(broken, encoding="utf-8")
                got, canary_ok = run_kernel_emu(
                    broken_path, "k_matvec_q4_k_q8_1_4w", 4, 512, w_bytes, xq_bytes, xds_bytes
                )
                self.assertTrue(canary_ok)
                diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
                rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(ref.astype(np.float64))), 1e-5))
                self.assertGreater(rel_l2, 1e-2, f"Mutated PRMT selector was not caught ({arch}): rel_l2={rel_l2}")

    def test_4w_partial_warps_and_multi_block(self):
        for K in (256, 512, 1024, 2048):
            self._verify_kernel("k_matvec_q4_k_q8_1_4w", M=3, K=K, add_res=0, seed=100 + K)
        self._verify_kernel("k_matvec_q4_k_q8_1_4w", M=5, K=1024, add_res=1, seed=777)

    def test_1w_partial_cta_tails_and_cancellation(self):
        for M in (1, 3, 4, 5):
            self._verify_kernel("k_matvec_q4_k_q8_1", M=M, K=512, add_res=0, seed=200 + M)
        self._verify_kernel("k_matvec_q4_k_q8_1", M=5, K=1024, add_res=1, seed=303)
        self._verify_kernel("k_matvec_q4_k_q8_1_4w", M=4, K=1024, mode="cancel", add_res=0, seed=404)
        self._verify_kernel("k_matvec_q4_k_q8_1", M=4, K=1024, mode="cancel", add_res=0, seed=405)


if __name__ == "__main__":
    unittest.main()
