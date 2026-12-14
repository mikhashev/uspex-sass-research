#!/usr/bin/env python3
"""Offline unit tests for USPEX SASS search, emitter, static legality, and emu parity."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gpu_telemetry  # noqa: E402
from paths import ARTIFACTS_DIR, LLM_ASM_DIR, find_tool  # noqa: E402

LLM_DENSE_DIR = LLM_ASM_DIR / "00-engine" / "kernels" / "sm86" / "dense"
if str(LLM_DENSE_DIR) not in sys.path:
    sys.path.insert(0, str(LLM_DENSE_DIR))

import audit_sass  # type: ignore  # noqa: E402
from check_fixed_latency import check_fixed_latency, check_wait_before_read  # noqa: E402
from emu_dp4a import pack_q4_k_planar, pack_q8_1_paired, ref_matvec_q4_k_q8_1_fp64, run_kernel_emu  # noqa: E402

from search.algorithms import run_local_search, run_random_search, run_uspex_search  # noqa: E402
from search.dag import (  # noqa: E402
    NUM_COMPUTE_OPS,
    crossover_dag_order,
    is_valid_topological_order,
    mutate_dag_swap,
    sample_topological_order,
)
from search.emitter import (  # noqa: E402
    IRInsn,
    assemble_candidate,
    render_candidate_asm,
    verify_ir_static,
)
from search.evaluator import BudgetedEvaluator, DeviceFaultError, GpuHarnessBackend, MockBackend  # noqa: E402
from dataclasses import replace  # noqa: E402
import io  # noqa: E402
from unittest import mock  # noqa: E402
from search.genome import (  # noqa: E402
    LOAD_PLACEMENTS,
    PIPELINE_MODES,
    UNROLL_PTR_STRIDES,
    W_CACHE_POLICIES,
    X_CACHE_POLICIES,
    Genome,
    crossover_genome,
    local_relaxation_neighbors,
    mutate_genome,
    repair_stalls,
    sample_random_genome,
)
from search.algorithms import default_start_genome  # noqa: E402
from search.evaluator import EvalResult  # noqa: E402
from search.run_search import main as run_search_main  # noqa: E402


def _has_nvdisasm() -> Path | None:
    try:
        return find_tool("nvdisasm", "NVDISASM_EXE")
    except FileNotFoundError:
        return None


def _sanitize_dis_for_emu(text: str) -> str:
    return re.sub(r"\.(?:reuse|EF|EL|LU|NA|LTC128B|LTC256B|CONSTANT)(?=[^A-Za-z0-9_])", "", text)


class SearchOfflineTests(unittest.TestCase):
    def test_baseline_matches_upstream_bin_byte_for_byte(self) -> None:
        base = Genome.baseline()
        with tempfile.TemporaryDirectory() as tmp:
            ok, _, slices, _, reason = assemble_candidate(base, Path(tmp), sm120=False)
            self.assertTrue(ok, reason)
            assert slices is not None
            for kname in ("k_matvec_q4_k_q8_1", "k_matvec_q4_k_q8_1_4w"):
                expected = (ARTIFACTS_DIR / f"{kname}_sm86.bin").read_bytes()
                self.assertEqual(
                    slices[kname],
                    expected,
                    f"Baseline mismatch on {kname}: emitted {len(slices[kname])}B vs expected {len(expected)}B",
                )

    def test_dag_operators_preserve_validity(self) -> None:
        rng = random.Random(42)
        for _ in range(100):
            order = sample_topological_order(rng)
            self.assertTrue(is_valid_topological_order(order))
            swapped = mutate_dag_swap(order, rng, steps=3)
            self.assertTrue(is_valid_topological_order(swapped))
        for _ in range(50):
            a = sample_topological_order(rng)
            b = sample_topological_order(rng)
            c = crossover_dag_order(a, b, rng)
            self.assertTrue(is_valid_topological_order(c))

    def test_negative_static_controls(self) -> None:
        with self.assertRaises(ValueError):
            Genome(compute_order=tuple(reversed(range(NUM_COMPUTE_OPS))))

        # 1-cycle stall from FMA -> FMA must fail verify_ir_static cleanly.
        bad_ir = [
            IRInsn("k:", "LABEL", "OTHER", label="k"),
            IRInsn("S_FADD_R R36, R36, R37, CTRL_ALU(1)", "FADD", "FMA", (36,), (36, 37), stall=1),
            IRInsn("S_FADD_R R36, R36, R37, CTRL_ALU(4)", "FADD", "FMA", (36,), (36, 37), stall=4),
            IRInsn("S_EXIT PRED_PT, CTRL_ALU(5)", "EXIT", "OTHER", stall=5, is_exit=True),
        ]
        errs = verify_ir_static(bad_ir, sm120=False)
        self.assertTrue(any(e.startswith("RAW:") for e in errs), errs)

        reg_err = verify_ir_static(
            [
                IRInsn("k:", "LABEL", "OTHER", label="k"),
                IRInsn("S_MOV_I R46, 0, CTRL_ALU(1)", "MOV", "ALU", (46,), stall=1),
                IRInsn("S_EXIT PRED_PT, CTRL_ALU(5)", "EXIT", "OTHER", stall=5, is_exit=True),
            ],
            sm120=False,
        )
        self.assertTrue(any(e.startswith("REG_CAP:") for e in reg_err), reg_err)

        bar_err = verify_ir_static(
            [
                IRInsn("k:", "LABEL", "OTHER", label="k"),
                IRInsn("S_LDG_E_128 R32, R12, 0, CTRL_WR_RD_WAIT(4, 0, 0, 1)", "LDG.E.128", "MEMORY", (32, 33, 34, 35), (12, 13), stall=1, wr_bar=4, rd_bar=0, is_var_latency=True),
                IRInsn("S_IMAD_WIDE_U32_I R6, R21, 32, R6, CTRL_WAIT(1, 1)", "IMAD.WIDE.U32", "IMAD_WIDE", (6, 7), (21, 6, 7), stall=1, wait_mask=1),
                IRInsn("S_EXIT PRED_PT, CTRL_ALU(5)", "EXIT", "OTHER", stall=5, is_exit=True),
            ],
            sm120=False,
        )
        self.assertTrue(any(e.startswith("BAR_VISIBILITY:") for e in bar_err), bar_err)

    def test_all_pipelines_and_transforms_pass_static_and_emu_parity(self) -> None:
        rng = random.Random(77)
        nvdisasm = _has_nvdisasm()
        np_rng = np.random.default_rng(1234)

        test_genomes: list[Genome] = []
        for pm in PIPELINE_MODES:
            g = repair_stalls(
                Genome(
                    pipeline_mode=pm,
                    load_order=("xq", "hdr", "qs", "xds"),
                    compute_order=tuple(sample_topological_order(rng)),
                    yield_mode="yield_on_wait" if pm in ("x_pp", "wx_xds_pp_split") else "baseline",
                    reuse_mode="auto_reuse" if pm in ("baseline_w_pp", "wx_xds_pp_split") else "none",
                    reg_perm=(3, 0, 5, 2, 7, 4, 1, 6),
                )
            )
            test_genomes.append(g)
        for _ in range(3):
            test_genomes.append(sample_random_genome(rng))

        # Build test vectors once for CPU dp4a emulation check.
        M, K = 3, 512
        n_blks = K // 256
        blocks = [
            (
                np.float16(np_rng.uniform(0.01, 0.25)),
                np.float16(np_rng.uniform(0.0, 0.2)),
                np_rng.integers(0, 64, size=8, dtype=np.uint8),
                np_rng.integers(0, 64, size=8, dtype=np.uint8),
                np_rng.integers(0, 256, size=128, dtype=np.uint8),
            )
            for _ in range(M * n_blks)
        ]
        xq = np_rng.integers(-127, 128, size=K, dtype=np.int8)
        d_x = np.float16(np_rng.uniform(0.01, 0.1, size=K // 32)).astype(np.float32)
        s_x8 = np.float16(xq.reshape(K // 32, 32).sum(axis=1).astype(np.float32) * d_x).astype(np.float32) * np.float32(0.125)
        w_bytes = pack_q4_k_planar(M, K, blocks)
        xq_bytes, xds_bytes = pack_q8_1_paired(xq, d_x, s_x8)
        y_init = np_rng.normal(0.0, 1.0, size=M).astype(np.float32)
        ref = ref_matvec_q4_k_q8_1_fp64(M, K, blocks, xq, d_x, s_x8, y_init=y_init)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            assembled: list[tuple[int, Genome, dict[str, bytes]]] = []
            for idx, g in enumerate(test_genomes):
                _, k1, k4 = render_candidate_asm(g, sm120=False)
                self.assertEqual(verify_ir_static(k1, sm120=False), [])
                self.assertEqual(verify_ir_static(k4, sm120=False), [])
                for ins in k1 + k4:
                    for r in ins.dsts + ins.srcs:
                        if r != 255:
                            self.assertLessEqual(r, 43, f"GPR R{r} exceeds R43 on {g.pipeline_mode}")

                ok, _, slices, sha, reason = assemble_candidate(g, tmp_dir, sm120=False)
                self.assertTrue(ok, f"idx={idx} {g.pipeline_mode}: {reason}")
                self.assertTrue(sha)
                assert slices is not None
                assembled.append((idx, g, slices))

            if nvdisasm is None:
                self.skipTest("nvdisasm not found on PATH; static IR and NASM assembly checks passed")

            for idx, g, slices in assembled:
                for kn in ("k_matvec_q4_k_q8_1", "k_matvec_q4_k_q8_1_4w"):
                    raw = slices[kn]
                    bin_p = tmp_dir / f"{kn}_{idx}.bin"
                    dis_p = tmp_dir / f"{kn}_{idx}.dis"
                    bin_p.write_bytes(raw)
                    res = subprocess.run([str(nvdisasm), "-b", "SM86", "-raw", str(bin_p)], capture_output=True, text=True, check=True)
                    dis_p.write_text(res.stdout, encoding="utf-8")
                    insns = audit_sass.parse_disassembly(res.stdout)
                    self.assertEqual(check_fixed_latency(insns, raw, 0, len(raw), sm120=False), [], f"{kn} {g.pipeline_mode}")
                    self.assertEqual(check_wait_before_read(insns, raw, 0, len(raw)), [], f"{kn} {g.pipeline_mode}")
                    self.assertEqual(audit_sass.check_scoreboards(insns, raw, 0, len(raw)), [], f"{kn} {g.pipeline_mode}")
                    if g.reuse_mode == "auto_reuse":
                        self.assertIn(".reuse", res.stdout)

                    emu_dis = tmp_dir / f"{kn}_{idx}_emu.dis"
                    emu_dis.write_text(_sanitize_dis_for_emu(res.stdout), encoding="utf-8")

                    got, canary_ok = run_kernel_emu(
                        emu_dis, kn, M, K, w_bytes, xq_bytes, xds_bytes, add_res=1, y_init=y_init
                    )
                    self.assertTrue(canary_ok, f"Canary fail on {kn} {g.pipeline_mode}")
                    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
                    rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(ref.astype(np.float64))), 1e-5))
                    self.assertLessEqual(rel_l2, 1e-5, f"{kn} {g.pipeline_mode} rel_l2={rel_l2}")

    def test_variation_and_relaxation_stay_legal(self) -> None:
        rng = random.Random(99)
        a = sample_random_genome(rng)
        b = sample_random_genome(rng)
        child = crossover_genome(a, b, rng)
        mut = mutate_genome(child, rng)
        nbs = local_relaxation_neighbors(mut, rng, max_neighbors=8)
        self.assertGreater(len(nbs), 0)
        for cand in [a, b, child, mut, *nbs]:
            _, k1, k4 = render_candidate_asm(cand, sm120=False)
            self.assertEqual(verify_ir_static(k1, sm120=False), [])
            self.assertEqual(verify_ir_static(k4, sm120=False), [])

    def test_equal_budget_algorithms_and_dedup_cache(self) -> None:
        budget = 20
        backend = MockBackend(M=5120, K=25600, variant="4w", seed=101)
        base_res = backend.evaluate(Genome.baseline())
        assert base_res.elapsed_us is not None

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Duplicate genome must hit cache at 0 backend cost.
            ev_cache = BudgetedEvaluator(
                backend, budget=5, baseline_us=base_res.elapsed_us, method="cache", seed=1, trace_path=tmp_dir / "c.jsonl"
            )
            g_a = sample_random_genome(random.Random(55))
            r1 = ev_cache.evaluate(g_a)
            r2 = ev_cache.evaluate(g_a)
            self.assertIsNotNone(r1)
            self.assertEqual(r1, r2)
            self.assertEqual(ev_cache.evals_used, 1)
            self.assertEqual(ev_cache.cache_hits, 1)

            for name, fn in (("random", run_random_search), ("local", run_local_search), ("uspex", run_uspex_search)):
                ev = BudgetedEvaluator(
                    MockBackend(seed=101),
                    budget=budget,
                    baseline_us=base_res.elapsed_us,
                    method=name,
                    seed=101,
                    trace_path=tmp_dir / f"{name}.jsonl",
                )
                out = fn(ev, random.Random(101), baseline_res=base_res)
                self.assertLessEqual(out.evals_used, budget)
                self.assertEqual(out.evals_used, len((tmp_dir / f"{name}.jsonl").read_text().splitlines()))

    def test_gpu_parity_gate_fail_closed(self) -> None:
        backend = GpuHarnessBackend.__new__(GpuHarnessBackend)
        with self.assertRaises(DeviceFaultError):
            backend._check_parity_rows([{"kind": "error", "stage": "gpu_init", "code": 5}], 1)

        ok, reason = backend._check_parity_rows([{"kind": "bench"}], 0)
        self.assertFalse(ok)
        self.assertEqual(reason, "missing_parity_rows")

        ok, reason = backend._check_parity_rows(
            [{"kind": "parity", "name": "k_512", "pass": False, "canary_ok": True}], 1
        )
        self.assertFalse(ok)
        self.assertIn("parity_k_512", reason)

        ok, reason = backend._check_parity_rows(
            [
                {"kind": "parity", "name": "k_512", "pass": True, "canary_ok": True},
                {"kind": "repeat", "name": "rep_4w", "bit_exact": True, "canary_ok": True},
            ],
            0,
        )
        self.assertTrue(ok, reason)

    def _build_q4k_case(self, M: int, K: int, seed: int = 1234):
        np_rng = np.random.default_rng(seed)
        n_blks = K // 256
        blocks = [
            (
                np.float16(np_rng.uniform(0.01, 0.25)),
                np.float16(np_rng.uniform(0.0, 0.2)),
                np_rng.integers(0, 64, size=8, dtype=np.uint8),
                np_rng.integers(0, 64, size=8, dtype=np.uint8),
                np_rng.integers(0, 256, size=128, dtype=np.uint8),
            )
            for _ in range(M * n_blks)
        ]
        xq = np_rng.integers(-127, 128, size=K, dtype=np.int8)
        d_x = np.float16(np_rng.uniform(0.01, 0.1, size=K // 32)).astype(np.float32)
        s_x8 = np.float16(xq.reshape(K // 32, 32).sum(axis=1).astype(np.float32) * d_x).astype(np.float32) * np.float32(0.125)
        w_bytes = pack_q4_k_planar(M, K, blocks)
        xq_bytes, xds_bytes = pack_q8_1_paired(xq, d_x, s_x8)
        y_init = np_rng.normal(0.0, 1.0, size=M).astype(np.float32)
        ref = ref_matvec_q4_k_q8_1_fp64(M, K, blocks, xq, d_x, s_x8, y_init=y_init)
        return w_bytes, xq_bytes, xds_bytes, y_init, ref

    def test_option_b_cache_policies_disassemble_and_pass_emu(self) -> None:
        nvdisasm = _has_nvdisasm()
        M, K = 2, 512
        w_bytes, xq_bytes, xds_bytes, y_init, ref = self._build_q4k_case(M, K, seed=701)
        pairs = [
            (wc, X_CACHE_POLICIES[i % len(X_CACHE_POLICIES)])
            for i, wc in enumerate(W_CACHE_POLICIES)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            assembled: list[tuple[int, str, str, dict[str, bytes]]] = []
            for idx, (wc, xc) in enumerate(pairs):
                g = replace(Genome.baseline(), pipeline_mode="wx_xds_pp", w_cache_policy=wc, x_cache_policy=xc)
                _, k1, k4 = render_candidate_asm(g, sm120=False)
                self.assertEqual(verify_ir_static(k1, sm120=False), [])
                self.assertEqual(verify_ir_static(k4, sm120=False), [])
                ok, _, slices, _, reason = assemble_candidate(g, tmp_dir, sm120=False)
                self.assertTrue(ok, f"{wc}/{xc}: {reason}")
                assert slices is not None
                assembled.append((idx, wc, xc, slices))

            if nvdisasm is None:
                self.skipTest("nvdisasm not found on PATH; static IR and NASM assembly checks passed")

            for idx, wc, xc, slices in assembled:
                for kn in ("k_matvec_q4_k_q8_1", "k_matvec_q4_k_q8_1_4w"):
                    raw = slices[kn]
                    bin_p = tmp_dir / f"cache_{idx}_{kn}.bin"
                    bin_p.write_bytes(raw)
                    res = subprocess.run([str(nvdisasm), "-b", "SM86", "-raw", str(bin_p)], capture_output=True, text=True, check=True)
                    insns = audit_sass.parse_disassembly(res.stdout)
                    self.assertEqual(check_fixed_latency(insns, raw, 0, len(raw), sm120=False), [])
                    self.assertEqual(check_wait_before_read(insns, raw, 0, len(raw)), [])
                    self.assertEqual(audit_sass.check_scoreboards(insns, raw, 0, len(raw)), [])
                    emu_dis = tmp_dir / f"cache_{idx}_{kn}.dis"
                    emu_dis.write_text(_sanitize_dis_for_emu(res.stdout), encoding="utf-8")
                    got, canary_ok = run_kernel_emu(emu_dis, kn, M, K, w_bytes, xq_bytes, xds_bytes, add_res=1, y_init=y_init)
                    self.assertTrue(canary_ok)
                    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
                    rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(ref.astype(np.float64))), 1e-5))
                    self.assertLessEqual(rel_l2, 1e-5, f"{kn} {wc}/{xc} rel_l2={rel_l2}")

    def test_option_b_unroll_and_load_placement_all_remainders(self) -> None:
        nvdisasm = _has_nvdisasm()
        M = 2
        cases_k = {K: self._build_q4k_case(M, K, seed=800 + K) for K in (256, 512, 768, 1024, 1280, 1536, 1792)}
        combos = [(u, lp) for u in UNROLL_PTR_STRIDES for lp in LOAD_PLACEMENTS]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            assembled: list[tuple[int, str, dict[str, bytes]]] = []
            for idx, (u, lp) in enumerate(combos):
                pm = "wx_xds_pp" if idx % 2 == 0 else "wx_xds_pp_split"
                g = replace(
                    Genome.baseline(),
                    pipeline_mode=pm,
                    unroll_ptr_stride=u,
                    load_placement=lp,
                    w_cache_policy="ef_ltc128",
                    x_cache_policy="const_el",
                )
                _, k1, k4 = render_candidate_asm(g, sm120=False)
                self.assertEqual(verify_ir_static(k1, sm120=False), [], f"u={u}, lp={lp}")
                self.assertEqual(verify_ir_static(k4, sm120=False), [], f"u={u}, lp={lp}")
                for ins in k1 + k4:
                    for r in ins.dsts + ins.srcs:
                        if r != 255:
                            self.assertLessEqual(r, 43)
                ok, _, slices, _, reason = assemble_candidate(g, tmp_dir, sm120=False)
                self.assertTrue(ok, f"u={u}, lp={lp}: {reason}")
                assert slices is not None
                assembled.append((u, lp, slices))

            if nvdisasm is None:
                self.skipTest("nvdisasm not found on PATH; static IR and NASM assembly checks passed")

            for u, lp, slices in assembled:
                for kn in ("k_matvec_q4_k_q8_1", "k_matvec_q4_k_q8_1_4w"):
                    raw = slices[kn]
                    bin_p = tmp_dir / f"unroll_{u}_{lp}_{kn}.bin"
                    bin_p.write_bytes(raw)
                    res = subprocess.run([str(nvdisasm), "-b", "SM86", "-raw", str(bin_p)], capture_output=True, text=True, check=True)
                    insns = audit_sass.parse_disassembly(res.stdout)
                    self.assertEqual(check_fixed_latency(insns, raw, 0, len(raw), sm120=False), [])
                    self.assertEqual(check_wait_before_read(insns, raw, 0, len(raw)), [])
                    self.assertEqual(audit_sass.check_scoreboards(insns, raw, 0, len(raw)), [])
                    emu_dis = tmp_dir / f"unroll_{u}_{lp}_{kn}.dis"
                    emu_dis.write_text(_sanitize_dis_for_emu(res.stdout), encoding="utf-8")
                    # Verify all 7 K remainders (1..7 superblocks) for burst_top and every stride U in 1..7 on split placements.
                    k_list = (256, 512, 768, 1024, 1280, 1536, 1792) if (u > 1 and lp == "burst_top") else (768, 1792)
                    for K in k_list:
                        w_b, xq_b, xds_b, y_i, ref = cases_k[K]
                        got, canary_ok = run_kernel_emu(emu_dis, kn, M, K, w_b, xq_b, xds_b, add_res=1, y_init=y_i)
                        self.assertTrue(canary_ok, f"Canary fail {kn} u={u} lp={lp} K={K}")
                        diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
                        rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(ref.astype(np.float64))), 1e-5))
                        self.assertLessEqual(rel_l2, 1e-5, f"{kn} u={u} lp={lp} K={K} rel_l2={rel_l2}")

    def test_gpu_timeout_recovery_and_fault(self) -> None:
        from unittest import mock

        backend = GpuHarnessBackend.__new__(GpuHarnessBackend)
        backend.M, backend.K, backend.variant = 5120, 25600, "4w"
        backend.l2_mb, backend.iters, backend.rounds = 3, 32, 4
        backend.parity_seeds = (101,)
        backend.bytes_160 = 1
        backend.harness_dir = REPO_ROOT / "harness"
        backend.build_dir = backend.harness_dir / "build"
        backend._has_seed_flag = True
        backend._has_shape_flag = True

        cand = Genome.baseline()
        eval_kw = {"prebuilt_obj": Path("dummy.o"), "prebuilt_sha": "deadbeef", "compile_ms_override": 1.0}
        with (
            mock.patch.object(backend, "_link_executable", return_value=(True, "", 1.0)),
            mock.patch("search.evaluator.subprocess.run", side_effect=subprocess.TimeoutExpired("q81_bench", 60)),
            mock.patch.object(backend, "_check_device_health", return_value=True),
        ):
            res = backend.evaluate(cand, **eval_kw)
            self.assertEqual(res.status, "rejected_timeout")
            self.assertEqual(res.reason, "gpu_timeout_candidate")

        with (
            mock.patch.object(backend, "_link_executable", return_value=(True, "", 1.0)),
            mock.patch("search.evaluator.subprocess.run", side_effect=subprocess.TimeoutExpired("q81_bench", 60)),
            mock.patch.object(backend, "_check_device_health", return_value=False),
        ):
            with self.assertRaises(DeviceFaultError):
                backend.evaluate(cand, **eval_kw)

    def test_cli_mock_smoke(self) -> None:
        nasm = find_tool("nasm", "NASM_EXE")
        dense_dir = LLM_ASM_DIR / "00-engine" / "kernels" / "sm86" / "dense"
        http_dir = LLM_ASM_DIR / "00-engine" / "runtime" / "http-server"
        shared_dir = LLM_ASM_DIR / "shared"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke"
            rc = run_search_main(
                [
                    "--mode",
                    "mock",
                    "--methods",
                    "random,local,uspex",
                    "--seeds",
                    "101,202",
                    "--pipelines",
                    "wx_xds_pp,wx_xds_pp_split",
                    "--interleave-baseline",
                    "--budget",
                    "16",
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["budget"], 16)
            self.assertEqual(summary["l2_mb"], 3)
            self.assertEqual(summary["iters"], 32)
            self.assertEqual(summary["rounds"], 4)
            self.assertEqual(summary["pipelines"], ["wx_xds_pp", "wx_xds_pp_split"])
            self.assertTrue(summary["interleave_baseline"])
            self.assertIn("git_head", summary["provenance"])
            self.assertIn("search_sha256", summary["provenance"])
            self.assertTrue((out_dir / "run.log").is_file())
            self.assertEqual(set(summary["aggregates"].keys()), {"random", "local", "uspex"})
            for r in summary["runs"]:
                self.assertIn(r["best_pipeline"], ("wx_xds_pp", "wx_xds_pp_split"))
                self.assertLessEqual(r["evals_used"], 16)
                best_asm = out_dir / f"{r['method']}_seed{r['seed']}_best.asm"
                self.assertTrue(best_asm.is_file(), f"Missing {best_asm}")
            # Verify backward-compatible loading of 8-field JSON without Option B keys.
            legacy = {k: v for k, v in Genome.baseline().to_dict().items() if k not in ("w_cache_policy", "x_cache_policy", "unroll_ptr_stride", "load_placement")}
            self.assertEqual(Genome.from_dict(legacy), Genome.baseline())
            # Verify paired_baseline_us recorded in trace.
            first_row = json.loads((out_dir / "uspex_seed101.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertIsNotNone(first_row["paired_baseline_us"])
            # Verify one emitted winner .asm assembles cleanly with NASM.
            sample_asm = out_dir / "uspex_seed101_best.asm"
            sample_obj = out_dir / "uspex_seed101_best.o"
            nres = subprocess.run(
                [
                    str(nasm),
                    "-Werror",
                    "-f",
                    "elf64",
                    "-I",
                    f"{dense_dir}/",
                    "-I",
                    f"{http_dir}/",
                    "-I",
                    f"{shared_dir}/",
                    "-o",
                    str(sample_obj),
                    str(sample_asm),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(nres.returncode, 0, nres.stderr)

    def test_common_start_tref_and_no_out_of_space_leak(self) -> None:
        allowed = ("wx_xds_pp", "wx_xds_pp_split")
        expected_tref = default_start_genome(allowed)
        self.assertEqual(expected_tref.pipeline_mode, "wx_xds_pp")
        self.assertEqual(expected_tref.w_cache_policy, "plain")
        self.assertEqual(expected_tref.x_cache_policy, "plain")
        self.assertEqual(expected_tref.unroll_ptr_stride, 1)
        self.assertEqual(expected_tref.load_placement, "burst_top")

        base_backend = MockBackend(M=5120, K=25600, variant="4w", seed=101)
        base_res = base_backend.evaluate(Genome.baseline())
        assert base_res.elapsed_us is not None

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, fn in (("random", run_random_search), ("local", run_local_search), ("uspex", run_uspex_search)):
                trace_path = tmp_dir / f"{name}.jsonl"
                ev = BudgetedEvaluator(
                    MockBackend(seed=101),
                    budget=24,
                    baseline_us=base_res.elapsed_us,
                    method=name,
                    seed=101,
                    trace_path=trace_path,
                )
                out = fn(ev, random.Random(101), baseline_res=base_res, allowed_pipelines=allowed)
                self.assertIn(out.best_genome.pipeline_mode, allowed)
                rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
                self.assertGreater(len(rows), 0)
                self.assertEqual(rows[0]["genome"], expected_tref.to_dict())
                for row in rows:
                    self.assertIn(row["genome"]["pipeline_mode"], allowed, f"{name} leaked out-of-space pipeline")

    def test_run_search_seed_outer_rotation_refusals_and_run_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_dir = tmp_dir / "rot_run"
            with mock.patch("sys.stdout", new=io.StringIO()):
                rc = run_search_main(
                    [
                        "--mode",
                        "mock",
                        "--methods",
                        "random,local,uspex",
                        "--seeds",
                        "101,202,303",
                        "--pipelines",
                        "wx_xds_pp,wx_xds_pp_split",
                        "--budget",
                        "6",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(
                [(r["seed"], r["method"]) for r in summary["run_order"]],
                [
                    (101, "random"),
                    (101, "local"),
                    (101, "uspex"),
                    (202, "local"),
                    (202, "uspex"),
                    (202, "random"),
                    (303, "uspex"),
                    (303, "random"),
                    (303, "local"),
                ],
            )
            log_bytes = (out_dir / "run.log").read_bytes()
            self.assertNotIn(b"\r\n", log_bytes)
            log_text = log_bytes.decode("utf-8")
            self.assertIn("cmd: --mode mock", log_text)
            self.assertIn("utc_start:", log_text)
            self.assertIn("--- output ---", log_text)
            self.assertIn("[RUN_OK] seed=202 method=local rot=1", log_text)
            self.assertIn("utc_end:", log_text)
            self.assertIn("exit_code: 0", log_text)

            # Refusal on existing out_dir without --overwrite.
            with self.assertRaises(FileExistsError):
                run_search_main(["--mode", "mock", "--budget", "4", "--out-dir", str(out_dir)])

            # Refusal on invalid --pipelines must leave no output folder behind.
            bad_dir = tmp_dir / "should_not_exist"
            with self.assertRaises(ValueError):
                run_search_main(["--mode", "mock", "--pipelines", "nope", "--out-dir", str(bad_dir)])
            self.assertFalse(bad_dir.exists())

            # Failure after out_dir creation still closes run.log with exit_code: 1 and utc_end.
            fail_dir = tmp_dir / "fail_run"

            class _FailBaseBackend:
                def evaluate(self, genome, **kwargs):
                    del genome, kwargs
                    return EvalResult("k", "", "rejected_error", "forced_fail", None, None, False, 1.0, 0.0)

            with (
                mock.patch("search.run_search._build_backend", return_value=_FailBaseBackend()),
                mock.patch("sys.stderr", new=io.StringIO()),
            ):
                with self.assertRaises(RuntimeError):
                    run_search_main(["--mode", "mock", "--budget", "4", "--out-dir", str(fail_dir)])
            fail_log = (fail_dir / "run.log").read_text(encoding="utf-8")
            self.assertIn("RuntimeError: Baseline failed correctness gate", fail_log)
            self.assertIn("utc_end:", fail_log)
            self.assertIn("exit_code: 1", fail_log)

    def test_run_search_device_fault_retry_and_exclusion(self) -> None:
        real_mock = MockBackend(M=5120, K=25600, variant="4w", seed=101)
        counts: dict[str, int] = {"n": 0}

        class _SequencedBackend:
            def __init__(self, idx: int) -> None:
                self.idx = idx

            def evaluate(self, genome, **kwargs):
                del kwargs
                # Call 0: baseline check; Call 1: random attempt 1 (fault);
                # Call 2: random attempt 2 (succeeds); Call 3 & 4: local attempt 1 & 2 (fault);
                # Call 5: uspex attempt 1 (succeeds).
                if self.idx == 1:
                    raise DeviceFaultError("transient_nvrm")
                if self.idx in (3, 4):
                    raise DeviceFaultError("persistent_nvrm")
                return real_mock.evaluate(genome)

        def _fake_build(args, M, K, seed_offset):
            del args, M, K, seed_offset
            idx = counts["n"]
            counts["n"] += 1
            return _SequencedBackend(idx)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fault_run"
            with (
                mock.patch("search.run_search._build_backend", side_effect=_fake_build),
                mock.patch("sys.stdout", new=io.StringIO()),
                mock.patch("sys.stderr", new=io.StringIO()),
            ):
                rc = run_search_main(
                    [
                        "--mode",
                        "mock",
                        "--methods",
                        "random,local,uspex",
                        "--seeds",
                        "101",
                        "--pipelines",
                        "wx_xds_pp,wx_xds_pp_split",
                        "--budget",
                        "4",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["excluded_count"], 1)
            self.assertEqual(summary["excluded_runs"][0]["method"], "local")
            self.assertEqual(summary["excluded_runs"][0]["seed"], 101)
            self.assertEqual({r["method"] for r in summary["runs"]}, {"random", "uspex"})
            self.assertTrue((out_dir / "random_seed101_abort1.jsonl").is_file())
            self.assertTrue((out_dir / "local_seed101_abort1.jsonl").is_file())
            self.assertTrue((out_dir / "local_seed101_abort2.jsonl").is_file())
            log_text = (out_dir / "run.log").read_text(encoding="utf-8")
            self.assertIn("attempt=1/2 retrying", log_text)
            self.assertIn("attempt=2/2 excluding run", log_text)

    def test_verify_multiseed_passes_target_shape(self) -> None:
        backend = GpuHarnessBackend.__new__(GpuHarnessBackend)
        backend.M, backend.K = 5120, 25600
        backend.harness_dir = REPO_ROOT / "harness"
        backend.build_dir = backend.harness_dir / "build"
        backend._has_seed_flag = True
        backend._has_shape_flag = True

        seen_cmds: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            del kwargs
            seen_cmds.append(list(cmd))
            stdout = json.dumps({"kind": "parity", "name": "shape", "pass": True, "canary_ok": True}) + "\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

        with (
            mock.patch("search.evaluator.assemble_candidate", return_value=(True, Path("cand.o"), {}, "abc", "ok")),
            mock.patch.object(backend, "_link_executable", return_value=(True, "", 1.0)),
            mock.patch("search.evaluator.subprocess.run", side_effect=_fake_run),
        ):
            ok, reason = backend.verify_multiseed(Genome.baseline(), seeds=(101, 202, 303))

        self.assertTrue(ok, reason)
        self.assertEqual(len(seen_cmds), 3)
        for seed, cmd in zip((101, 202, 303), seen_cmds):
            self.assertEqual(cmd[1:], ["--test-only", "--seed", str(seed), "--shape", "5120", "25600"])

    def test_gpu_harness_records_telemetry_around_every_call(self) -> None:
        sample_reading = {
            "utc": "2026-12-14T06:30:00Z",
            "sm_clock_mhz": 1777,
            "mem_clock_mhz": 7501,
            "temp_c": 52,
            "power_w": 110.0,
            "pstate": "P2",
            "util_pct": 95,
            "throttle_reasons": "0x0000000000000000",
        }

        def _fake_subprocess(cmd, **kwargs):
            del kwargs
            stdout = "\n".join(
                [
                    json.dumps({"kind": "parity", "name": "shape", "pass": True, "canary_ok": True}),
                    json.dumps({"kind": "repeat", "name": "rep_4w", "bit_exact": True, "canary_ok": True}),
                    json.dumps({"kind": "bench", "shape": "5120x25600", "variant": "4w", "iters": 32, "elapsed_ns": 8000000}),
                ]
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

        def _make_backend(record_telemetry: bool) -> GpuHarnessBackend:
            b = GpuHarnessBackend.__new__(GpuHarnessBackend)
            b.M, b.K, b.variant = 5120, 25600, "4w"
            b.l2_mb, b.iters, b.rounds = 3, 32, 4
            b.parity_seeds = (101,)
            b.bytes_160 = 1
            b.harness_dir = REPO_ROOT / "harness"
            b.build_dir = b.harness_dir / "build"
            b.interleave_baseline = True
            b.paired_rounds = 2
            b.record_telemetry = record_telemetry
            b.telemetry_log = []
            b._has_seed_flag = True
            b._has_shape_flag = True
            return b

        b_on = _make_backend(record_telemetry=True)
        eval_kw = {"prebuilt_obj": Path("cand.o"), "prebuilt_sha": "deadbeef", "compile_ms_override": 1.0}
        with (
            mock.patch("search.evaluator.assemble_candidate", return_value=(True, Path("cand.o"), {}, "deadbeef", "ok")),
            mock.patch.object(b_on, "_link_executable", return_value=(True, "", 1.0)),
            mock.patch.object(b_on, "_get_baseline_exe", return_value=Path("base_exe")),
            mock.patch("search.evaluator.subprocess.run", side_effect=_fake_subprocess),
            mock.patch("search.evaluator.gpu_telemetry.sample", return_value=sample_reading) as mock_sample,
        ):
            res = b_on.evaluate(Genome.baseline(), **eval_kw)
            ms_ok, _ = b_on.verify_multiseed(Genome.baseline(), seeds=(101, 202))
            health_ok = b_on._check_device_health()

        self.assertEqual(res.status, "ok")
        self.assertIsNotNone(res.telemetry)
        assert res.telemetry is not None
        self.assertEqual(res.telemetry["before"]["sm_clock_mhz"], 1777)
        self.assertEqual(res.telemetry["after"]["pstate"], "P2")
        self.assertTrue(ms_ok)
        self.assertTrue(health_ok)
        self.assertEqual(len(b_on.telemetry_log), 5)
        self.assertEqual(mock_sample.call_count, 10)

        b_off = _make_backend(record_telemetry=False)
        with (
            mock.patch("search.evaluator.assemble_candidate", return_value=(True, Path("cand.o"), {}, "deadbeef", "ok")),
            mock.patch.object(b_off, "_link_executable", return_value=(True, "", 1.0)),
            mock.patch.object(b_off, "_get_baseline_exe", return_value=Path("base_exe")),
            mock.patch("search.evaluator.subprocess.run", side_effect=_fake_subprocess),
            mock.patch("search.evaluator.gpu_telemetry.sample", return_value=sample_reading) as mock_sample_off,
        ):
            res_off = b_off.evaluate(Genome.baseline(), **eval_kw)

        self.assertEqual(res_off.status, "ok")
        self.assertIsNone(res_off.telemetry)
        self.assertEqual(mock_sample_off.call_count, 0)

    def test_run_search_gpu_telemetry_refusal_and_summary(self) -> None:
        reading_before = {
            "utc": "2026-12-14T06:31:00Z",
            "sm_clock_mhz": 210,
            "mem_clock_mhz": 405,
            "temp_c": 30,
            "power_w": 12.0,
            "pstate": "P8",
            "util_pct": 0,
            "throttle_reasons": "0x0000000000000001",
        }
        reading_after = {
            "utc": "2026-12-14T06:31:01Z",
            "sm_clock_mhz": 1777,
            "mem_clock_mhz": 7501,
            "temp_c": 54,
            "power_w": 118.5,
            "pstate": "P2",
            "util_pct": 98,
            "throttle_reasons": "0x0000000000000000",
        }
        pair = {"before": reading_before, "after": reading_after}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            refused_dir = tmp_dir / "refused_gpu"
            with mock.patch("search.run_search.gpu_telemetry.require", side_effect=RuntimeError("no gpu")):
                with self.assertRaises(RuntimeError):
                    run_search_main(["--mode", "gpu", "--budget", "2", "--out-dir", str(refused_dir)])
            self.assertFalse(refused_dir.exists())

            real_mock = MockBackend(M=5120, K=25600, variant="4w", seed=101)

            class _TelemetryBackend:
                def __init__(self) -> None:
                    self.telemetry_log: list[dict] = []

                def evaluate(self, genome, **kwargs):
                    del kwargs
                    r = real_mock.evaluate(genome)
                    self.telemetry_log.append(pair)
                    return replace(r, telemetry=pair)

                def verify_multiseed(self, genome, seeds=(101, 202, 303)):
                    del genome
                    for _ in seeds:
                        self.telemetry_log.append(pair)
                    return True, "ok"

            out_dir = tmp_dir / "gpu_tel"
            with (
                mock.patch(
                    "search.run_search.gpu_telemetry.require",
                    return_value={"source": "nvml", "reading": reading_before, "nvml": "agrees with nvidia-smi"},
                ),
                mock.patch("search.run_search.gpu_telemetry.source", return_value="nvml"),
                mock.patch("search.run_search._build_backend", side_effect=lambda *a, **kw: _TelemetryBackend()),
                mock.patch("sys.stdout", new=io.StringIO()),
            ):
                rc = run_search_main(
                    [
                        "--mode",
                        "gpu",
                        "--methods",
                        "random",
                        "--seeds",
                        "101",
                        "--pipelines",
                        "wx_xds_pp,wx_xds_pp_split",
                        "--budget",
                        "3",
                        "--out-dir",
                        str(out_dir),
                    ]
                )

            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            tel = summary["telemetry"]
            self.assertIsNotNone(tel)
            self.assertEqual(tel["source"], "nvml")
            self.assertEqual(tel["baseline"]["calls"], 1)
            self.assertEqual(tel["search"]["calls"], 3)
            self.assertEqual(tel["multiseed"]["calls"], 3)
            self.assertEqual(tel["all"]["calls"], 7)
            self.assertIn("nvml", gpu_telemetry.describe(tel))
            trace_rows = [
                json.loads(line) for line in (out_dir / "random_seed101.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(trace_rows), 3)
            for row in trace_rows:
                self.assertEqual(row["telemetry"], pair)


if __name__ == "__main__":
    unittest.main()
