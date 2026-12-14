#!/usr/bin/env python3
"""The Stage C scripts against answers that are known: the gates at their
boundaries, the orders, the exact rank test with and without ties, the refusals
that leave no folder behind, a mock Phase 0 end to end, and an analysis that
stops when a raw file disagrees with its summary. No GPU: the mock runs go
through the analytical backend of search/ and need nasm.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import stage_c_analyze as analyze  # noqa: E402
import stage_c_common as common  # noqa: E402
import stage_c_confirm as confirm  # noqa: E402
import stage_c_phase0 as phase0  # noqa: E402
import gpu_telemetry  # noqa: E402
from paths import find_tool  # noqa: E402
from search.algorithms import default_start_genome  # noqa: E402
from search.evaluator import EvalResult  # noqa: E402
from search.genome import Genome  # noqa: E402


def _has_nasm() -> bool:
    # Wherever the other scripts find it: NASM_EXE, the PATH, the usual places.
    try:
        return find_tool("nasm", "NASM_EXE") is not None
    except FileNotFoundError:
        return False


HAS_NASM = _has_nasm()
OUT = ["--mode", "mock", "--limit", "6", "--aa-pairs", "2", "--passes", "2", "--retimed", "3", "--stock-every", "3"]


def git_head() -> str:
    return subprocess.check_output(["git", "-C", str(common.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


def git_commit(name: str) -> str:
    return subprocess.check_output(["git", "-C", str(common.REPO_ROOT), "rev-parse", name], text=True).strip()


class MacroSpaceAndOrders(unittest.TestCase):
    def test_the_space_is_864_combinations_with_the_default_in_it(self):
        genomes = phase0.macro_combinations()
        self.assertEqual(len(genomes), 2 * 8 * 6 * 3 * 3)
        self.assertEqual(len({g.key() for g in genomes}), 864)
        default = default_start_genome(phase0.STAGE_C_PIPELINES)
        self.assertIn(default.key(), {g.key() for g in genomes})
        self.assertEqual((default.w_cache_policy, default.x_cache_policy, default.unroll_ptr_stride, default.load_placement),
                         ("plain", "plain", 1, "burst_top"))
        base = Genome.baseline()
        micro = lambda g: (g.load_order, g.compute_order, g.stall_overrides, g.load_stalls, g.yield_mode, g.reuse_mode, g.reg_perm)  # noqa: E731
        for g in genomes:
            self.assertIn(g.pipeline_mode, phase0.STAGE_C_PIPELINES)
            self.assertEqual(micro(g), micro(base))

    def test_the_scan_order_is_a_seeded_permutation(self):
        genomes = phase0.macro_combinations()
        keys = [g.key() for g in genomes]
        order = [g.key() for g in phase0.scan_order(genomes, 20261214)]
        self.assertEqual(sorted(order), sorted(keys))
        self.assertNotEqual(order, keys)
        self.assertEqual(order, [g.key() for g in phase0.scan_order(genomes, 20261214)])
        self.assertNotEqual(order, [g.key() for g in phase0.scan_order(genomes, 20261215)])
        self.assertNotEqual(order, [g.key() for g in phase0.scan_order(list(reversed(genomes)), 20261214)])

    def test_each_pass_gets_its_own_seed(self):
        seeds = phase0.pass_seeds(20261214, 5)
        self.assertEqual(seeds, phase0.pass_seeds(20261214, 5))
        self.assertEqual(len(set(seeds)), 5)


class Gates(unittest.TestCase):
    def test_noise_is_the_median_absolute_paired_difference(self):
        self.assertAlmostEqual(phase0.paired_noise([(100.0, 101.0), (200.0, 199.0), (50.0, 52.0)]), 0.9950248756218906)
        self.assertAlmostEqual(phase0.paired_noise([(100.0, 101.0), (200.0, 202.0), (50.0, 52.0)]), 2 / 201 * 100)
        self.assertAlmostEqual(phase0.effect_threshold(0.1), 1.0)
        self.assertAlmostEqual(phase0.effect_threshold(0.5), 1.5)

    def test_gate_a_passes_at_equality(self):
        self.assertTrue(phase0.gate_a(100.0, 99.0, 1.0)["pass"])
        self.assertFalse(phase0.gate_a(100.0, 99.01, 1.0)["pass"])
        self.assertAlmostEqual(phase0.gate_a(238.5, 226.8, 1.0)["G_pct"], (238.5 - 226.8) / 238.5 * 100)

    def test_gate_b_counts_a_rejected_combination_against_power(self):
        # Eight in 800 within E of T*: P = 1 - 0.99^300 = 0.951, at and over the line.
        times = [100.0] * 8 + [103.0] * 792
        b = phase0.gate_b(times, 800, 100.0, 1.0, 300)
        self.assertEqual((b["within"], b["scanned"]), (8, 800))
        self.assertAlmostEqual(b["P"], 0.9510, places=3)
        self.assertFalse(b["pass"])
        # The same eight timed, 64 more combinations that were rejected: q falls to 0.93 %, P to 0.94.
        b = phase0.gate_b(times, 864, 100.0, 1.0, 300)
        self.assertAlmostEqual(b["q"], 8 / 864)
        self.assertTrue(b["pass"])
        # Nothing near T*: random cannot be relied on to find it.
        self.assertTrue(phase0.gate_b([110.0] * 864, 864, 100.0, 1.0, 300)["pass"])
        # Everything near T*: random finds it at once.
        b = phase0.gate_b([100.5] * 864, 864, 100.0, 1.0, 300)
        self.assertEqual(b["P"], 1.0)
        self.assertFalse(b["pass"])

    def test_the_verdict_names_the_gate_that_decided(self):
        self.assertEqual(phase0.verdict({"pass": True}, {"pass": True}), {"verdict": "PROCEED", "decided_by": None})
        self.assertEqual(phase0.verdict({"pass": False}, {"pass": True}), {"verdict": "UNINFORMATIVE", "decided_by": "gate A"})
        self.assertEqual(phase0.verdict({"pass": True}, {"pass": False}), {"verdict": "UNINFORMATIVE", "decided_by": "gate B"})
        self.assertEqual(phase0.verdict({"pass": False}, {"pass": False}), {"verdict": "UNINFORMATIVE", "decided_by": "gate A and gate B"})

    def test_the_retimed_list_takes_the_fastest_and_always_the_default(self):
        t_ref = default_start_genome(phase0.STAGE_C_PIPELINES)
        rows = [{"kind": "candidate", "scan_index": i, "genome_key": f"k{i}", "genome": {}, "status": "ok", "elapsed_us": float(300 - i)}
                for i in range(1, 13)]
        items = phase0.retimed_items(rows, t_ref, 3)
        self.assertEqual([it["item"] for it in items], ["stock", "k12", "k11", "k10", t_ref.key()])
        rows[0].update(genome=t_ref.to_dict(), genome_key=t_ref.key(), elapsed_us=250.0)
        items = phase0.retimed_items(rows, t_ref, 3)
        self.assertEqual([it["item"] for it in items], ["stock", t_ref.key(), "k12", "k11"])
        # A rejected candidate is never among the fastest; a tie goes to the earlier scan index.
        rows = [{"kind": "candidate", "scan_index": i, "genome_key": f"k{i}", "genome": {}, "status": "ok", "elapsed_us": 300.0 - i}
                for i in range(1, 6)]
        rows[3]["status"] = "rejected_parity"  # k4, 296 us: the fastest timed one is k5
        rows[2]["elapsed_us"] = rows[1]["elapsed_us"]  # k3 ties k2 at 298 us
        self.assertEqual([it["item"] for it in phase0.retimed_items(rows, t_ref, 3)], ["stock", "k5", "k2", "k3", t_ref.key()])


class ExactRankTest(unittest.TestCase):
    def test_three_against_three_cannot_reach_alpha(self):
        # Complete separation of 3 against 3 is the most extreme labelling there is, and it
        # comes up once in 20 under the null: the registered ten against ten are needed.
        self.assertAlmostEqual(common.mann_whitney_exact([1, 2, 3], [4, 5, 6])["p"], 0.05)
        self.assertEqual(common.mann_whitney_exact([1, 2, 3], [4, 5, 6])["labelings"], 20)
        self.assertEqual(common.mann_whitney_exact(list(range(10)), list(range(10, 20)))["labelings"], 184756)
        self.assertAlmostEqual(common.mann_whitney_exact(list(range(10)), list(range(10, 20)))["p"], 1 / 184756)

    def test_agrees_with_a_brute_force_enumeration_over_labels_with_ties(self):
        rng = random.Random(7)
        for _ in range(12):
            faster = [rng.choice([1.0, 2.0, 2.0, 3.0, 4.0]) for _ in range(4)]
            other = [rng.choice([1.0, 2.0, 3.0, 3.0, 5.0]) for _ in range(4)]
            pooled = faster + other

            def u_of(a, b):
                return sum(1 for x in a for y in b if x < y) + 0.5 * sum(1 for x in a for y in b if x == y)

            observed = u_of(faster, other)
            labels = [0] * 4 + [1] * 4
            counts = 0
            for perm in set(itertools.permutations(labels)):
                side = [[v for v, l in zip(pooled, perm) if l == k] for k in (0, 1)]
                counts += u_of(*side) >= observed - 1e-9
            res = common.mann_whitney_exact(faster, other)
            self.assertAlmostEqual(res["U"], observed)
            self.assertAlmostEqual(res["p"], counts / 70)
        # The same sample on both sides: U is half the pairs, and the p-value is above one half.
        res = common.mann_whitney_exact([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(res["U"], 8)
        self.assertGreater(res["p"], 0.5)

    def test_refuses_what_it_cannot_do_exactly(self):
        with self.assertRaises(ValueError):
            common.mann_whitney_exact([], [1.0])
        with self.assertRaises(ValueError):
            common.mann_whitney_exact(list(range(18)), list(range(18)))


class Rules(unittest.TestCase):
    def test_the_primary_rule_and_its_mirror(self):
        uspex, random_ = [100.0] * 10, [103.0] * 10
        r = analyze.primary_rule(uspex, random_, 1.0, 100.0)
        self.assertTrue(r["supported"])
        self.assertFalse(r["random_faster"])
        self.assertLess(r["p"], 0.05)
        # Faster by less than E x T_ref: not supported, whatever p is.
        self.assertFalse(analyze.primary_rule([100.0] * 10, [100.5] * 10, 1.0, 100.0)["supported"])
        # Enough of a difference between the medians, but not the significance.
        self.assertFalse(analyze.primary_rule([100.0] * 5 + [104.0] * 5, [103.0] * 10, 1.0, 100.0)["supported"])
        r = analyze.primary_rule(random_, uspex, 1.0, 100.0)
        self.assertFalse(r["supported"])
        self.assertTrue(r["random_faster"])

    def test_the_kernel_goal_needs_the_threshold_and_the_stress(self):
        base = {"stock_median_us": 261.4, "best_winner": {"median_us": 230.0, "vs_stock_pct": -12.0}}
        self.assertEqual(analyze.kernel_goal(base, 0.1)["verdict"], "FAIL")
        passing = {**base, "stress": {"status": "ok", "failed": [], "runs": [{"pass": True}, {"pass": True}]}}
        self.assertEqual(analyze.kernel_goal(passing, 0.1)["verdict"], "PASS")
        self.assertAlmostEqual(analyze.kernel_goal(passing, 0.1)["threshold_pct"], 2.0)
        self.assertAlmostEqual(analyze.kernel_goal(passing, 0.8)["threshold_pct"], 2.4)
        broken = {**passing, "stress": {"status": "ok", "failed": [], "runs": [{"pass": True}, {"pass": False}]}}
        self.assertEqual(analyze.kernel_goal(broken, 0.1)["verdict"], "FAIL")
        self.assertEqual(analyze.kernel_goal({"stock_median_us": 1.0, "best_winner": None}, 0.1)["verdict"], "NO WINNER")

    def test_best_so_far_follows_the_billed_index_and_skips_rejections_and_repeats(self):
        trace = [{"eval_idx": 1, "status": "rejected_static", "elapsed_us": None},
                 {"eval_idx": 2, "status": "ok", "elapsed_us": 240.0},
                 {"eval_idx": 3, "status": "ok", "elapsed_us": 238.0, "cached": True},
                 {"eval_idx": 3, "status": "rejected_parity", "elapsed_us": None},
                 {"eval_idx": 4, "status": "ok", "elapsed_us": 250.0},
                 {"eval_idx": 5, "status": "ok", "elapsed_us": 236.0}]
        self.assertEqual(analyze.best_so_far(trace, 5), [None, 240.0, 240.0, 240.0, 236.0])
        self.assertEqual(analyze.best_so_far(trace, 7)[-1], 236.0)


class Registration(unittest.TestCase):
    def test_mock_and_shakedown_are_never_registered(self):
        prov = {"git_dirty": True, "git_head": git_head()}
        self.assertEqual(common.registration_for("mock", False, prov, False)["purpose"], "mock")
        self.assertEqual(common.registration_for("gpu", True, prov, False)["purpose"], "shakedown")
        with self.assertRaises(RuntimeError):
            common.registration_for("mock", False, prov, True)

    def test_a_registered_run_needs_the_freeze_and_a_clean_tree(self):
        before = git_commit("cc3bedb")
        self.assertEqual(common.prereg_status(before), "MISSING")
        self.assertIsNone(common.freezing_commit(before))
        with self.assertRaises(RuntimeError):
            common.registration_for("gpu", False, {"git_dirty": False, "git_head": before}, False)
        # At the head of this repository: either the registration is still a draft and the run
        # is refused, or it is frozen, a clean tree goes through and a dirty one is refused.
        status = common.prereg_status(git_head())
        self.assertIn(status, ("DRAFT", "FROZEN"))
        if status == "DRAFT":
            with self.assertRaises(RuntimeError):
                common.registration_for("gpu", False, {"git_dirty": False, "git_head": git_head()}, False)
        else:
            frozen = common.freezing_commit(git_head())
            self.assertEqual(common.prereg_status(frozen), "FROZEN")
            self.assertEqual(common.registration_for("gpu", False, {"git_dirty": False, "git_head": git_head()}, False)["freezing_commit"], frozen)
            with self.assertRaises(RuntimeError):
                common.registration_for("gpu", False, {"git_dirty": True, "git_head": git_head()}, False)

    def test_the_fixed_settings_are_the_ones_in_the_registration(self):
        text = subprocess.check_output(["git", "-C", str(common.REPO_ROOT), "show", "HEAD:PREREG_STAGE_C.md"], text=True)
        r = phase0.REGISTERED
        self.assertIn(f"--pipelines {','.join(phase0.STAGE_C_PIPELINES)}", text)
        self.assertIn(f"Primary shape and kernel: `{r['shape'][0]}x{r['shape'][1]}`, `{r['variant']}`", text)
        self.assertIn(f"`--l2-mb {r['l2_mb']} --iters {r['iters']} --rounds {r['rounds']}`", text)
        self.assertIn(f"`llm.asm` at `{common.LLM_ASM_HEAD}`", text)
        self.assertIn(f"Budget: {r['budget']} billed evaluations per run", text)
        self.assertIn(f"{r['aa_pairs']} runs x {r['aa_rounds']} rounds", text)
        self.assertIn(f"seed {r['shuffle_seed']}; stock timed after every {r['stock_every']} candidates", text)
        self.assertIn(f"Then the {r['retimed']} fastest", text)
        self.assertIn(f"re-timed in {r['passes']} shuffled", text)
        self.assertIn(f"E = max(3 x noise, {r['floor_pct']:.1f} %)", text)
        self.assertIn(f"fewer than {analyze.MIN_RUNS} runs", text)

    def test_a_run_against_another_kernel_checkout_is_not_registered(self):
        folder = Path(tempfile.gettempdir()) / "not_a_run"
        for head, problem in (("0" * 40, "at 000000000000, not at"), ("", "at an unknown commit, not at"), (None, "at an unknown commit, not at")):
            summary = {"mode": "gpu", "provenance": {"git_dirty": False, "git_head": git_head(), "llm_asm_head": head}}
            problems = analyze.registration_of({"phase0": summary}, {"phase0": folder})["problems"]
            self.assertTrue(any(f"phase0 was recorded against llm.asm {problem} {common.LLM_ASM_HEAD}" == p for p in problems), (head, problems))
        summary = {"mode": "gpu", "provenance": {"git_dirty": False, "git_head": git_head(), "llm_asm_head": common.LLM_ASM_HEAD + "0" * 33}}
        self.assertFalse(any("llm.asm" in p for p in analyze.registration_of({"phase0": summary}, {"phase0": folder})["problems"]))

    def test_the_quoted_rule_is_the_one_in_the_registration(self):
        self.assertEqual(analyze.rule_text_at("HEAD"), analyze.RULE_TEXT)
        # The rule's numbers are the script's.
        rule = " ".join(analyze.RULE_TEXT)
        self.assertIn(f"fewer than {analyze.MIN_RUNS} runs with an", rule)
        self.assertIn(f"`p < {analyze.ALPHA}`", rule)


@unittest.skipUnless(HAS_NASM, "needs nasm: the mock backend assembles every candidate")
class MockRun(unittest.TestCase):
    """Phase 0 through the analytical backend, its refusals, the analysis of its output."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="stage_c_test_")
        cls.out = Path(cls.tmp.name) / "p0"
        with contextlib.redirect_stdout(io.StringIO()):
            phase0.main(OUT + ["--out-dir", str(cls.out)])
        cls.summary = json.loads((cls.out / "summary.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_a_mock_run_writes_its_files(self):
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["aa_floor.jsonl", "retiming.jsonl", "run.log", "scan.jsonl", "summary.json"])
        s = self.summary
        self.assertFalse(s["registration"]["registered"])
        self.assertEqual((s["scan"]["scanned"], s["scan"]["timed"]), (6, 6))
        self.assertEqual(len(s["scan"]["stock_us"]), 2)
        items = {it["item"] for it in s["retiming"]["items"]}
        self.assertIn("stock", items)
        self.assertIn(s["retiming"]["t_ref"]["item"], items)
        self.assertIn(s["retiming"]["t_star"]["item"], items)
        self.assertIn(len(items), (4, 5))  # stock, the three fastest, and the default if it is not among them
        for item in s["retiming"]["items"]:
            self.assertEqual(len(item["passes_us"]), 2)
        self.assertEqual(s["E_pct"], max(3 * s["aa_floor"]["noise_pct"], 1.0))
        self.assertEqual((s["settings"]["aa_pairs"], s["settings"]["aa_rounds"]), (2, phase0.REGISTERED["aa_rounds"]))
        self.assertEqual(phase0.REGISTERED["aa_rounds"], phase0.REGISTERED["rounds"])
        self.assertEqual(len(s["aa_floor"]["pairs_us"]), 2)
        self.assertTrue(s["stock_check"]["ok"])
        # No GPU, so no readings of one.
        self.assertIsNone(s["telemetry"])
        for name in ("aa_floor.jsonl", "scan.jsonl", "retiming.jsonl"):
            rows = [json.loads(l) for l in (self.out / name).read_text(encoding="utf-8").splitlines()]
            self.assertFalse(any("telemetry" in r for r in rows), name)
        if s["verdict"] == "UNINFORMATIVE":
            self.assertIn(s["decided_by"], ("gate A", "gate B", "gate A and gate B"))
        log = (self.out / "run.log").read_text(encoding="utf-8")
        self.assertTrue(log.startswith("cmd: "))
        self.assertIn("utc_start: ", log)
        self.assertTrue(log.rstrip().endswith("exit_code: 0"))
        self.assertNotIn("\r", log)
        # Every block of timings opens with one call of stock, which is on record and in no median.
        aa = [json.loads(l) for l in (self.out / "aa_floor.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["kind"] for r in aa], ["warmup"] + ["aa"] * 4)
        self.assertEqual((aa[0]["block"], aa[0]["genome_key"], aa[0]["rounds"]), ("aa_floor", Genome.baseline().key(), s["settings"]["aa_rounds"]))
        self.assertEqual([r["pair"] for r in aa if r["kind"] == "aa"], [1, 1, 2, 2])
        scan = [json.loads(l) for l in (self.out / "scan.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["kind"] for r in scan], ["warmup"] + ["candidate"] * 3 + ["stock"] + ["candidate"] * 3 + ["stock"])
        retiming = [json.loads(l) for l in (self.out / "retiming.jsonl").read_text(encoding="utf-8").splitlines()]
        for p in (1, 2):
            self.assertEqual([r["kind"] for r in retiming if r["pass"] == p][0], "warmup")
        self.assertEqual((s["aa_floor"]["warmup_us"], s["scan"]["warmup_us"], s["retiming"]["warmup_us"]),
                         (aa[0]["elapsed_us"], scan[0]["elapsed_us"], [r["elapsed_us"] for r in retiming if r["kind"] == "warmup"]))
        self.assertTrue(all(w["genome_key"] == Genome.baseline().key() for w in [aa[0], scan[0]]))
        self.assertEqual([x for pair in s["aa_floor"]["pairs_us"] for x in pair], [r["elapsed_us"] for r in aa if r["kind"] == "aa"])

    def test_the_refusals_leave_no_folder(self):
        fresh = Path(self.tmp.name) / "fresh"
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(FileExistsError):
                phase0.main(OUT + ["--out-dir", str(self.out)])
            with self.assertRaises(ValueError):
                phase0.main(["--mode", "gpu", "--limit", "6", "--out-dir", str(fresh)])
            with self.assertRaises(ValueError):
                phase0.main(["--mode", "gpu", "--rounds", "6", "--out-dir", str(fresh)])
            if common.prereg_status(git_head()) != "FROZEN":
                with self.assertRaises(RuntimeError):
                    phase0.main(["--mode", "gpu", "--out-dir", str(fresh)])
        self.assertFalse(fresh.exists())

    def args(self, *more):
        return analyze.parse_args(["--phase0", str(self.out), *more])

    def test_the_analysis_reads_a_mock_run_as_exploratory(self):
        text, code = analyze.analyze(self.args())
        self.assertEqual(code, 2)
        self.assertIn("NOT REGISTERED", text)
        self.assertIn("recomputed", text)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(analyze.main(["--phase0", str(self.out), "--allow-unregistered"]), 0)
            self.assertEqual(analyze.main(["--phase0", str(self.out)]), 2)
        with self.assertRaises(ValueError):
            analyze.analyze(analyze.parse_args(["--phase0", str(self.out), "--confirm", str(self.out)]))

    def test_the_analysis_stops_when_a_raw_file_disagrees(self):
        for name, change in (("retiming.jsonl", lambda rows: rows[:1] + [dict(rows[1], elapsed_us=rows[1]["elapsed_us"] * 1.01)] + rows[2:]),
                             ("scan.jsonl", lambda rows: [dict(r, elapsed_us=r["elapsed_us"] * 1.01) if r["kind"] == "stock" else r for r in rows]),
                             ("aa_floor.jsonl", lambda rows: rows[1:]),  # the warm-up call taken out of the record
                             ("aa_floor.jsonl", lambda rows: [dict(rows[0], elapsed_us=rows[0]["elapsed_us"] * 1.5)] + rows[1:]),
                             ("retiming.jsonl", lambda rows: [dict(r, elapsed_us=r["elapsed_us"] * 1.5) if r["kind"] == "warmup" else r for r in rows])):
            path = self.out / name
            keep = path.read_text(encoding="utf-8")
            rows = [json.loads(l) for l in keep.splitlines()]
            path.write_text("".join(json.dumps(r) + "\n" for r in change(rows)), encoding="utf-8")
            try:
                text, code = analyze.analyze(self.args("--allow-unregistered"))
            finally:
                path.write_text(keep, encoding="utf-8")
            self.assertEqual(code, 1, name)
            self.assertIn("STOP", text, name)
        self.assertEqual(analyze.analyze(self.args())[1], 2)

    def test_the_confirmation_refuses_before_it_creates_its_folder(self):
        passed = {**self.summary, "verdict": "PROCEED", "decided_by": None}
        phase1 = {"mode": "mock", "provenance": {"git_dirty": True, "git_head": "0" * 40}, "shape": "5120x25600", "variant": "4w",
                  "budget": 300, "pipelines": list(phase0.STAGE_C_PIPELINES)}
        registration = {"registered": False, "freezing_commit": None}
        target = Path(self.tmp.name) / "c0"
        with self.assertRaises(RuntimeError):  # Phase 0 did not pass both gates.
            confirm.check_registration("mock", registration, self.summary if self.summary["verdict"] != "PROCEED" else
                                       {**self.summary, "verdict": "UNINFORMATIVE"}, phase1, self.out, target)
        with self.assertRaises(RuntimeError):  # a mock Phase 0 cannot stand behind a registered pass.
            confirm.check_registration("gpu", registration, passed, phase1, self.out, target)
        confirm.check_registration("mock", registration, passed, phase1, self.out, target)
        with self.assertRaises(FileExistsError):  # the folder exists.
            confirm.check_registration("mock", registration, passed, phase1, self.out, self.out)
        self.assertFalse(target.exists())

    def test_winners_that_are_one_binary_are_one_item(self):
        other = replace(default_start_genome(phase0.STAGE_C_PIPELINES), w_cache_policy="ef")
        default = default_start_genome(phase0.STAGE_C_PIPELINES)
        folder = Path(self.tmp.name) / "p1w"
        folder.mkdir()

        def phase1_for(genome):
            runs = []
            for method, seed in (("random", 101), ("local", 101), ("uspex", 101)):
                (folder / f"{method}_seed{seed}_best.json").write_text(json.dumps(genome.to_dict()), encoding="utf-8")
                runs.append({"method": method, "seed": seed, "best_us": 238.5, "multiseed_parity_ok": True})
            return {"runs": runs}

        with tempfile.TemporaryDirectory() as work:
            items = confirm.run_items(self.summary, phase1_for(other), folder, Path(work))
            self.assertEqual(len(items), 4)
            self.assertEqual(items[3]["item"], "winner_" + items[3]["sha256"][:12])
            self.assertEqual(len(items[3]["runs"]), 3)
            self.assertEqual(len({it["sha256"] for it in items}), 4)
            # A winner that is the default combination itself lands on the T_ref item.
            items = confirm.run_items(self.summary, phase1_for(default), folder, Path(work))
        self.assertEqual([it["item"] for it in items], ["stock", "t_ref", "t_star"])
        self.assertEqual(len(items[1]["runs"]), 3)


@unittest.skipUnless(HAS_NASM, "needs nasm: the stock check assembles the baseline genome")
class StockCheck(unittest.TestCase):
    def test_the_baseline_genome_is_the_upstream_kernel_and_nothing_else_is(self):
        with tempfile.TemporaryDirectory() as work:
            check = phase0.stock_check(Path(work))
            self.assertTrue(check["ok"])
            self.assertEqual(sorted(check["kernels"]), sorted(phase0.KERNELS))
            for name, k in check["kernels"].items():
                self.assertEqual(len(set(k["sha256"].values())), 1)
                self.assertEqual(k["bytes"], len((common.REPO_ROOT / "artifacts" / f"{name}_sm86.bin").read_bytes()))
            # The negative control: one gene off the baseline, and the image is another.
            genome = replace(default_start_genome(phase0.STAGE_C_PIPELINES), w_cache_policy="ef")
            ok, obj, _, _, reason = phase0.assemble_candidate(genome, Path(work), sm120=False)
            self.assertTrue(ok, reason)
            images = common.kernel_images(obj)
            upstream = phase0.upstream_images(Path(work))
            for name in phase0.KERNELS:
                self.assertNotEqual(images[name], upstream[name])
            self.assertNotEqual(images[phase0.KERNELS[1]], (common.REPO_ROOT / "artifacts" / f"{phase0.KERNELS[1]}_sm86.bin").read_bytes())


class FakeNvml:
    """The calls of NVML as this driver exports them, on a card in a chosen state: plain
    functions, as a loaded library gives them."""

    def __init__(self, **state) -> None:
        s = self
        s.state = {"sm_clock_mhz": 210, "mem_clock_mhz": 405, "temp_c": 29, "power_w": 4.188, "pstate": 8,
                   "util_pct": 0, "throttle_reasons": 1, **state}
        s.status = 0  # what every call answers but the harmless ones
        s.nvmlInit_v2 = lambda: 0
        s.nvmlDeviceGetHandleByIndex_v2 = lambda index, device: setattr(device._obj, "value", 4242) or 0

        def clock(device, what, value):
            value._obj.value = s.state["mem_clock_mhz"] if what == gpu_telemetry.CLOCK_MEM else s.state["sm_clock_mhz"]
            return s.status

        def temperature(device, sensor, value):
            value._obj.value = s.state["temp_c"]
            return s.status

        s.nvmlDeviceGetClockInfo, s.nvmlDeviceGetTemperature = clock, temperature
        s.nvmlDeviceGetPowerUsage = lambda device, value: setattr(value._obj, "value", round(s.state["power_w"] * 1000)) or 0
        s.nvmlDeviceGetPerformanceState = lambda device, value: setattr(value._obj, "value", s.state["pstate"]) or 0
        s.nvmlDeviceGetUtilizationRates = lambda device, util: setattr(util._obj, "gpu", s.state["util_pct"]) or 0
        s.nvmlDeviceGetCurrentClocksThrottleReasons = lambda device, value: setattr(value._obj, "value", s.state["throttle_reasons"]) or 0
        s.nvmlErrorString = lambda status: b"Fake failure"


class Telemetry(unittest.TestCase):
    """The readings of the GPU around a call of the harness: parsed, a source chosen, kept apart."""

    LINE = "210, 405, 29, 4.19, P8, 0, 0x0000000000000001\n"

    def setUp(self):
        # Before any run chose a source, and so again after the test.
        gpu_telemetry._source, gpu_telemetry._nvml = None, None
        self.addCleanup(setattr, gpu_telemetry, "_source", None)
        self.addCleanup(setattr, gpu_telemetry, "_nvml", None)

    def patch(self, obj, name, value):
        real = getattr(obj, name)
        setattr(obj, name, value)
        self.addCleanup(setattr, obj, name, real)

    def sources(self, nvml=None, tool=LINE):
        """A run whose library is `nvml` (None: it does not load) and whose nvidia-smi prints
        `tool` (None: it does not run)."""
        def load():
            if nvml is None:
                raise OSError(f"{gpu_telemetry.LIBRARY}: cannot open shared object file")
            return gpu_telemetry._Nvml(nvml)

        def read(timeout):
            return {"error": "FileNotFoundError: nvidia-smi"} if tool is None else gpu_telemetry.parse(tool)

        self.patch(gpu_telemetry, "_load_nvml", load)
        self.patch(gpu_telemetry, "_read_nvidia_smi", read)

    def test_a_line_of_nvidia_smi_is_a_reading_and_anything_else_is_an_error(self):
        reading = gpu_telemetry.parse(self.LINE)
        self.assertEqual(reading, {"sm_clock_mhz": 210, "mem_clock_mhz": 405, "temp_c": 29, "power_w": 4.19, "pstate": "P8",
                                   "util_pct": 0, "throttle_reasons": "0x0000000000000001"})
        for line in ("", "210, 405\n", "hot, 405, 29, 4.11, P8, 0, 0x0\n", "\n"):
            self.assertEqual(sorted(gpu_telemetry.parse(line)), ["error"], line)

    def test_nvml_is_the_source_where_it_says_what_nvidia_smi_says(self):
        self.sources(FakeNvml())
        first = gpu_telemetry.require()
        self.assertEqual((first["source"], first["nvml"]), ("nvml", "agrees with nvidia-smi"))
        self.assertEqual(gpu_telemetry.source(), "nvml")
        reading = gpu_telemetry.sample()
        self.assertEqual({k: v for k, v in reading.items() if k != "utc"},
                         {"sm_clock_mhz": 210, "mem_clock_mhz": 405, "temp_c": 29, "power_w": 4.188, "pstate": "P8",
                          "util_pct": 0, "throttle_reasons": "0x0000000000000001"})
        self.assertIn("utc", reading)

    def test_another_clock_or_a_library_that_does_not_load_leaves_nvidia_smi(self):
        for nvml in (FakeNvml(sm_clock_mhz=1500), FakeNvml(pstate=0), FakeNvml(power_w=9.0), None):
            gpu_telemetry._source, gpu_telemetry._nvml = None, None
            self.sources(nvml)
            first = gpu_telemetry.require()
            self.assertEqual(first["source"], "nvidia-smi")
            self.assertEqual(first["reading"]["power_w"], 4.19)
            self.assertEqual(gpu_telemetry.sample()["sm_clock_mhz"], 210)
        # The power moves between two readings of one moment; a little is not a disagreement.
        gpu_telemetry._source, gpu_telemetry._nvml = None, None
        self.sources(FakeNvml(power_w=5.5))
        self.assertEqual(gpu_telemetry.require()["source"], "nvml")

    def test_without_nvidia_smi_the_library_is_taken_and_without_both_nothing_runs(self):
        self.sources(FakeNvml(), tool=None)
        first = gpu_telemetry.require()
        self.assertEqual((first["source"], first["nvml"], first["reading"]["temp_c"]), ("nvml", "nvidia-smi not read", 29))
        self.sources(None, tool=None)
        with self.assertRaises(RuntimeError):
            gpu_telemetry.require()
        self.assertIsNone(gpu_telemetry.source())

    def test_a_reading_that_fails_halfway_says_so_and_the_run_keeps_its_source(self):
        lib = FakeNvml()
        self.sources(lib)
        gpu_telemetry.require()
        lib.status = 2
        reading = gpu_telemetry.sample()
        self.assertEqual((sorted(reading), gpu_telemetry.source()), (["error", "utc"], "nvml"))
        self.assertIn("status 2: Fake failure", reading["error"])
        lib.status = 0
        self.assertEqual(gpu_telemetry.sample()["sm_clock_mhz"], 210)

    def test_a_state_the_library_does_not_know_is_said(self):
        self.sources(FakeNvml(pstate=gpu_telemetry.PSTATE_UNKNOWN), tool=None)
        gpu_telemetry.require()
        self.assertEqual(gpu_telemetry.sample()["pstate"], "unknown")

    def test_a_timing_carries_the_readings_only_when_asked(self):
        order = []
        readings = iter([{"utc": "a", "sm_clock_mhz": 210}, {"utc": "b", "sm_clock_mhz": 1920}])
        real_sample, real_assemble = gpu_telemetry.sample, phase0.assemble_candidate

        def sample(timeout=10.0):
            order.append("read")
            return dict(next(readings))

        def assemble(genome, work, sm120=False):
            order.append("assemble")
            return True, work / "candidate_kernels.o", None, "sha", "ok"

        backend = FakeBackend({})
        evaluate = backend.evaluate

        def called(genome, **kwargs):
            order.append(kwargs)
            return evaluate(genome)

        gpu_telemetry.sample, phase0.assemble_candidate, backend.evaluate = sample, assemble, called
        try:
            row = phase0.timed(backend, default_start_genome(phase0.STAGE_C_PIPELINES), True)
            t = row["telemetry"]
            # Assembled first, so that the reading before the call comes before the call.
            self.assertEqual([o if isinstance(o, str) else "call" for o in order], ["assemble", "read", "call", "read"])
            kwargs = order[2]
            self.assertEqual(sorted(kwargs), ["compile_ms_override", "prebuilt_obj", "prebuilt_sha"])
            self.assertEqual(kwargs["prebuilt_sha"], "sha")
            self.assertFalse(Path(kwargs["prebuilt_obj"]).exists())  # the object's folder is gone afterwards
            self.assertEqual((t["before"]["utc"], t["after"]["utc"]), ("a", "b"))
            self.assertEqual(phase0.telemetry_of(row)["telemetry"]["after"]["sm_clock_mhz"], 1920)
            # Without telemetry the evaluator is given the genome alone, as the search gives it.
            order.clear()
            row = phase0.timed(backend, default_start_genome(phase0.STAGE_C_PIPELINES))
            self.assertEqual(order, [{}])
            self.assertNotIn("telemetry", row)
            self.assertEqual(phase0.telemetry_of(row), {})
        finally:
            gpu_telemetry.sample, phase0.assemble_candidate, backend.evaluate = real_sample, real_assemble, evaluate

    def test_the_summary_of_the_readings_describes_and_decides_nothing(self):
        quiet = {"utc": "a", "sm_clock_mhz": 210, "temp_c": 29, "power_w": 4.0, "pstate": "P8", "throttle_reasons": "0x1"}
        busy = {"utc": "b", "sm_clock_mhz": 1920, "temp_c": 41, "power_w": 150.0, "pstate": "P2", "throttle_reasons": "0x0"}

        def pair(after, before=quiet):
            return {"before": before, "after": after}

        s = gpu_telemetry.summarize([pair(busy), pair({**busy, "temp_c": 43, "sm_clock_mhz": 1890}), pair({"utc": "c", "error": "gone"}, {"error": "gone"})])
        self.assertEqual((s["calls"], s["readings"]), (3, {"before": 2, "after": 2}))
        self.assertEqual((s["temp_c"]["min"], s["temp_c"]["median"], s["temp_c"]["max"]), (41, 42, 43))
        self.assertEqual((s["sm_clock_mhz"]["min"], s["sm_clock_mhz"]["max"]), (1890, 1920))
        self.assertEqual((s["pstates_after"], s["throttle_reasons_after"]), (["P2"], ["0x0"]))
        self.assertIsNone(gpu_telemetry.summarize([]))
        unread = gpu_telemetry.summarize([pair({"error": "gone"}, {"error": "gone"})])
        self.assertEqual((unread["calls"], unread["readings"]), (1, {"before": 0, "after": 0}))
        self.assertIn("not read in this mode", gpu_telemetry.describe(None))
        self.assertIn("read through nvml and recorded, not weighed", gpu_telemetry.describe({"source": "nvml", "all": s}))
        self.assertIn("SM clock 1890-1920 MHz", gpu_telemetry.describe({"source": "nvml", "all": s}))
        self.assertIn("not read in this run", gpu_telemetry.describe({"all": unread}))


class Confirmation(unittest.TestCase):
    def registered_summaries(self) -> tuple[dict, dict, dict]:
        phase0_summary = {"settings": phase0.settings_of(phase0.parse_args(["--out-dir", "unused"])), "stock_check": {"ok": True}}
        phase1_summary = {"mode": "gpu", "shape": "5120x25600", "variant": "4w", "budget": 300, "pipelines": list(phase0.STAGE_C_PIPELINES),
                          "l2_mb": 3, "iters": 32, "rounds": 4}
        confirm_summary = {
            "settings": {"passes": 5, "shuffle_seed": 20261214, "stress": 5000, "parity_seeds": [101, 202, 303]},
            "runs": [{"method": m, "seed": s} for m in analyze.METHODS for s in analyze.EXPECTED_SEEDS],
            "inputs": {"phase1_excluded_runs": []},
        }
        return phase0_summary, phase1_summary, confirm_summary

    def test_registered_settings_are_checked_on_what_ran(self):
        p0, p1, c = self.registered_summaries()
        self.assertEqual(analyze.registered_settings_problems(p0, p1, c), [])
        self.assertEqual(analyze.registered_settings_problems(p0, None, None), [])
        # A run lost to a second device fault was started on its seed: registered, and the
        # rule on the minimum sample says whether enough runs remain.
        lost = c["runs"].pop()
        c["inputs"]["phase1_excluded_runs"] = [{**lost, "attempts": 2, "reason": "device fault twice"}]
        self.assertEqual(analyze.registered_settings_problems(p0, p1, c), [])
        # A seed that never ran is another matter.
        c["runs"].pop()
        problems = analyze.registered_settings_problems(p0, p1, c)
        self.assertEqual(len(problems), 1)
        self.assertIn("`uspex` was started on seeds", problems[0])
        self.assertIn("1010", problems[0])  # started, and lost after
        self.assertNotIn("909", problems[0])  # never started
        # Phase 1 at another timing, from its summary and from its command line alike.
        p1["rounds"] = 6
        self.assertIn("phase1: rounds 6 against the registered 4", analyze.registered_settings_problems(p0, p1, c))
        p1["rounds"] = 4
        # A Phase 0 without the check that stock is the upstream kernel is not the registered one.
        p0["stock_check"]["ok"] = False
        self.assertTrue(any("upstream kernel" in p for p in analyze.registered_settings_problems(p0, p1, c)))
        del p0["stock_check"]
        self.assertTrue(any("upstream kernel" in p for p in analyze.registered_settings_problems(p0, p1, c)))

    def test_the_settings_of_phase1_come_from_its_summary_and_else_from_its_command_line(self):
        with tempfile.TemporaryDirectory(prefix="stage_c_settings_") as tmp:
            folder = Path(tmp)
            (folder / "run.log").write_text("cmd: --mode gpu --rounds 4 --l2-mb 3 --iters 32 --shape 5120 25600\n", encoding="utf-8")
            self.assertEqual(confirm.phase1_settings({}, folder), {"rounds": 4, "l2_mb": 3, "iters": 32})
            self.assertEqual(confirm.phase1_settings({"rounds": 4}, folder), {"rounds": 4, "l2_mb": 3, "iters": 32})
            # What the search records in its summary wins over the command line.
            self.assertEqual(confirm.phase1_settings({"l2_mb": 5}, folder), {"rounds": 4, "l2_mb": 5, "iters": 32})

    def test_a_winner_that_failed_parity_takes_t_ref_and_stays(self):
        items = [
            {"item": "t_ref", "median_us": 238.5, "runs": [], "parity": {"ok": True}},
            {"item": "winner_a", "median_us": 226.0, "runs": [{"method": "uspex", "seed": 101}], "parity": {"ok": True}},
            {"item": "winner_b", "median_us": 220.0, "runs": [{"method": "uspex", "seed": 202}, {"method": "random", "seed": 101}],
             "parity": {"ok": False}},
        ]
        runs, failures = confirm.endpoints(items)
        self.assertEqual(failures, 2)
        self.assertEqual([(r["method"], r["seed"], r["T_w"], r["endpoint"]) for r in runs],
                         [("uspex", 101, 226.0, "winner"), ("uspex", 202, 238.5, "t_ref"), ("random", 101, 238.5, "t_ref")])
        # In a mock pass parity is not run: nothing is a failure.
        runs, failures = confirm.endpoints([{**it, "parity": {"ok": None}} for it in items])
        self.assertEqual((failures, runs[1]["T_w"]), (0, 220.0))


class ReadingsOfEveryCall(unittest.TestCase):
    """A run as on the GPU, on a backend that needs no GPU: every call of the harness has its
    two readings, in the A/A floor and around the stock of the scan too, and the summary
    counts every call."""

    def test_every_call_of_a_run_is_read_and_counted(self):
        reading = {"utc": "2026-12-14T00:00:00Z", "sm_clock_mhz": 1935, "mem_clock_mhz": 7500, "temp_c": 40,
                   "power_w": 60.0, "pstate": "P0", "util_pct": 100, "throttle_reasons": "0x0000000000000000"}
        real = phase0.make_backend, phase0.assemble_candidate, phase0.stock_check, gpu_telemetry.sample, gpu_telemetry.source
        phase0.make_backend = lambda a, rounds: FakeBackend({})
        phase0.assemble_candidate = lambda genome, work, sm120=False: (True, Path(work) / "candidate_kernels.o", None, "sha", "ok")
        phase0.stock_check = lambda work: {"ok": True, "kernels": {}}  # of its own elsewhere
        gpu_telemetry.sample = lambda timeout=10.0: dict(reading)
        gpu_telemetry.source = lambda: "nvml"
        try:
            args = phase0.parse_args(["--mode", "gpu", "--limit", "6", "--aa-pairs", "2", "--passes", "2", "--retimed", "3",
                                      "--stock-every", "3", "--out-dir", "unused"])
            with tempfile.TemporaryDirectory(prefix="stage_c_read_") as tmp:
                out = args.out_dir = Path(tmp) / "run"
                out.mkdir()
                with contextlib.redirect_stdout(io.StringIO()):
                    summary = phase0.run_phase0(args, {"registered": False, "purpose": "test"}, {"git_dirty": True}, "utc", instrument=False,
                                                gpu={"source": "nvml", "reading": reading, "nvml": "agrees with nvidia-smi"})
                files = {name: [json.loads(l) for l in (out / name).read_text(encoding="utf-8").splitlines()]
                         for name in ("aa_floor.jsonl", "scan.jsonl", "retiming.jsonl")}
        finally:
            phase0.make_backend, phase0.assemble_candidate, phase0.stock_check, gpu_telemetry.sample, gpu_telemetry.source = real
        calls = sum(len(v) for v in files.values())
        for name, rows in files.items():
            self.assertTrue(all(r.get("telemetry") == {"before": reading, "after": reading} for r in rows), name)
        t = summary["telemetry"]
        self.assertEqual((t["source"], t["start"]["source"]), ("nvml", "nvml"))
        self.assertEqual((t["aa_floor"]["calls"], len(files["aa_floor.jsonl"])), (5, 5))  # the call of stock that opens the floor, and two pairs
        self.assertEqual((t["scan"]["calls"], len(files["scan.jsonl"])), (9, 9))  # the call that opens the scan, six candidates, the stock after every three
        retimed = 2 * (1 + len(summary["retiming"]["items"]))  # two passes, each opened by a call of stock
        self.assertTrue(all(r["genome_key"] == Genome.baseline().key() and "telemetry" in r
                            for rows in files.values() for r in rows if r.get("kind") == "warmup"))
        self.assertEqual((t["retiming"]["calls"], len(files["retiming.jsonl"])), (retimed, retimed))
        self.assertEqual(t["all"], {**t["all"], "calls": calls})
        self.assertEqual(t["all"]["readings"], {"before": calls, "after": calls})
        self.assertEqual((t["all"]["temp_c"]["min"], t["all"]["power_w"]["max"], t["all"]["pstates_after"]), (40, 60.0, ["P0"]))
        self.assertEqual(summary["aa_floor"]["noise_pct"], 0.0)  # stock against the same stock
        self.assertIn("read through nvml", gpu_telemetry.describe(t))


class WarmUp(unittest.TestCase):
    def test_the_warm_up_is_one_call_of_stock_and_a_rejection_stops_the_run(self):
        calls = []

        class Backend(FakeBackend):
            def evaluate(self, genome, **_):
                calls.append(genome.key())
                return super().evaluate(genome)

        with contextlib.redirect_stdout(io.StringIO()):
            row = phase0.warm_up(Backend({}), "scan", False)
            numbered = phase0.warm_up(Backend({}), "retiming", False, number=3, rounds=4)
        self.assertEqual(calls, [Genome.baseline().key()] * 2)
        self.assertEqual(row, {"kind": "warmup", "block": "scan", "genome_key": Genome.baseline().key(), "elapsed_us": 261.5})
        self.assertEqual((numbered["pass"], numbered["rounds"]), (3, 4))

        class Rejecting(FakeBackend):
            def evaluate(self, genome, **_):
                return EvalResult(genome.key(), "fake", "rejected_parity", "parity_bench", None, None, False, 0.0, 0.0)

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                phase0.warm_up(Rejecting({}), "scan", False)


class FakeBackend:
    """Timings chosen by genome, no assembly: the gates and the analysis on known numbers."""

    def __init__(self, times: dict[str, float]) -> None:
        self.times = times

    def evaluate(self, genome, **_):
        us = self.times.get(genome.key(), 261.5 if genome.pipeline_mode == "baseline_w_pp" else 236.0)
        return EvalResult(genome.key(), "fake", "ok", "ok", us, 0.0, True, 0.0, 0.0)


def write_phase1(folder: Path, seeds: int) -> dict:
    """A Phase 1 output as the search writes it: winners, traces of 300 evaluations, a summary."""
    folder.mkdir()
    (folder / "run.log").write_text("cmd: --mode gpu --rounds 4 --l2-mb 3 --iters 32\n", encoding="utf-8")
    runs = []
    for method in analyze.METHODS:
        for seed in analyze.EXPECTED_SEEDS[:seeds]:
            genome = replace(default_start_genome(phase0.STAGE_C_PIPELINES), w_cache_policy="ef", unroll_ptr_stride=4)
            (folder / f"{method}_seed{seed}_best.json").write_text(json.dumps(genome.to_dict()), encoding="utf-8")
            trace = [{"eval_idx": i, "status": "ok", "elapsed_us": 240.0 - 0.1 * i, "cached": False} for i in range(1, 301)]
            (folder / f"{method}_seed{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in trace), encoding="utf-8")
            runs.append({"method": method, "seed": seed, "best_us": 210.0, "multiseed_parity_ok": True})
    summary = {"mode": "mock", "shape": "5120x25600", "variant": "4w", "budget": 300, "pipelines": list(phase0.STAGE_C_PIPELINES),
               "provenance": {"git_dirty": True, "git_head": "0" * 40}, "runs": runs, "excluded_runs": []}
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return summary


@unittest.skipUnless(HAS_NASM, "needs nasm: the stock check and the mock confirmation assemble")
class Chain(unittest.TestCase):
    """Phase 0 on chosen numbers, a synthetic Phase 1, a mock confirmation, the analysis."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="stage_c_chain_")
        cls.root = Path(cls.tmp.name)
        cls.phase0 = cls.root / "p0"
        genomes = phase0.macro_combinations()
        fastest = genomes[2], genomes[3]  # the first is the default combination itself
        times = {default_start_genome(phase0.STAGE_C_PIPELINES).key(): 238.5, fastest[0].key(): 228.0, fastest[1].key(): 228.2}
        args = phase0.parse_args(["--mode", "mock", "--out-dir", str(cls.phase0)])
        cls.fastest = [g.to_dict() for g in fastest]
        real = phase0.make_backend
        phase0.make_backend = lambda a, rounds: FakeBackend(times)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                phase0.main(["--mode", "mock", "--out-dir", str(cls.phase0)])
        finally:
            phase0.make_backend = real
        cls.summary0 = json.loads((cls.phase0 / "summary.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_phase0_passes_both_gates_on_numbers_chosen_to_pass(self):
        s = self.summary0
        self.assertEqual((s["verdict"], s["decided_by"]), ("PROCEED", None))
        self.assertEqual((s["scan"]["scanned"], s["scan"]["timed"], len(s["scan"]["stock_us"])), (864, 864, 36))
        self.assertAlmostEqual(s["aa_floor"]["noise_pct"], 0.0)
        self.assertAlmostEqual(s["E_pct"], 1.0)
        self.assertAlmostEqual(s["retiming"]["t_star"]["median_us"], 228.0)
        self.assertAlmostEqual(s["retiming"]["t_ref"]["median_us"], 238.5)
        self.assertAlmostEqual(s["gate_a"]["G_pct"], (238.5 - 228.0) / 238.5 * 100)
        self.assertAlmostEqual(s["gate_b"]["q"], 2 / 864)
        self.assertAlmostEqual(s["gate_b"]["P"], 1 - (1 - 2 / 864) ** 300)
        self.assertEqual(s["retiming"]["t_star"]["genome"], self.fastest[0])
        self.assertEqual(len(s["retiming"]["items"]), 12)
        rows = [json.loads(l) for l in (self.phase0 / "retiming.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 65)  # five passes of twelve items, and the call of stock that opens each
        warm = [r for r in rows if r["kind"] == "warmup"]
        self.assertEqual([(w["pass"], w["block"], w["genome_key"], w["elapsed_us"]) for w in warm],
                         [(p, "retiming", Genome.baseline().key(), 261.5) for p in range(1, 6)])
        for p in range(1, 6):
            block = [r for r in rows if r["pass"] == p]
            self.assertEqual(block[0]["kind"], "warmup")  # first in its pass, in the order of the file
            self.assertEqual(sorted(r["position"] for r in block[1:]), list(range(1, 13)))
        rows = [r for r in rows if r["kind"] != "warmup"]
        orders = [tuple(r["item"] for r in sorted((r for r in rows if r["pass"] == p), key=lambda r: r["position"])) for p in range(1, 6)]
        self.assertGreater(len(set(orders)), 1)
        # The warm-up calls are on record and in no median.
        self.assertEqual((s["aa_floor"]["warmup_us"], s["scan"]["warmup_us"], s["retiming"]["warmup_us"]), (261.5, 261.5, [261.5] * 5))
        self.assertTrue(all(len(it["passes_us"]) == 5 for it in s["retiming"]["items"]))
        self.assertEqual(s["retiming"]["stock"]["median_us"], 261.5)
        text, code = analyze.analyze(analyze.parse_args(["--phase0", str(self.phase0)]))
        self.assertEqual(code, 2)
        self.assertIn("Phase 0 verdict: both gates pass", text)

    def check_chain(self, seeds: int):
        p1 = self.root / f"p1_{seeds}"
        write_phase1(p1, seeds)
        out = self.root / f"c_{seeds}"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(confirm.main(["--mode", "mock", "--passes", "2", "--phase0", str(self.phase0), "--phase1", str(p1),
                                           "--out-dir", str(out)]), 0)
            code = analyze.main(["--phase0", str(self.phase0), "--phase1", str(p1), "--confirm", str(out),
                                 "--curves", str(self.root / f"curves_{seeds}.csv"), "--allow-unregistered"])
        self.assertEqual(code, 0)
        return out, (self.root / "analysis.md")

    def test_ten_seeds_give_the_verdict(self):
        out, _ = self.check_chain(10)
        text = analyze.analyze(analyze.parse_args(["--phase0", str(self.phase0), "--phase1", str(self.root / "p1_10"), "--confirm", str(out)]))[0]
        self.assertIn("\n".join(analyze.RULE_TEXT), text)
        self.assertIn("Runs with an endpoint: 30", text)
        self.assertIn("Exact one-sided Mann-Whitney U", text)
        self.assertIn("**Verdict: ", text)
        self.assertIn("184756 labelings", text)
        self.assertIn("**Kernel goal: FAIL.**", text)  # no stress in a mock pass
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(summary["runs"]), 30)
        self.assertEqual(len(summary["items"]), 4)  # one winner binary for all thirty runs
        self.assertEqual(summary["parity_failures"], 0)
        # Each pass opens with one call of stock: on record, and in no median.
        rows = [json.loads(l) for l in (out / "confirmation.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(summary["warmup_us"], [r["elapsed_us"] for r in rows if r["kind"] == "warmup"])
        for p in (1, 2):
            block = [r for r in rows if r["pass"] == p]
            self.assertEqual((block[0]["kind"], block[0]["genome_key"]), ("warmup", Genome.baseline().key()))
            self.assertEqual(sorted(r["position"] for r in block[1:]), [1, 2, 3, 4])
        self.assertTrue(all(len(it["passes_us"]) == 2 for it in summary["items"]))
        self.assertNotIn(summary["warmup_us"][0], [it["median_us"] for it in summary["items"] if it["item"] != "stock"])
        curves = (self.root / "curves_10.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(curves), 1 + 30 * 300)
        # Without the flag a mock chain is exploratory and exits with 2.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(analyze.main(["--phase0", str(self.phase0), "--phase1", str(self.root / "p1_10"), "--confirm", str(out)]), 2)

    def test_fewer_than_eight_runs_in_a_method_is_uninformative(self):
        out, _ = self.check_chain(7)
        text = analyze.analyze(analyze.parse_args(["--phase0", str(self.phase0), "--phase1", str(self.root / "p1_7"), "--confirm", str(out)]))[0]
        self.assertIn("**UNINFORMATIVE: fewer than 8 runs with an endpoint in a compared method.**", text)
        self.assertNotIn("**Verdict: ", text)
        self.assertNotIn("Exact one-sided Mann-Whitney U", text)


if __name__ == "__main__":
    unittest.main()
