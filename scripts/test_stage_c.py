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
import shutil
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
from search.algorithms import default_start_genome  # noqa: E402
from search.genome import Genome  # noqa: E402

HAS_NASM = shutil.which("nasm") is not None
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
            self.assertEqual(common.registration_for("gpu", False, {"git_dirty": False, "git_head": git_head()})["freezing_commit"], frozen)
            with self.assertRaises(RuntimeError):
                common.registration_for("gpu", False, {"git_dirty": True, "git_head": git_head()}, False)

    def test_the_quoted_rule_is_the_one_in_the_registration(self):
        self.assertEqual(analyze.rule_text_at("HEAD"), analyze.RULE_TEXT)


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
        if s["verdict"] == "UNINFORMATIVE":
            self.assertIn(s["decided_by"], ("gate A", "gate B", "gate A and gate B"))
        log = (self.out / "run.log").read_text(encoding="utf-8")
        self.assertTrue(log.startswith("cmd: "))
        self.assertIn("utc_start: ", log)
        self.assertTrue(log.rstrip().endswith("exit_code: 0"))
        self.assertNotIn("\r", log)
        scan = [json.loads(l) for l in (self.out / "scan.jsonl").read_text().splitlines()]
        self.assertEqual([r["kind"] for r in scan], ["candidate"] * 3 + ["stock"] + ["candidate"] * 3 + ["stock"])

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
                             ("scan.jsonl", lambda rows: [dict(r, elapsed_us=r["elapsed_us"] * 1.01) if r["kind"] == "stock" else r for r in rows])):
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

    def test_the_settings_of_phase1_come_from_its_command_line(self):
        log = Path(self.tmp.name) / "p1"
        log.mkdir()
        (log / "run.log").write_text("cmd: --mode gpu --rounds 4 --l2-mb 3 --iters 32 --shape 5120 25600\n", encoding="utf-8")
        self.assertEqual(confirm.phase1_settings({}, log), {"rounds": 4, "l2_mb": 3, "iters": 32})
        self.assertEqual(confirm.phase1_settings({"rounds": 4}, log), {"rounds": 4, "l2_mb": 3, "iters": 32})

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


if __name__ == "__main__":
    unittest.main()
