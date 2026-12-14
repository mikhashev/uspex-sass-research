"""Tests of e2e_analyze.py on synthetic runs with known effects.

Run from this folder: python -m unittest test_e2e_analyze
"""

import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import e2e_analyze as ea

ORDERS = (("A", "B", "D", "C"), ("B", "C", "A", "D"), ("C", "D", "B", "A"), ("D", "A", "C", "B"))


def synthetic(effects: dict, noise_pct: float, seed: int = 1, blocks: int = 16, prefill_shift: dict | None = None,
              parity: dict | None = None, model: str = "m.gguf") -> list[dict]:
    """Rows as three_arms.py writes them: decode time of arm X = 1000 * (1 + effects[X]/100), times noise."""
    rnd = random.Random(seed)
    rows = []
    ids = parity or {a: [1, 2, 3] for a in "ABCD"}
    for a in "ABCD":
        rows.append({"kind": "parity", "model": model, "arm": a, "returncode": 0, "token_ids": ids[a]})
    rows.append({"kind": "warmup", "model": model, "arm": "A", "returncode": 0, "perf": {"decode_ms": 2000, "prefill_ms": 50, "decode_tps": 1}})
    for b in range(blocks):
        for a in ORDERS[b % 4]:
            d = 1000 * (1 + effects.get(a, 0) / 100) * (1 + rnd.gauss(0, noise_pct) / 100)
            p = 30 * (1 + (prefill_shift or {}).get(a, 0) / 100) * (1 + rnd.gauss(0, 0.05) / 100)
            rows.append({"kind": "timed", "model": model, "block": b + 1, "arm": a, "returncode": 0,
                         "perf": {"decode_ms": d, "prefill_ms": p, "decode_tps": 512 / d * 1000}})
    return rows


class SignInterval(unittest.TestCase):
    def test_ranks_for_twelve_blocks(self):
        k, cov = ea.sign_interval_rank(12, 0.05 / 6)
        self.assertEqual(k, 2)
        self.assertAlmostEqual(cov, 1 - 2 * 13 / 4096)
        k, cov = ea.sign_interval_rank(12, 0.05)
        self.assertEqual(k, 3)
        self.assertAlmostEqual(cov, 1 - 2 * 79 / 4096)

    def test_ranks_for_sixteen_blocks(self):
        k, cov = ea.sign_interval_rank(16, 0.05 / 6)
        self.assertEqual(k, 3)
        self.assertAlmostEqual(cov, 0.99582, places=5)
        k, cov = ea.sign_interval_rank(16, 0.05)
        self.assertEqual(k, 4)
        self.assertAlmostEqual(cov, 0.97873, places=5)

    def test_too_few_blocks_give_no_interval(self):
        self.assertEqual(ea.sign_interval_rank(5, 0.05 / 6)[0], 0)


class Verdicts(unittest.TestCase):
    def run_effects(self, effects, noise=0.1, **kw):
        return ea.analyse(synthetic(effects, noise, **kw), 1.0)

    def test_known_effects(self):
        res = self.run_effects({"B": -2.0, "C": 0.0, "D": -2.0})
        m = res["models"]["m.gguf"]
        self.assertTrue(res["analysable"])
        self.assertEqual(m["primary"]["kernel: B against A"]["verdict"], "FASTER")
        self.assertEqual(m["primary"]["rule: C against A"]["verdict"], "NO EFFECT OF MDE OR MORE")
        est = m["primary"]["kernel: B against A"]["estimate"]
        self.assertAlmostEqual(est, 100 * math.log(0.98), delta=0.15)
        self.assertAlmostEqual(m["times"]["B"]["time_reduction_pct_vs_A"], 2.0, delta=0.2)
        self.assertFalse(m["compromised"])

    def test_slower_and_below_mde(self):
        m = self.run_effects({"B": 1.5, "C": -0.5, "D": 0}, noise=0.02)["models"]["m.gguf"]
        self.assertEqual(m["primary"]["kernel: B against A"]["verdict"], "SLOWER")
        self.assertEqual(m["primary"]["rule: C against A"]["verdict"], "BELOW MDE")

    def test_noise_too_large_is_inconclusive(self):
        m = self.run_effects({"B": -1.0, "C": 0, "D": 0}, noise=3.0)["models"]["m.gguf"]
        self.assertEqual(m["primary"]["kernel: B against A"]["verdict"], "INCONCLUSIVE")

    def test_one_wild_call_does_not_move_the_verdict(self):
        rows = synthetic({"B": -2.0, "C": 0, "D": -2}, 0.1)
        wild = next(r for r in rows if r["kind"] == "timed" and r["arm"] == "B" and r["block"] == 5)
        wild["perf"]["decode_ms"] *= 1.05
        m = ea.analyse(rows, 1.0)["models"]["m.gguf"]
        self.assertEqual(m["primary"]["kernel: B against A"]["verdict"], "FASTER")

    def test_prefill_control(self):
        m = self.run_effects({"B": -2, "C": 0, "D": -2}, prefill_shift={"C": 3.0})["models"]["m.gguf"]
        self.assertTrue(m["prefill_control"]["C against A"]["fails"])
        self.assertTrue(m["compromised"])

    def test_interaction(self):
        m = self.run_effects({"B": -2, "C": -1, "D": -3}, noise=0.02)["models"]["m.gguf"]
        self.assertAlmostEqual(m["secondary"]["interaction: (D-C) - (B-A)"]["estimate"], 0, delta=0.1)


class Problems(unittest.TestCase):
    def test_failed_call_makes_the_run_not_analysable(self):
        rows = synthetic({"B": -1}, 0.1)
        rows[10]["returncode"] = 1
        res = ea.analyse(rows, 0.5)
        self.assertFalse(res["analysable"])

    def test_held_parity(self):
        ids = {"A": [1, 2, 3], "B": [1, 2, 4], "C": [1, 9], "D": [1, 9]}
        res = ea.analyse(synthetic({}, 0.1, parity=ids), 0.5)
        self.assertFalse(res["analysable"])
        held = res["parity"]["m.gguf"]["held"]
        self.assertEqual([(e["arm"], e["equal"], e["common_prefix"]) for e in held], [("B", False, 2), ("D", True, 2)])
        rec = res["parity"]["m.gguf"]["recorded"]
        self.assertEqual([(e["arm"], e["common_prefix"]) for e in rec], [("C", 1), ("D", 1)])

    def test_timed_calls_without_parity(self):
        rows = [r for r in synthetic({"B": -2}, 0.1) if r["kind"] != "parity"]
        self.assertFalse(ea.analyse(rows, 0.5)["analysable"])

    def test_a_stop_of_the_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "calls.jsonl").write_text("\n".join(json.dumps(r) for r in synthetic({"B": -2}, 0.1)) + "\n", encoding="utf-8")
            (run / "summary.json").write_text(json.dumps({"stopped": "an Xid line"}), encoding="utf-8")
            self.assertEqual(ea.main([str(run)]), 2)

    def test_cli_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "calls.jsonl").write_text("\n".join(json.dumps(r) for r in synthetic({"B": -2}, 0.1)) + "\n", encoding="utf-8")
            self.assertEqual(ea.main([str(run), "--out", str(run / "analysis.md")]), 0)
            self.assertIn("FASTER", (run / "analysis.md").read_text(encoding="utf-8"))
            self.assertTrue((run / "analysis.json").is_file())


if __name__ == "__main__":
    unittest.main()
