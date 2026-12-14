#!/usr/bin/env python3
"""Tests of `three_arms.py`, the driver of the end-to-end check.

The reader of the token ids is held to the twelve real records of step 0 (`sanity_arm_a/` to
`sanity_arm_d/`: what the engine printed on stderr, and the ids `sanity.py` kept then) and to
the real record of the parity call of the registration (`parity_setting_a/`: 512 ids of the
prompt under their header, 128 generated under the other, the perf block after them), so that
a reader that looks for the ids anywhere else cannot pass again. The criteria are held to the
comparison recorded then (`sanity_compare_step0.txt`). The driver as a whole is dry-run on
stand-ins that print on the streams the engine prints on, and its records are read by the
analysis of the registration. That last test takes a reading of the GPU and the kernel log of
the host and is skipped where they are not to be had.

Run from this folder: python3 -m unittest test_three_arms
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e2e_analyze  # noqa: E402
import three_arms  # noqa: E402

MODELS = ("Qwen3-0.6B-Q4_K_M", "Qwen3-1.7B-Q4_K_M", "Qwen3-4B-Q4_K_M")
ARMS = ("a", "b", "c", "d")


def step0(arm: str, model: str) -> tuple[dict, str]:
    """The record `sanity.py` kept of a call, and the stderr of that call."""
    folder = HERE / f"sanity_arm_{arm}"
    rows = [json.loads(line) for line in (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    row = next(r for r in rows if r["model"] == f"{model}.gguf")
    return row, (folder / f"{model}.stderr.txt").read_text(encoding="utf-8")


class Reader(unittest.TestCase):
    def test_gives_the_ids_of_every_record_of_step0(self):
        for arm in ARMS:
            for model in MODELS:
                with self.subTest(arm=arm, model=model):
                    kept, stderr = step0(arm, model)
                    found = three_arms.token_ids(stderr)
                    self.assertEqual(found["Gen token IDs"], kept["token_ids"]["Gen token IDs"][0])
                    self.assertEqual(found["Prompt token IDs"], kept["token_ids"]["Prompt token IDs"][0])

    def test_gives_the_ids_of_the_registered_parity_call(self):
        # the parity call of the registration, on the synthesized prompt of 512 tokens, made on arm A
        # with the stderr kept: 512 numbers under the prompt's header, 128 under the other, the perf block after
        folder = HERE / "parity_setting_a"
        stderr = (folder / "Qwen3-0.6B-Q4_K_M.stderr.txt").read_text(encoding="utf-8")
        kept = json.loads((folder / "calls.jsonl").read_text(encoding="utf-8").splitlines()[0])
        found = three_arms.token_ids(stderr)
        self.assertEqual(found["Prompt token IDs"], [(i + 100) & 0x3FFF for i in range(512)])
        self.assertEqual(found["Gen token IDs"], kept["token_ids"]["Gen token IDs"][0])
        self.assertEqual(len(found["Gen token IDs"]), 128)
        self.assertIn("Prefill: 512 tok in", stderr)                              # numbers that are not ids
        self.assertEqual(sorted(found), ["Gen token IDs", "Prompt token IDs"])

    def test_nothing_where_the_headers_are_not(self):
        # the first start stopped on a reader that took every integer of stdout for an id
        self.assertEqual(three_arms.token_ids("The capital of France is **Paris**. 123 456\n"), {})
        self.assertEqual(three_arms.token_ids(""), {})
        stderr = "Loading /some/where/model.gguf\n[..] Prompt tokens: 3\nPrefill: 19 tok in 6.53 ms (2911.15 tok/s)\n"
        self.assertEqual(three_arms.token_ids(stderr), {})

    def test_one_list_per_header_however_many_lines(self):
        stderr = "Gen token IDs: 1 2 \nGen token IDs: 3\nPrompt token IDs: 7 8 9 \n"
        self.assertEqual(three_arms.token_ids(stderr), {"Gen token IDs": [1, 2, 3], "Prompt token IDs": [7, 8, 9]})


class Criteria(unittest.TestCase):
    def test_reproduce_the_comparison_of_step0(self):
        for model in MODELS:
            tokens = {arm.upper(): step0(arm, model)[0]["token_ids"]["Gen token IDs"][0] for arm in ARMS}
            criteria = three_arms.criteria_of(tokens)
            self.assertTrue(criteria["strict_hold"], model)
            self.assertEqual([(c["arm"], c["against"]) for c in criteria["strict"]], [("B", "A"), ("D", "C")])
            self.assertTrue(all(c["equal"] for c in criteria["recorded"]), model)      # as sanity_compare_step0.txt recorded it

    def test_a_strict_pair_that_does_not_hold(self):
        criteria = three_arms.criteria_of({"A": [1, 2, 3], "B": [1, 4, 3], "C": [1, 2, 3], "D": [1, 2, 3, 4]})
        self.assertFalse(criteria["strict_hold"])
        self.assertEqual([(c["arm"], c["first_difference"], c["tokens_more"]) for c in criteria["strict"]], [("B", 1, 0), ("D", None, 1)])
        with self.assertRaises(KeyError):
            three_arms.criteria_of({"A": [1], "B": [1]})                             # two engines are not a design


class Design(unittest.TestCase):
    def test_the_orders_are_balanced(self):
        self.assertTrue(three_arms.balanced(three_arms.ORDERS[3]))
        self.assertTrue(three_arms.balanced(three_arms.ORDERS[4]))
        self.assertFalse(three_arms.balanced((("A", "B", "C", "D"), ("B", "A", "D", "C"), ("C", "D", "A", "B"), ("D", "C", "B", "A"))))

    def test_the_registration_names_the_arms_with_their_hashes(self):
        table = three_arms.registered_engines("HEAD")
        self.assertEqual(sorted(table), ["A", "B", "C", "D"])
        for binary, pack in table.values():
            self.assertGreaterEqual(len(binary), 16)
            self.assertTrue(re.fullmatch(r"[0-9a-f]{16,}", binary) and re.fullmatch(r"[0-9a-f]{16,}", pack), (binary, pack))


def gpu_and_kernel_log_are_to_be_had() -> bool:
    if not (shutil.which("nvidia-smi") and shutil.which("journalctl")):
        return False
    try:
        return subprocess.run(["journalctl", "-k", "-n", "1", "--no-pager"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@unittest.skipUnless(gpu_and_kernel_log_are_to_be_had(), "takes a reading of the GPU and the kernel log of the host")
class DryRun(unittest.TestCase):
    """The driver on stand-ins in the engine's format; no engine is called."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        (root / "tiny.gguf").write_bytes(b"a stand-in for a model file: only its name, size and hash are read\n")
        self.engines = {}
        for arm in "ABCD":
            wrapper = root / arm / "asm-llm-gpu"
            wrapper.parent.mkdir()
            wrapper.write_text(f'#!/bin/sh\nFAKE_ARM={arm} exec "{sys.executable}" "{HERE / "stand_in_engine.py"}" "$@"\n', encoding="utf-8")
            wrapper.chmod(0o755)
            self.engines[arm] = wrapper

    def run_driver(self, out: Path, arms: dict, blocks: int = 4, env: dict | None = None) -> int:
        import os
        old = dict(os.environ)
        os.environ.update(env or {})
        try:
            argv = [part for name, path in arms.items() for part in ("--arm", f"{name}={path}")]
            return three_arms.main([*argv, "--models", str(Path(self.folder.name)), "--names", "tiny.gguf", "--blocks", str(blocks),
                                    "--bench-pp", "512", "--bench-tg", "512", "--parity-tokens", "128", "--parity-seed", "42", "--gpu", "0", "--out-dir", str(out)])
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_a_faithful_run_is_read_by_the_analysis(self):
        out = Path(self.folder.name) / "run"
        self.assertEqual(self.run_driver(out, self.engines), 0)
        rows = [json.loads(line) for line in (out / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        parity = {r["arm"]: r for r in rows if r["kind"] == "parity"}
        self.assertEqual(sorted(parity), ["A", "B", "C", "D"])
        for arm, r in parity.items():                              # read from stderr, where the engine prints them
            self.assertEqual(r["token_ids"], list(range(5000, 5128)))
            self.assertEqual(r["prompt_ids"], [(i + 100) & 0x3FFF for i in range(512)])
            kept = (out / f"parity_{arm}_tiny.stderr.txt").read_text(encoding="utf-8")      # and that stderr is in the folder
            self.assertEqual(three_arms.token_ids(kept)["Gen token IDs"], r["token_ids"])
        self.assertEqual(sum(r["kind"] == "timed" for r in rows), 16)
        result = e2e_analyze.analyse(rows, mde=1.0, stopped=json.loads((out / "summary.json").read_text(encoding="utf-8")).get("stopped"))
        self.assertTrue(result["analysable"], result["problems"])

    def test_a_strict_pair_that_does_not_hold_stops_before_the_blocks(self):
        out = Path(self.folder.name) / "stopped"
        self.assertEqual(self.run_driver(out, self.engines, env={"FAKE_ARM_THAT_DIFFERS": "D"}), three_arms.STOPPED)
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertIn("D against C first differs at token 64", summary["stopped"])
        rows = [json.loads(line) for line in (out / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertFalse([r for r in rows if r["kind"] == "timed"])
        self.assertFalse(e2e_analyze.analyse(rows, mde=1.0, stopped=summary["stopped"])["analysable"])

    def test_the_refusals_come_before_the_folder(self):
        out = Path(self.folder.name) / "refused"
        out.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_driver(out, self.engines)
        with self.assertRaises(ValueError):
            self.run_driver(Path(self.folder.name) / "blocks", self.engines, blocks=6)      # six is not a multiple of four orders
        self.assertFalse((Path(self.folder.name) / "blocks").exists())


if __name__ == "__main__":
    unittest.main()
