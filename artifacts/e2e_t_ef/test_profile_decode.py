#!/usr/bin/env python3
"""Tests of `profile_decode.py`, the driver of the decode profile.

The reader of the traces is held to the records of the engine's profiling build as its source
has them (sixteen bytes a QMD: the offset of the kernel, a word, the timestamp) through the
stand-in that writes them, `stand_in_profile_engine.py`, with a kernel pack the test assembles,
so that the names are read with `nm` as in a run. The driver as a whole is dry-run on the
stand-ins: its calls, their order, the files it keeps, its summary and its stops. That last test
takes a reading of the GPU and the kernel log of the host and is skipped where they are not to be
had. No GPU is called.

Run from this folder: python3 -m unittest test_profile_decode
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import profile_compare  # noqa: E402
import profile_decode  # noqa: E402
import stand_in_profile_engine as stand_in  # noqa: E402

LAYERS, STEPS, PREFILL = 2, 128, 2


class Pack(unittest.TestCase):
    """A kernel pack as the test assembles it, and the names read from it."""

    @classmethod
    def setUpClass(cls):
        if not shutil.which("nasm"):
            raise unittest.SkipTest("nasm is not on this host")
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.pack = Path(cls.folder.name) / "kernels_sm86.o"
        source = Path(cls.folder.name) / "pack.asm"
        source.write_text(stand_in.pack_source(), encoding="utf-8")
        subprocess.run(["nasm", "-f", "elf64", "-o", str(cls.pack), str(source)], check=True)
        cls.names = profile_decode.kernel_names(cls.pack)

    def test_every_kernel_by_its_offset(self):
        self.assertEqual(self.names, stand_in.by_offset())


class Reader(unittest.TestCase):
    def read(self, layers: int = LAYERS, steps: int = STEPS, prefill: int = PREFILL, broken: bool = False) -> dict:
        return profile_decode.read_trace(stand_in.trace(layers, steps, prefill, broken), stand_in.by_offset(), layers)

    def test_the_decode_steps_and_what_they_hold(self):
        found = self.read()
        self.assertEqual((found["chains"], found["chain_lengths"], found["decode_steps"], found["records_per_step"]), (130, {"4": 2, "20": 128}, 128, 20))
        self.assertAlmostEqual(found["step_us"]["mean"], 28.6, places=9)             # two layers of 11.5 us, then 1.0, 4.0 and 0.6
        self.assertEqual(found["step_us"]["min"], found["step_us"]["max"])
        # the stages of the engine's own profile_qmd.py: five norms a step (two a layer and the last), the last kernel selects the token
        self.assertEqual(found["stage_us"], {"RMSNorm": 5.0, "Q, K and V": 4.0, "Attention and RoPE": 2.6,
                                             "Gate, Up and SwiGLU": 7.4, "Down projection": 5.0, "LM head": 4.0, "Select token": 0.6})
        self.assertEqual(found["kernel_us"]["k_matvec_q4_k_q8_1_4w"], 9.0)          # Q, K and V twice and Down twice
        self.assertNotIn("k_embed_q6_k", found["kernel_us"])                        # the step opens with the embedding: it is counted from nothing
        self.assertEqual(found["launches_per_step"], {"k_rmsnorm": 5.0, "k_matvec_q4_k_q8_1_4w": 4.0, "k_rope": 2.0, "k_gqa": 2.0,
                                                      "k_matvec_q4_k_q8_1": 2.0, "k_swiglu": 2.0, "k_matvec_q6_k": 1.0, "k_argmax": 1.0})

    def test_another_depth(self):
        found = self.read(layers=4, steps=64, prefill=1)
        self.assertEqual((found["decode_steps"], found["records_per_step"]), (64, 36))
        self.assertAlmostEqual(found["step_us"]["mean"], (4 * 11500 + 5600) / 1e3, places=9)

    def test_what_cannot_be_read(self):
        with self.assertRaisesRegex(ValueError, "unordered"):
            self.read(broken=True)
        with self.assertRaisesRegex(ValueError, "no decode steps"):
            self.read(steps=8)                                                        # fewer than sixteen steps
        with self.assertRaisesRegex(ValueError, "not a multiple of 16"):
            profile_decode.graphs_of(b"\0" * 15, stand_in.by_offset())
        data = bytearray(stand_in.trace(2, 20, 0, False))
        data[16 * 10:16 * 10 + 4] = b"\xff" * 4                                    # the kernel of the third record of the first step is named by nothing
        with self.assertRaisesRegex(ValueError, "no kernel"):
            profile_decode.graphs_of(bytes(data), stand_in.by_offset())
        with self.assertRaisesRegex(ValueError, "against"):
            profile_decode.decode_chains([[()] * 20] * 30 + [[()] * 4] * 20)       # two lengths near each other: no step to read


class Design(unittest.TestCase):
    def test_the_engines_and_the_models_as_given(self):
        self.assertEqual(list(profile_decode.arms_of(["C=x", "A=y"])), ["A", "C"])
        for bad in (["c=x"], ["A=x", "A=y"], ["A"], ["AB=x"], [""]):
            with self.assertRaises(ValueError):
                profile_decode.arms_of(bad)

        arms = {"A": Path("x"), "C": Path("y")}
        self.assertEqual(profile_decode.engine_args_of(["C=--kv-fp16", "A=--bench 2048 --raw"], arms), {"A": ["--bench", "2048", "--raw"], "C": ["--kv-fp16"]})
        self.assertEqual(profile_decode.engine_args_of([], arms), {})
        for bad in (["F=--kv-fp16"], ["A=--kv-fp16", "A=--raw"], ["a=--kv-fp16"], ["A"], ["A=   "]):
            with self.assertRaises(ValueError):
                profile_decode.engine_args_of(bad, arms)

        class Args:
            names, layers, models, rounds = "a.gguf,b.gguf", "28,36", Path("/m"), 2
        self.assertEqual([(m.name, k) for m, k in profile_decode.models_of(Args())], [("a.gguf", 28), ("b.gguf", 36)])
        for names, layers, rounds in (("a.gguf", "28,36", 2), ("a.gguf,a.gguf", "28,28", 2), ("a.gguf", "28,0", 2), ("a.gguf", "28", 0), ("", "", 1)):
            Args.names, Args.layers, Args.rounds = names, layers, rounds
            with self.assertRaises(ValueError):
                profile_decode.models_of(Args())

    def test_the_combination_of_calls(self):
        one = profile_decode.read_trace(stand_in.trace(LAYERS, STEPS, PREFILL, False), stand_in.by_offset(), LAYERS)
        other = dict(one, step_us=dict(one["step_us"], mean=one["step_us"]["mean"] + 1.0))
        both = profile_decode.combine([one, other])
        self.assertEqual((both["calls"], both["decode_steps"], both["step_us_by_call"]), (2, 256, [28.6, 29.6]))
        self.assertAlmostEqual(both["stage_share_pct"]["RMSNorm"], 100 * 5.0 / 28.6, places=9)
        self.assertAlmostEqual(sum(both["kernel_share_pct"].values()), 100.0, places=9)


def gpu_and_kernel_log_are_to_be_had() -> bool:
    if not (shutil.which("nvidia-smi") and shutil.which("journalctl") and shutil.which("nasm")):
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
        (root / "models").mkdir()
        (root / "models" / "tiny.gguf").write_bytes(b"a stand-in for a model file: only its name, size and hash are read\n")
        source = root / "pack.asm"
        source.write_text(stand_in.pack_source(), encoding="utf-8")
        self.engines = {}
        for arm in "AC":
            wrapper = root / arm / "asm-llm-gpu"
            wrapper.parent.mkdir()
            subprocess.run(["nasm", "-f", "elf64", "-o", str(wrapper.with_name("kernels_sm86.o")), str(source)], check=True)
            # the stand-in of C writes a trace that cannot be read when FAKE_TRACE_BROKEN_ARM names it
            broken = '[ "${FAKE_TRACE_BROKEN_ARM:-}" = C ] && export FAKE_TRACE_BROKEN=1\n' if arm == "C" else ""
            wrapper.write_text(f'#!/bin/sh\nexport FAKE_ARM={arm}\n{broken}exec "{sys.executable}" "{HERE / "stand_in_profile_engine.py"}" "$@"\n',
                               encoding="utf-8")
            wrapper.chmod(0o755)
            self.engines[arm] = wrapper

    def run_driver(self, out: Path, arms=tuple("AC"), rounds: int = 2, env: dict | None = None, extra: tuple = ()) -> int:
        old = dict(os.environ)
        os.environ.update(env or {})
        try:
            argv = [part for name in arms for part in ("--arm", f"{name}={self.engines[name]}")]
            return profile_decode.main([*argv, "--models", str(Path(self.folder.name) / "models"), "--names", "tiny.gguf", "--layers", "2",
                                         "--rounds", str(rounds), "--gpu", "0", "--out-dir", str(out), *extra])
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_a_faithful_run_and_what_it_keeps(self):
        out = Path(self.folder.name) / "run"
        self.assertEqual(self.run_driver(out), 0)
        rows = [json.loads(line) for line in (out / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual([(r["arm"], r["round"]) for r in rows], [("A", 1), ("C", 1), ("C", 2), ("A", 2)])   # the order turns between rounds
        for r in rows:
            self.assertEqual((r["returncode"], r["read"]["decode_steps"]), (0, 128))
            self.assertEqual(r["perf"]["decode_tokens"], 128)
            self.assertEqual(r["trace_bytes"], 16 * (8 + 128 * 20))
            self.assertTrue((out / r["trace"]).is_file() and (out / r["trace"].replace(".fd3.bin", ".fd4.bin")).is_file())
            self.assertNotIn(str(self.folder.name), json.dumps(r))                                             # no path in the records
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertIsNone(summary["stopped"])
        engines = summary["models"]["tiny.gguf"]["engines"]
        self.assertEqual(sorted(engines), ["A", "C"])
        self.assertEqual((engines["A"]["calls"], engines["A"]["decode_steps"]), (2, 256))
        self.assertAlmostEqual(engines["A"]["step_us"]["mean"], 28.6, places=9)
        self.assertEqual(summary["kernel_log"]["xid"], 0)
        text = (out / "profile.txt").read_text(encoding="utf-8")
        self.assertIn("A, by stage", text)
        self.assertIn("C, by kernel", text)
        self.assertIn("k_matvec_q4_k_q8_1_4w", text)

    def test_the_same_engine_two_ways(self):
        out = Path(self.folder.name) / "two-ways"
        self.engines["F"] = self.engines["C"]                                  # the binary of C under another name
        self.assertEqual(self.run_driver(out, arms=("C", "F"), rounds=1, extra=("--engine-arg", "F=--kv-fp16", "--keep-stdout")), 0)
        rows = [json.loads(line) for line in (out / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual([(r["arm"], r["round"]) for r in rows], [("C", 1), ("F", 1)])
        kept = [p for p in out.iterdir() if p.name.endswith(".stdout.bin")]
        self.assertEqual(sorted(p.name for p in kept), ["tiny.C1.stdout.bin", "tiny.F1.stdout.bin"])   # the text of the engine is kept as it came
        self.assertTrue(all(p.stat().st_size > 0 for p in kept))
        self.assertTrue(all("stdout.bin" not in json.dumps(r) for r in rows))   # the rows of the calls are as before, and without a path
        self.assertTrue(all(str(self.folder.name) not in json.dumps(r) for r in rows))
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["setting"]["engine_args"], {"F": ["--kv-fp16"]})
        engines = summary["models"]["tiny.gguf"]["engines"]
        self.assertEqual((engines["C"]["kernel_us"]["k_gqa"], engines["F"]["kernel_us"]["k_gqa"]), (1.6, 0.8))     # two layers a step
        self.assertEqual((engines["C"]["step_us"]["mean"], engines["F"]["step_us"]["mean"]), (28.6, 27.8))
        self.assertEqual(summary["provenance"]["engines"]["F"]["sha256"], summary["provenance"]["engines"]["C"]["sha256"])
        self.assertIn("steps read in 1 call(s); with --kv-fp16", (out / "profile.txt").read_text(encoding="utf-8"))
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(profile_compare.main([str(out), "--a", "C", "--b", "F"]), 0)          # the two arms side by side
        lines = printed.getvalue().splitlines()
        self.assertIn("      k_gqa                                                 1.60      0.80     -0.80", lines)
        self.assertEqual(sum("the two generated the same 128 tokens" in line for line in lines), 1)
        self.assertTrue(any("by kernel, us a step: 1 differ" in line for line in lines))
        self.assertFalse((Path(self.folder.name) / "run-none").exists())
        plain = Path(self.folder.name) / "plain"                             # without the option nothing of stdout is kept
        self.assertEqual(self.run_driver(plain, arms=("C",), rounds=1), 0)
        self.assertEqual([p.name for p in plain.iterdir() if p.name.endswith(".stdout.bin")], [])

    def test_a_trace_that_cannot_be_read_stops_the_run_and_what_came_before_stands(self):
        out = Path(self.folder.name) / "stopped"
        self.assertEqual(self.run_driver(out, env={"FAKE_TRACE_BROKEN_ARM": "C"}), profile_decode.STOPPED)
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertIn("the trace of C on tiny.gguf cannot be read: incomplete or unordered QMD timestamps", summary["stopped"])
        self.assertEqual(sorted(summary["models"]["tiny.gguf"]["engines"]), ["A"])                 # A's call came before and was read
        rows = [json.loads(line) for line in (out / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual([(r["arm"], r["round"]) for r in rows], [("A", 1)])

    def test_the_refusals_come_before_the_folder(self):
        out = Path(self.folder.name) / "refused"
        with self.assertRaises(FileExistsError):
            self.run_driver(out.parent)                                           # the folder of the dry-run exists
        real = profile_decode.stage_provenance
        profile_decode.stage_provenance = lambda: dict(real(), git_dirty=True)
        try:
            with self.assertRaisesRegex(RuntimeError, "not clean"):
                self.run_driver(out, rounds=1, extra=("--require-clean",))
        finally:
            profile_decode.stage_provenance = real
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
