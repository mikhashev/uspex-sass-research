#!/usr/bin/env python3
"""Checks that harness/kernels_q81_set.asm assembles to the SASS of the upstream set.

The Makefile's KERNELS_ASM hook lets a candidate search assemble that file in
place of llm.asm's kernels_sm86.asm: 0.2 s instead of 1.4 s per genome. To be
that small it leaves out every upstream include and copies the constants and the
pad macro the dp4a kernel file takes from two of them. A copy that drifts would
put a different kernel under every timing taken with the hook, so this assembles
both files (SM86 and SM120) and requires the minimal image to be a 256-byte
aligned block of the full one, met exactly once. Needs nasm, no GPU.
"""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from paths import DENSE_DIR, REPO_ROOT  # noqa: E402

try:
    import check_harness_sse2 as harness_build  # noqa: E402  (needs nasm and llm.asm)
except (FileNotFoundError, ImportError):
    harness_build = None

HARNESS_DIR = REPO_ROOT / "harness"
FULL_SET = DENSE_DIR / "kernels_sm86.asm"
MINIMAL_SET = HARNESS_DIR / "kernels_q81_set.asm"
KERNELS = ("k_matvec_q4_k_q8_1", "k_matvec_q4_k_q8_1_4w")


def _read_cstr(blob: bytes, off: int) -> str:
    end = blob.find(b"\x00", off)
    return blob[off : (len(blob) if end == -1 else end)].decode("utf-8", errors="replace")


def sections_and_symbols(obj_path: Path) -> tuple[list[bytes], dict[str, tuple[int, int]]]:
    """Return (section bytes by index, global symbol -> (value, section index))."""
    data = obj_path.read_bytes()
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    shstr = data[headers[e_shstrndx][4] : headers[e_shstrndx][4] + headers[e_shstrndx][5]]
    sections = [data[h[4] : h[4] + h[5]] for h in headers]
    symbols: dict[str, tuple[int, int]] = {}
    for h in headers:
        if h[1] != 2:  # SHT_SYMTAB
            continue
        strtab = sections[h[6]]
        entsize = h[9] or 24
        for i in range(h[5] // entsize):
            st_name, st_info, _, st_shndx, st_value, _ = struct.unpack_from("<IBBHQQ", data, h[4] + i * entsize)
            if st_name and st_shndx and (st_info >> 4) in (1, 2):
                symbols[_read_cstr(strtab, st_name)] = (st_value, st_shndx)
    return sections, symbols


def _image(obj_path: Path) -> tuple[bytes, dict[str, int]]:
    """Return the bytes from sass_kernels_start to sass_kernels_end and the global symbols in it."""
    sections, symbols = sections_and_symbols(obj_path)
    start, index = symbols["sass_kernels_start"]
    end = symbols["sass_kernels_end"][0]
    if symbols["sass_kernels_end"][1] != index or not 0 <= start < end <= len(sections[index]):
        raise RuntimeError(f"{obj_path.name}: sass_kernels_start and sass_kernels_end do not bound one section")
    return sections[index][start:end], {name: value - start for name, (value, _) in symbols.items()}


@unittest.skipUnless(harness_build, "needs nasm and llm.asm next to the repo")
class KernelsSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="q81_kernels_set_")
        cls.addClassCleanup(tmp.cleanup)
        out = Path(tmp.name)
        cls.images = {}
        for arch, sm120 in (("sm86", False), ("sm120", True)):
            for name, src in (("full", FULL_SET), ("minimal", MINIMAL_SET)):
                obj = out / f"{arch}_{name}.o"
                harness_build.assemble_obj(src, obj, sm120=sm120)
                cls.images[(arch, name)] = _image(obj)

    def test_minimal_image_is_an_aligned_block_of_the_full_set(self):
        for arch in ("sm86", "sm120"):
            with self.subTest(arch=arch):
                full, full_syms = self.images[(arch, "full")]
                minimal, minimal_syms = self.images[(arch, "minimal")]
                self.assertLess(len(minimal), len(full) // 4, "the minimal set is not the small one")
                pos = full.find(minimal)
                self.assertGreaterEqual(pos, 0, "the minimal image is not a block of the full set")
                self.assertEqual(full.find(minimal, pos + 1), -1, "the minimal image occurs twice in the full set")
                self.assertEqual(pos % 256, 0, "the kernels would sit at another alignment inside the uploaded image")
                for kernel in KERNELS:
                    self.assertIn(kernel, minimal_syms, f"{kernel} is missing from the minimal set")
                    self.assertEqual(minimal_syms[kernel], full_syms[kernel] - pos, f"{kernel} moved inside the image")


if __name__ == "__main__":
    unittest.main()
