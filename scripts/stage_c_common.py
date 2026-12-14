#!/usr/bin/env python3
"""What the Stage C scripts share: the registration checks, provenance, the run
log and the exact rank test. The scripts are stage_c_phase0.py,
stage_c_confirm.py and stage_c_analyze.py, and follow PREREG_STAGE_C.md.

A run that decides the registration is bound to the commit that froze it: the
script refuses, before it creates its output folder, unless PREREG_STAGE_C.md
reads FROZEN at the commit it records and the tree is clean (CHECKLIST.md, rule 2
and "Run scripts"). A mock run, or a shakedown run that times the default
combination and stock only, is written down as not registered.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import platform
import struct
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for entry in (REPO_ROOT, Path(__file__).resolve().parent):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from search.run_search import _RunLogContext, _collect_provenance, _utc_now  # noqa: E402

PREREG = "PREREG_STAGE_C.md"
FROZEN = "FROZEN"
MAX_LABELINGS = 3_000_000
LLM_ASM_HEAD = "f7b06d2"  # the commit of the kernel checkout every timing of the registration is against


def prereg_status(commit: str) -> str:
    """The status word of PREREG_STAGE_C.md as the commit has it: FROZEN, DRAFT or MISSING."""
    res = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{commit}:{PREREG}"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return "MISSING"
    for line in res.stdout.splitlines():
        if line.startswith("**Status:**"):
            return line.split("**Status:**", 1)[1].strip().split()[0].strip(",").upper()
    return "MISSING"


def freezing_commit(git_head: str) -> str | None:
    """The latest commit at or before git_head at which PREREG_STAGE_C.md became FROZEN
    (the one before it was not), if the file is FROZEN at git_head; else None."""
    if prereg_status(git_head) != FROZEN:
        return None
    res = subprocess.run(["git", "-C", str(REPO_ROOT), "log", "--format=%H", git_head, "--", PREREG], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return None
    history = res.stdout.split()
    for i, commit in enumerate(history):
        if prereg_status(commit) == FROZEN and (i == len(history) - 1 or prereg_status(history[i + 1]) != FROZEN):
            return commit
    return None


def _tool_version(argv: list[str]) -> str | None:
    try:
        res = subprocess.run(argv, capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line for line in (res.stdout + res.stderr).splitlines() if line.strip()]
    return lines[-1].strip() if lines else None


def sha256_file(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def stage_provenance() -> dict[str, object]:
    """What search/run_search.py records, and the rest a Stage C number depends on: the
    scripts, the harness, the status of the registration and the tools."""
    prov: dict[str, object] = dict(_collect_provenance())
    prov["scripts_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted((REPO_ROOT / "scripts").glob("*.py"))
    }
    prov["harness"] = {
        "q81_bench_sha256": sha256_file(REPO_ROOT / "harness" / "build" / "q81_bench"),
        "q81_bench_asm_sha256": sha256_file(REPO_ROOT / "harness" / "q81_bench.asm"),
    }
    prov["prereg_status"] = prereg_status(str(prov["git_head"]))
    prov["tools"] = {
        "python": platform.python_version(),
        "nasm": _tool_version(["nasm", "-v"]),
        "nvdisasm": _tool_version(["nvdisasm", "--version"]),
        "gpu": _tool_version(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
    }
    return prov


def registration_for(mode: str, shakedown: bool, provenance: dict[str, object], require_clean: bool) -> dict[str, object]:
    """The refusal before the folder exists (CHECKLIST.md, "Order inside the script")."""
    dirty = bool(provenance["git_dirty"])
    if require_clean and dirty:
        raise RuntimeError("Refusing run: git working tree is dirty (--require-clean)")
    if mode != "gpu":
        return {"registered": False, "purpose": "mock", "freezing_commit": None}
    if shakedown:
        return {"registered": False, "purpose": "shakedown", "freezing_commit": None}
    head = str(provenance["git_head"])
    frozen = freezing_commit(head)
    if frozen is None:
        raise RuntimeError(
            f"Refusing run: {PREREG} is not {FROZEN} at {head[:12]}; a Stage C run is bound to the freezing commit. "
            "A run that times the default combination and stock only is --shakedown."
        )
    if dirty:
        raise RuntimeError("Refusing registered run: git working tree is dirty")
    return {"registered": True, "purpose": "registered", "freezing_commit": frozen}


def open_run_log(out_dir: Path, raw_argv: list[str], utc_start: str, provenance: dict[str, object]) -> _RunLogContext:
    return _RunLogContext(out_dir / "run.log", raw_argv, utc_start, provenance)


def mann_whitney_exact(faster: list[float], other: list[float]) -> dict[str, float | int]:
    """Exact one-sided Mann-Whitney for "the first sample is faster than the second".

    U counts the pairs (x in faster, y in other) with x < y, a tie counting one half,
    through mid-ranks. The null distribution is enumerated over every labelling of
    the pooled ranks, so the p-value is exact with ties as without; the test is the
    probability of a U at least as large as the one observed.
    """
    n1, n2 = len(faster), len(other)
    if not n1 or not n2:
        raise ValueError("both samples must be non-empty")
    labelings = math.comb(n1 + n2, n1)
    if labelings > MAX_LABELINGS:
        raise ValueError(f"{labelings} labelings is too many to enumerate: the exact test needs smaller samples")
    pooled = faster + other
    ranks = [sum(1 for w in pooled if w < v) + (sum(1 for w in pooled if w == v) + 1) / 2 for v in pooled]
    offset = n2 * (n2 + 1) / 2

    def u_of(indices) -> float:
        # The rank sum of the sample left out, less its least possible sum: the
        # number of pairs its members lose, which is the pairs the faster side wins.
        return sum(ranks) - sum(ranks[i] for i in indices) - offset

    u_obs = u_of(range(n1))
    at_least = sum(1 for indices in itertools.combinations(range(n1 + n2), n1) if u_of(indices) >= u_obs - 1e-9)
    return {"U": u_obs, "p": at_least / labelings, "labelings": labelings}


def kernel_images(obj_path: Path) -> dict[str, bytes]:
    """The image of every kernel of an assembled SASS object, the ELF section from
    `sass_kernels_start` to `sass_kernels_end`, each kernel from its symbol to the next."""
    data = obj_path.read_bytes()
    shoff = struct.unpack_from("<Q", data, 40)[0]
    shentsize, shnum, _ = struct.unpack_from("<HHH", data, 58)
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    sections = [data[h[4]: h[4] + h[5]] for h in headers]
    symbols: dict[str, tuple[int, int]] = {}
    for h in headers:
        if h[1] != 2:  # SHT_SYMTAB
            continue
        strtab = sections[h[6]]
        step = h[9] or 24
        for i in range(h[5] // step):
            name, info, _, shndx, value, _ = struct.unpack_from("<IBBHQQ", data, h[4] + i * step)
            if name and shndx and (info >> 4) in (1, 2):
                end = strtab.find(b"\x00", name)
                symbols[strtab[name:end].decode("utf-8", "replace")] = (value, shndx)
    start, index = symbols["sass_kernels_start"]
    end, end_index = symbols["sass_kernels_end"]
    if end_index != index or not 0 <= start < end <= len(sections[index]):
        raise RuntimeError(f"{obj_path.name}: sass_kernels_start and sass_kernels_end do not bound one section")
    image = sections[index][start:end]
    kernels = sorted((value - start, name) for name, (value, shndx) in symbols.items()
                     if shndx == index and name.startswith("k_") and start <= value < end)
    return {name: image[off: kernels[i + 1][0] if i + 1 < len(kernels) else len(image)] for i, (off, name) in enumerate(kernels)}
