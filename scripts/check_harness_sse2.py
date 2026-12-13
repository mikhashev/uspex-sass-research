#!/usr/bin/env python3
"""Offline SSE2 ISA + ELF64 symbol-resolution check for standalone harness/q81_bench.asm and its checker driver."""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

from paths import ARTIFACTS_DIR, DENSE_DIR, HTTP_SERVER_DIR, LLM_ASM_DIR, REPO_ROOT, SHARED_DIR, find_tool

HARNESS_DIR = REPO_ROOT / "harness"
CHECK_DIR = ARTIFACTS_DIR / "harness_check"
NASM_EXE = find_tool("nasm", "NASM_EXE")
NDISASM_EXE = find_tool("ndisasm", "NDISASM_EXE")

sys.path.insert(0, str(LLM_ASM_DIR / "scripts"))
import check_isa  # type: ignore


def _read_cstr(blob: bytes, off: int) -> str:
    end = blob.find(b"\x00", off)
    return blob[off : (len(blob) if end == -1 else end)].decode("utf-8", errors="replace")


def parse_elf64_obj(obj_path: Path) -> tuple[bytes, set[str], set[str]]:
    """Return (.text bytes, defined global symbols, undefined extern symbols)."""
    data = obj_path.read_bytes()
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    secs = []
    for i in range(e_shnum):
        sh_name, sh_type, _, _, sh_offset, sh_size, sh_link, _, _, sh_entsize = struct.unpack_from(
            "<IIQQQQIIQQ", data, e_shoff + i * e_shentsize
        )
        secs.append((sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize))
    shstr = data[secs[e_shstrndx][2] : secs[e_shstrndx][2] + secs[e_shstrndx][3]]

    text_bytes = b""
    defined: set[str] = set()
    undefined: set[str] = set()
    for sh_name, sh_type, sh_off, sh_sz, sh_link, sh_entsize in secs:
        if _read_cstr(shstr, sh_name) == ".text":
            text_bytes = data[sh_off : sh_off + sh_sz]
        if sh_type == 2:
            strtab = data[secs[sh_link][2] : secs[sh_link][2] + secs[sh_link][3]]
            entsize = sh_entsize or 24
            for i in range(sh_sz // entsize):
                st_name, st_info, _, st_shndx, _, _ = struct.unpack_from("<IBBHQQ", data, sh_off + i * entsize)
                if st_name == 0:
                    continue
                sym = _read_cstr(strtab, st_name)
                bind = st_info >> 4
                if st_shndx == 0:
                    undefined.add(sym)
                elif bind in (1, 2):
                    defined.add(sym)
    return text_bytes, defined, undefined


def assemble_obj(src: Path, obj_out: Path, sm120: bool) -> None:
    cmd = [
        str(NASM_EXE),
        "-Werror",
        "-f",
        "elf64",
        "-DSSE2=1",
        "-I",
        str(HARNESS_DIR) + os.sep,
        "-I",
        str(DENSE_DIR) + os.sep,
        "-I",
        str(HTTP_SERVER_DIR) + os.sep,
        "-I",
        str(SHARED_DIR) + os.sep,
    ]
    if sm120:
        cmd.append("-DSASS_SM120")
    cmd.extend(["-o", str(obj_out), str(src)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"NASM failed for {src} (sm120={sm120}):\n{res.stdout}\n{res.stderr}")


def scan_text_sse2(text_bytes: bytes, tmp_bin: Path) -> tuple[int, list[str]]:
    tmp_bin.write_bytes(text_bytes)
    dis = subprocess.run([str(NDISASM_EXE), "-b", "64", str(tmp_bin)], capture_output=True, text=True, check=True).stdout
    bad = []
    count = 0
    for line in dis.splitlines():
        m = re.match(r"^[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(.*)$", line)
        if not m:
            continue
        insn = m.group(1).strip()
        if not insn or insn.startswith("-"):
            continue
        parts = insn.split(None, 1)
        mnem = parts[0].lower()
        ops = parts[1] if len(parts) > 1 else ""
        while mnem in check_isa.PREFIXES and ops:
            p2 = ops.split(None, 1)
            mnem = p2[0].lower()
            ops = p2[1] if len(p2) > 1 else ""
        count += 1
        if check_isa.SSE2_DENY.match(mnem):
            bad.append(f"{mnem} {ops}".strip())
    return count, bad


def check_arch(arch: str, sm120: bool) -> dict:
    out_dir = CHECK_DIR / arch
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        "q81_bench": (HARNESS_DIR / "q81_bench.asm", True),
        "q81_checker_test": (HARNESS_DIR / "q81_checker_test.asm", True),
        "kernels_sm86": (DENSE_DIR / "kernels_sm86.asm", False),
        "nvrm": (DENSE_DIR / "nvrm.asm", True),
        "syscalls": (SHARED_DIR / "syscalls.asm", True),
        "math": (SHARED_DIR / "math.asm", True),
    }

    all_defined: set[str] = set()
    all_undefined: set[str] = set()
    obj_reports = {}
    bench_defined: set[str] = set()
    total_beyond = 0

    for name, (src, check_sse2_flag) in sources.items():
        obj = out_dir / f"{name}.o"
        assemble_obj(src, obj, sm120=sm120)
        text_bytes, defined, undefined = parse_elf64_obj(obj)
        all_defined |= defined
        all_undefined |= undefined
        if name == "q81_bench":
            bench_defined = defined
        entry = {"text_bytes": len(text_bytes), "defined_globals": len(defined), "externs": len(undefined)}
        if check_sse2_flag:
            insn_cnt, bad = scan_text_sse2(text_bytes, out_dir / f"{name}.text.bin")
            entry["instructions"] = insn_cnt
            entry["beyond_sse2_count"] = len(bad)
            entry["sample_bad"] = bad[:10]
            total_beyond += len(bad)
        obj_reports[name] = entry

    unresolved = sorted(all_undefined - all_defined)
    if "_start" not in bench_defined:
        raise RuntimeError(f"{arch}: _start is not defined as global in q81_bench.o")
    if unresolved:
        raise RuntimeError(f"{arch}: unresolved ELF64 symbols: {unresolved}")
    if total_beyond != 0:
        raise RuntimeError(f"{arch}: found {total_beyond} instructions beyond SSE2")

    return {
        "arch": arch,
        "sm120": sm120,
        "sse2_flag": 1,
        "has_entry_start": "_start" in bench_defined,
        "unresolved_symbols": unresolved,
        "total_beyond_sse2": total_beyond,
        "objects": obj_reports,
    }


def main() -> None:
    report = {"sm86": check_arch("sm86", sm120=False), "sm120": check_arch("sm120", sm120=True)}
    out_json = ARTIFACTS_DIR / "stage_b_harness_check.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}")
    for arch in ("sm86", "sm120"):
        r = report[arch]
        print(
            f"  {arch}: unresolved={len(r['unresolved_symbols'])}, total_beyond_sse2={r['total_beyond_sse2']}, "
            f"q81_bench_text={r['objects']['q81_bench']['text_bytes']}B "
            f"({r['objects']['q81_bench']['instructions']} insns)"
        )


if __name__ == "__main__":
    main()
