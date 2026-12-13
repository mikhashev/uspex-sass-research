#!/usr/bin/env python3
"""Offline SSE2/VEX ISA audit for all 4 host objects of `test_q4k_bench` (zero edits to llm.asm)."""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

from paths import ARTIFACTS_DIR, DENSE_DIR, LLM_ASM_DIR, Q4K_DIR, SHARED_DIR, find_tool

SSE2_DIR = ARTIFACTS_DIR / "sse2_check"
NASM_EXE = find_tool("nasm", "NASM_EXE")
NDISASM_EXE = find_tool("ndisasm", "NDISASM_EXE")

sys.path.insert(0, str(LLM_ASM_DIR / "scripts"))
import check_isa  # type: ignore

WRAPPER_SRC = "\n".join(
    [
        "%ifndef SSE2",
        "%define SSE2 1",
        "%endif",
        "%if SSE2",
        '%include "sse2_compat.inc"',
        "%macro vmaxsd 3",
        "    __V3N maxsd, %1, %2, %3",
        "%endmacro",
        "%macro vsqrtsd 3",
        "    sqrtsd %1, %3",
        "%endmacro",
        "%macro vcvtss2si 2",
        "    cvtss2si %1, %2",
        "%endmacro",
        "%macro vandpd 3",
        "    __V3C andpd, %1, %2, %3",
        "%endmacro",
        "%endif",
        '%include "test_q4k_bench_sse2_copy.asm"',
        "",
    ]
)


def _read_cstr(blob: bytes, off: int) -> str:
    end = blob.find(b"\x00", off)
    return blob[off : (len(blob) if end == -1 else end)].decode("utf-8", errors="replace")


def extract_elf64_text(obj_path: Path) -> bytes:
    data = obj_path.read_bytes()
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    secs = []
    for i in range(e_shnum):
        sh_name, _, _, _, sh_offset, sh_size, _, _, _, _ = struct.unpack_from(
            "<IIQQQQIIQQ", data, e_shoff + i * e_shentsize
        )
        secs.append((sh_name, sh_offset, sh_size))
    _, shstr_off, shstr_sz = secs[e_shstrndx]
    shstr = data[shstr_off : shstr_off + shstr_sz]
    for sh_name, sh_off, sh_sz in secs:
        if _read_cstr(shstr, sh_name) == ".text":
            return data[sh_off : sh_off + sh_sz]
    return b""


def assemble_obj(src: Path, obj_out: Path, sse2: int, extra_inc: Path | None = None) -> None:
    cmd = [
        str(NASM_EXE),
        "-Werror",
        "-f",
        "elf64",
    ]
    if extra_inc is not None:
        cmd.extend(["-I", str(extra_inc) + os.sep])
    cmd.extend([
        "-I",
        str(Q4K_DIR) + os.sep,
        "-I",
        str(DENSE_DIR) + os.sep,
        "-I",
        str(SHARED_DIR) + os.sep,
        f"-DSSE2={sse2}",
        "-o",
        str(obj_out),
        str(src),
    ])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"NASM failed for {src}:\n{res.stdout}\n{res.stderr}")


def scan_text_sse2(text_bytes: bytes, label: str) -> dict:
    bin_path = SSE2_DIR / f"{label}.text.bin"
    bin_path.write_bytes(text_bytes)
    dis = subprocess.run(
        [str(NDISASM_EXE), "-b", "64", str(bin_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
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
    return {
        "label": label,
        "text_bytes": len(text_bytes),
        "instructions": count,
        "beyond_sse2_count": len(bad),
        "sample_bad": bad[:10],
    }


def main() -> None:
    SSE2_DIR.mkdir(parents=True, exist_ok=True)
    orig_bench = (Q4K_DIR / "test_q4k_bench.asm").read_text(encoding="utf-8")
    old_seq = "    vxorpd  xmm1, xmm1, xmm1\n    vsubsd  xmm0, xmm1, xmm0            ; -g"
    new_seq = "    vxorpd  xmm1, xmm1, xmm1\n    vsubsd  xmm1, xmm1, xmm0            ; -g\n    vmovsd  xmm0, xmm1"
    if old_seq not in orig_bench:
        raise RuntimeError("Expected vsubsd xmm0, xmm1, xmm0 site at line 1795 not found")
    (SSE2_DIR / "test_q4k_bench_sse2_copy.asm").write_text(
        orig_bench.replace(old_seq, new_seq, 1), encoding="utf-8"
    )

    wrapper = ARTIFACTS_DIR / "test_q4k_bench_sse2_wrapper.asm"
    wrapper.write_text(WRAPPER_SRC, encoding="utf-8")

    results = {}
    stock_obj = SSE2_DIR / "test_q4k_bench_stock.o"
    assemble_obj(Q4K_DIR / "test_q4k_bench.asm", stock_obj, sse2=0)
    results["stock_test_q4k_bench_no_sse2"] = scan_text_sse2(extract_elf64_text(stock_obj), "stock_test_q4k_bench")

    targets = [
        ("test_q4k_bench_sse2", wrapper),
        ("nvrm_sse2", DENSE_DIR / "nvrm.asm"),
        ("syscalls_sse2", SHARED_DIR / "syscalls.asm"),
        ("math_sse2", SHARED_DIR / "math.asm"),
    ]
    total_beyond = 0
    for name, src in targets:
        obj = SSE2_DIR / f"{name}.o"
        assemble_obj(src, obj, sse2=1, extra_inc=SSE2_DIR)
        res = scan_text_sse2(extract_elf64_text(obj), name)
        results[name] = res
        total_beyond += res["beyond_sse2_count"]

    summary = {
        "total_beyond_sse2_in_sse2_build": total_beyond,
        "required_bench_fixes_for_sse2": [
            "Add -DSSE2=1 + sse2_compat.inc (+ vmaxsd, vsqrtsd, vcvtss2si, vandpd macros)",
            "test_q4k_bench.asm:1795: rewrite `vsubsd xmm0, xmm1, xmm0` -> `vsubsd xmm1, xmm1, xmm0 ; vmovsd xmm0, xmm1` (avoids d==b!=a)",
        ],
        "objects": results,
    }
    out_path = ARTIFACTS_DIR / "stage_b_sse2_check.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    for k, v in results.items():
        print(f"  {k}: {v['instructions']} insns, {v['beyond_sse2_count']} beyond SSE2")
    if results["stock_test_q4k_bench_no_sse2"]["beyond_sse2_count"] == 0:
        raise RuntimeError("Positive control failed: stock test_q4k_bench should contain VEX instructions")
    if total_beyond != 0:
        raise RuntimeError(f"SSE2 check failed: {total_beyond} instructions beyond SSE2")


if __name__ == "__main__":
    main()
