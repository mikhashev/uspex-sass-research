#!/usr/bin/env python3
"""Stage A offline static inspection for llm.asm Q4_K dp4a decode kernels.

Assembles `00-engine/kernels/sm86/dense/kernels_sm86.asm` (read-only on llm.asm)
for both SM86 and SM120 using NASM, parses ELF64 `.rodata` + `.symtab` in pure
Python, extracts target kernel slices, runs `nvdisasm`, `sass.py verify`, and
`audit_sass.py` checks, checks opcode coverage against `qwen35-moe/tests/sass_emu.py`,
and computes planar 160 B/block roofline tables for SM120 and SM86 targets.
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

from paths import (
    ARTIFACTS_DIR,
    DENSE_DIR,
    HTTP_SERVER_DIR,
    LLM_ASM_DIR,
    REPO_ROOT,
    SASS_EMU_PATH,
    SASS_TOOLCHAIN_DIR,
    SHARED_DIR,
    find_tool,
)

NASM_EXE = find_tool("nasm", "NASM_EXE")
NVDISASM_PATH = find_tool("nvdisasm", "NVDISASM_EXE")

TARGET_KERNELS = [
    "k_matvec_q4_k_q8_1_4w",
    "k_matvec_q4_k_q8_1",
    "k_matvec_q4_k_4w",
    "k_matvec_q4_k",
]

SHAPES = [
    (4096, 4096, "Qwen3-8B Q/O"),
    (12288, 4096, "Qwen3-8B Gate/Up"),
    (4096, 12288, "Qwen3-8B Down"),
    (5120, 5120, "Qwen3-14B/32B Q/O"),
    (17408, 5120, "Qwen3-14B Gate/Up"),
    (5120, 17408, "Qwen3-14B Down"),
    (5120, 25600, "Qwen3-32B Down (dispatch-flip)"),
    (1024, 3072, "Qwen3-0.6B Gate/Up"),
    (2048, 2048, "Qwen3-0.6B O/Qwen3.5"),
]


def _scrub_paths(text: str) -> str:
    for prefix, label in (
        (str(LLM_ASM_DIR), "<LLM_ASM_DIR>"),
        (str(REPO_ROOT), "<REPO_ROOT>"),
        (str(Path.home()), "<HOME>"),
    ):
        for variant in (prefix, prefix.replace("\\", "\\\\"), prefix.replace("\\", "/")):
            text = text.replace(variant, label)
    return text


def assemble_dense(nasm: Path, out_obj: Path, sm120: bool) -> None:
    cmd = [
        str(nasm),
        "-Werror",
        "-f",
        "elf64",
        "-I",
        str(DENSE_DIR) + os.sep,
        "-I",
        str(HTTP_SERVER_DIR) + os.sep,
        "-I",
        str(SHARED_DIR) + os.sep,
        "-DSSE2=0",
    ]
    if sm120:
        cmd.append("-DSASS_SM120")
    cmd.extend(["-o", str(out_obj), str(DENSE_DIR / "kernels_sm86.asm")])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"NASM failed (sm120={sm120}):\n{res.stdout}\n{res.stderr}")


def _read_cstr(blob: bytes, offset: int) -> str:
    end = blob.find(b"\x00", offset)
    if end == -1:
        end = len(blob)
    return blob[offset:end].decode("utf-8", errors="replace")


def parse_elf64_rodata_and_symbols(obj_path: Path) -> tuple[bytes, list[tuple[int, str]]]:
    """Pure-Python ELF64 parser returning (.rodata bytes, sorted [(offset, name), ...])."""
    data = obj_path.read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError(f"{obj_path} is not little-endian ELF64")
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    sections = []
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize = (
            struct.unpack_from("<IIQQQQIIQQ", data, off)
        )
        sections.append(
            {
                "idx": idx,
                "sh_name": sh_name,
                "sh_type": sh_type,
                "sh_offset": sh_offset,
                "sh_size": sh_size,
                "sh_link": sh_link,
                "sh_entsize": sh_entsize,
            }
        )
    shstr_sec = sections[e_shstrndx]
    shstr = data[shstr_sec["sh_offset"] : shstr_sec["sh_offset"] + shstr_sec["sh_size"]]
    for s in sections:
        s["name"] = _read_cstr(shstr, s["sh_name"])

    rodata_sec = next(s for s in sections if s["name"] == ".rodata")
    rodata = data[rodata_sec["sh_offset"] : rodata_sec["sh_offset"] + rodata_sec["sh_size"]]

    symtab_sec = next(s for s in sections if s["sh_type"] == 2)  # SHT_SYMTAB
    strtab_sec = sections[symtab_sec["sh_link"]]
    strtab = data[strtab_sec["sh_offset"] : strtab_sec["sh_offset"] + strtab_sec["sh_size"]]

    entsize = symtab_sec["sh_entsize"] or 24
    count = symtab_sec["sh_size"] // entsize
    rodata_syms = []
    for i in range(count):
        off = symtab_sec["sh_offset"] + i * entsize
        st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", data, off)
        st_bind = st_info >> 4
        if st_shndx != rodata_sec["idx"] or st_name == 0 or st_bind != 1:  # STB_GLOBAL (matches nm -ng)
            continue
        name = _read_cstr(strtab, st_name)
        if name:
            rodata_syms.append((st_value, name))
    rodata_syms.sort(key=lambda x: (x[0], x[1]))
    return rodata, rodata_syms


def kernel_ranges_from_rodata_symbols(rodata_len: int, rodata_syms: list[tuple[int, str]]) -> dict[str, tuple[int, int]]:
    kernel_entries = [(off, name) for off, name in rodata_syms if name.startswith("k_")]
    ranges: dict[str, tuple[int, int]] = {}
    for idx, (start, name) in enumerate(kernel_entries):
        end = kernel_entries[idx + 1][0] if idx + 1 < len(kernel_entries) else rodata_len
        # Respect non-k_ end marker if it falls before next kernel
        for sym_off, sym_name in rodata_syms:
            if start < sym_off < end and sym_name in ("sass_kernels_end", "sass_q4k_kernels_end"):
                end = sym_off
                break
        ranges[name] = (start, end)
    return ranges


def run_nvdisasm(bin_path: Path, arch: str) -> str:
    cmd = [str(NVDISASM_PATH), "-b", arch, "-raw", str(bin_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"nvdisasm -b {arch} -raw failed on {bin_path}:\n{res.stderr}")
    return res.stdout


def decode_control_words(raw: bytes) -> dict:
    if len(raw) % 16 != 0:
        raise ValueError(f"raw length {len(raw)} not multiple of 16")
    slots = len(raw) // 16
    stall_hist = Counter()
    wr_used = Counter()
    rd_used = Counter()
    wait_nonzero = 0
    reuse_nonzero = 0
    yield_one = 0
    stall_sum = 0
    stall_gt1 = 0
    stall_max = 0
    for i in range(slots):
        _, hi = struct.unpack_from("<QQ", raw, i * 16)
        stall = (hi >> 41) & 0xF
        noyld = (hi >> 45) & 1
        yh = 1 - noyld
        wr = (hi >> 46) & 7
        rd = (hi >> 49) & 7
        wait = (hi >> 52) & 0x3F
        reuse = (hi >> 58) & 0xF
        stall_hist[stall] += 1
        stall_sum += stall
        if stall > 1:
            stall_gt1 += 1
        if stall > stall_max:
            stall_max = stall
        if yh:
            yield_one += 1
        if wr < 7:
            wr_used[wr] += 1
        if rd < 7:
            rd_used[rd] += 1
        if wait:
            wait_nonzero += 1
        if reuse:
            reuse_nonzero += 1
    return {
        "slots": slots,
        "bytes": len(raw),
        "stall_sum": stall_sum,
        "stall_mean": round(stall_sum / slots, 4) if slots else 0.0,
        "stall_max": stall_max,
        "stall_gt1": stall_gt1,
        "stall_hist": {str(k): stall_hist[k] for k in sorted(stall_hist)},
        "yield_1_count": yield_one,
        "reuse_nonzero_count": reuse_nonzero,
        "wait_nonzero_count": wait_nonzero,
        "wr_barriers_used": {str(k): wr_used[k] for k in sorted(wr_used)},
        "rd_barriers_used": {str(k): rd_used[k] for k in sorted(rd_used)},
    }


def sass_emu_supported_ops() -> set[str]:
    text = SASS_EMU_PATH.read_text(encoding="utf-8")
    ops = set(re.findall(r"def op_([A-Z0-9_]+)\(", text))
    # Inline handlers in exec() from sass_emu.py lines 368-381
    ops.update({"NOP", "CCTL", "MEMBAR", "ERRBAR", "CGAERRBAR", "DEPBAR", "WARPSYNC", "FENCE", "UMOV", "EXIT", "BRA", "BAR"})
    return ops


def opcode_stats(dis_instructions: dict[int, str], emu_ops: set[str]) -> dict:
    families = Counter()
    ldc_count = 0
    nop_count = 0
    for pc in sorted(dis_instructions):
        txt = dis_instructions[pc]
        m = re.match(r"(?:@!?(?:P[0-6]|PT)\s+)?([A-Z][A-Z0-9_.]*)", txt)
        full_op = m.group(1) if m else "UNKNOWN"
        fam = full_op.split(".")[0]
        families[fam] += 1
        if fam == "LDC":
            ldc_count += 1
        if fam == "NOP":
            nop_count += 1
    missing_in_emu = sorted(fam for fam in families if fam not in emu_ops)
    return {
        "opcode_families": dict(families.most_common()),
        "ldc_count": ldc_count,
        "nop_count": nop_count,
        "missing_in_sass_emu": missing_in_emu,
    }


def run_sass_toolchain_verify(bin_path: Path) -> dict:
    rel_bin = bin_path.relative_to(REPO_ROOT).as_posix()
    cmd = [sys.executable, "-B", str(SASS_TOOLCHAIN_DIR / "sass.py"), "verify", rel_bin, "--json"]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    lines = [_scrub_paths(line) for line in res.stdout.splitlines() if line.strip()]
    try:
        parsed = [json.loads(line) for line in lines] if lines else {}
    except json.JSONDecodeError:
        parsed = {"raw_stdout": _scrub_paths(res.stdout), "raw_stderr": _scrub_paths(res.stderr)}
    return {"returncode": res.returncode, "report": parsed}


def run_audit_sass_checks(raw: bytes, dis_text: str, sm120: bool) -> dict:
    sys.path.insert(0, str(DENSE_DIR))
    import audit_sass  # type: ignore

    instructions = audit_sass.parse_disassembly(dis_text)
    if set(instructions) != set(range(0, len(raw), 16)):
        raise ValueError(f"Disassembly PC mismatch: got {len(instructions)} insns for {len(raw)} bytes")

    illegal_stall_yield = []
    for pc in sorted(instructions):
        high = int.from_bytes(raw[pc + 8 : pc + 16], "little")
        stall = (high >> 41) & 15
        if (stall >= 12 or sm120 and stall == 0) and (high >> 45) & 1:
            illegal_stall_yield.append(hex(pc))

    xu_collisions = audit_sass.check_scoreboards(instructions, raw, 0, len(raw))
    late_reads = audit_sass.check_late_reads(instructions, raw, 0, len(raw)) if sm120 else []
    sites = audit_sass.guard_distances(instructions, raw, 0, len(raw)) if sm120 else {}
    short = audit_sass.short_guards(sites) if sm120 else []
    at_limit = sum(cycles == audit_sass.GUARD_CYCLES for cycles, _ in sites.values())
    min_dist = min((cycles for cycles, _ in sites.values()), default=None)

    return {
        "slots_checked": len(instructions),
        "illegal_stall_yield": illegal_stall_yield,
        "xu_write_barrier_reuses": [[hex(pc), bar] for pc, bar in xu_collisions],
        "late_reads": [[hex(r), hex(w), reg] for r, w, reg in late_reads],
        "guard_sites_within_13": len(sites),
        "guard_at_exact_13": at_limit,
        "guard_min_cycles": min_dist,
        "short_guards_under_13": [
            {
                "writer": hex(w),
                "predicate": pred,
                "reader": hex(r),
                "cycles": cyc,
            }
            for (w, pred, r), (cyc, _path) in short
        ],
    }


def compute_roofline() -> list[dict]:
    rows = []
    for M, K, label in SHAPES:
        w_bytes = M * (K // 256) * 160
        xq_bytes = K
        xds_bytes = (K // 32) * 8
        y_bytes = M * 4
        total_bytes = w_bytes + xq_bytes + xds_bytes + y_bytes
        rows.append(
            {
                "shape": f"{M}x{K}",
                "M": M,
                "K": K,
                "label": label,
                "layout": "planar_160B_per_block",
                "weight_bytes": w_bytes,
                "total_bytes": total_bytes,
                "total_mib": round(total_bytes / (1024 * 1024), 3),
                "grid_1w": (M + 3) // 4,
                "grid_4w": M,
                "rtx_pro_4500_min_us_823gbs": round(total_bytes / (823.0 * 1e3), 2),
                "rtx_pro_4500_min_us_896gbs": round(total_bytes / (896.0 * 1e3), 2),
                "rtx_3060_min_us_360gbs": round(total_bytes / (360.0 * 1e3), 2),
            }
        )
    return rows


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    nasm = NASM_EXE
    nasm_ver = subprocess.check_output([str(nasm), "--version"], text=True).strip()
    nvdisasm_ver = subprocess.check_output([str(NVDISASM_PATH), "--version"], text=True).strip()

    sm86_obj = ARTIFACTS_DIR / "kernels_sm86.o"
    sm120_obj = ARTIFACTS_DIR / "kernels_sm120.o"
    assemble_dense(nasm, sm86_obj, sm120=False)
    assemble_dense(nasm, sm120_obj, sm120=True)

    rodata_86, syms_86 = parse_elf64_rodata_and_symbols(sm86_obj)
    rodata_120, syms_120 = parse_elf64_rodata_and_symbols(sm120_obj)
    ranges_86 = kernel_ranges_from_rodata_symbols(len(rodata_86), syms_86)
    ranges_120 = kernel_ranges_from_rodata_symbols(len(rodata_120), syms_120)

    (ARTIFACTS_DIR / "rodata_sm86.bin").write_bytes(rodata_86)
    (ARTIFACTS_DIR / "rodata_sm120.bin").write_bytes(rodata_120)

    sys.path.insert(0, str(DENSE_DIR))
    import audit_sass  # type: ignore

    emu_ops = sass_emu_supported_ops()
    kernel_reports = {}
    for kname in TARGET_KERNELS:
        s86, e86 = ranges_86[kname]
        s120, e120 = ranges_120[kname]
        raw86 = rodata_86[s86:e86]
        raw120 = rodata_120[s120:e120]

        bin86 = ARTIFACTS_DIR / f"{kname}_sm86.bin"
        bin120 = ARTIFACTS_DIR / f"{kname}_sm120.bin"
        bin86.write_bytes(raw86)
        bin120.write_bytes(raw120)

        dis86_text = run_nvdisasm(bin86, "SM86")
        dis120_text = run_nvdisasm(bin120, "SM120")
        (ARTIFACTS_DIR / f"{kname}_sm86.dis").write_text(dis86_text, encoding="utf-8")
        (ARTIFACTS_DIR / f"{kname}_sm120.dis").write_text(dis120_text, encoding="utf-8")

        dis86_map = audit_sass.parse_disassembly(dis86_text)
        dis120_map = audit_sass.parse_disassembly(dis120_text)

        kernel_reports[kname] = {
            "sm86": {
                "rodata_range": [s86, e86],
                "controls": decode_control_words(raw86),
                "opcodes": opcode_stats(dis86_map, emu_ops),
                "sass_toolchain_verify": run_sass_toolchain_verify(bin86),
                "audit_sass": run_audit_sass_checks(raw86, dis86_text, sm120=False),
            },
            "sm120": {
                "rodata_range": [s120, e120],
                "controls": decode_control_words(raw120),
                "opcodes": opcode_stats(dis120_map, emu_ops),
                "audit_sass": run_audit_sass_checks(raw120, dis120_text, sm120=True),
            },
        }

    # Full-pack audit_sass check on both .rodata objects
    pack_audit = {}
    for label, rodata, syms, arch, sm120_flag in [
        ("sm86", rodata_86, syms_86, "SM86", False),
        ("sm120", rodata_120, syms_120, "SM120", True),
    ]:
        ro_bin = ARTIFACTS_DIR / f"rodata_{label}.bin"
        dis_text = run_nvdisasm(ro_bin, arch)
        (ARTIFACTS_DIR / f"rodata_{label}.dis").write_text(dis_text, encoding="utf-8")
        insns = audit_sass.parse_disassembly(dis_text)
        k_entries = [(off, nm) for off, nm in syms if nm.startswith("k_")]
        ends = [off for off, _ in k_entries[1:]] + [len(rodata)]
        xu_err = 0
        late_err = 0
        guard_err = 0
        for (st, _nm), en in zip(k_entries, ends):
            xu_err += len(audit_sass.check_scoreboards(insns, rodata, st, en))
            if sm120_flag:
                late_err += len(audit_sass.check_late_reads(insns, rodata, st, en))
                guard_err += len(audit_sass.short_guards(audit_sass.guard_distances(insns, rodata, st, en)))
        pack_audit[label] = {
            "total_rodata_bytes": len(rodata),
            "total_slots": len(insns),
            "total_kernels": len(k_entries),
            "xu_collisions": xu_err,
            "late_reads": late_err,
            "short_guards_under_13": guard_err,
        }

    report = {
        "tools": {
            "nasm_exe": nasm.name,
            "nasm_version": nasm_ver,
            "nvdisasm_exe": NVDISASM_PATH.name,
            "nvdisasm_version": nvdisasm_ver.splitlines()[-1] if nvdisasm_ver else "",
            "elf_adaptation": "Pure Python ELF64 parser (Stage A cross-platform; Linux CI uses GNU nm + objcopy)",
        },
        "pack_audit": pack_audit,
        "kernels": kernel_reports,
        "roofline": compute_roofline(),
    }

    out_json = ARTIFACTS_DIR / "stage_a_static_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}")
    for k in TARGET_KERNELS:
        r86 = kernel_reports[k]["sm86"]
        r120 = kernel_reports[k]["sm120"]
        print(
            f"{k}: SM86={r86['controls']['slots']} slots (stall_sum={r86['controls']['stall_sum']}, "
            f"reuse={r86['controls']['reuse_nonzero_count']}), "
            f"SM120={r120['controls']['slots']} slots (stall_sum={r120['controls']['stall_sum']}, "
            f"ldc={r120['opcodes']['ldc_count']}, nop={r120['opcodes']['nop_count']}, "
            f"missing_emu={r120['opcodes']['missing_in_sass_emu']})"
        )


if __name__ == "__main__":
    main()
