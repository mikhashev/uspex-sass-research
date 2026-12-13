#!/usr/bin/env python3
"""Does a kernel get to use the last two registers of its REGISTER_COUNT? On the
RTX 3060 (SM86) it does not: one instruction that reads or writes R(n-1) or
R(n-2), and the launch never comes back. The engine launches the Q4_K matvecs
with 48, which leaves R0 to R45.

This adds one such instruction to both kernels of an emitted candidate and runs
its parity, for each register given, under a register count: the harness's own,
or one written into a copy of harness/q81_bench.asm.

Usage: reg_probe.py <candidate_kernels.asm> --regs 45,46,47 [--counts 48,56] [--kinds mov,read] [--timeout 12]
The probes are built under harness/build/reg_probe/ (ignored by git); summary.json there is the record.

The candidate must be in the emitter's text form: the instruction goes after
`S_MOV_I R5, F32_MAGIC_B1` of each prologue (a write), or before the first
`S_FFMA_R R29, R38, R36, R29` of each kernel (a read of a register nothing
wrote, added into the accumulator).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from paths import DENSE_DIR, HTTP_SERVER_DIR, REPO_ROOT, SHARED_DIR  # noqa: E402

HARNESS_DIR = REPO_ROOT / "harness"
BUILD_DIR = HARNESS_DIR / "build"
SUPPORT = ["nvrm", "syscalls", "math"]
WRITE_AFTER = "    S_MOV_I             R5, F32_MAGIC_B1"
READ_BEFORE = "    S_FFMA_R        R29, R38, R36, R29, CTRL_ALU(6)"
INSTRUCTION = {"mov": "    S_MOV_I             R{n}, 1, CTRL_ALU(1)", "read": "    S_IADD3_R           R29, R29, R{n}, RZ, CTRL_ALU(1)"}
INCLUDES = ["-I", str(HARNESS_DIR) + "/", "-I", str(DENSE_DIR) + "/", "-I", str(HTTP_SERVER_DIR) + "/", "-I", str(SHARED_DIR) + "/"]


def nasm(src: Path, obj: Path) -> None:
    res = subprocess.run(["nasm", "-Werror", "-f", "elf64", "-DSSE2=1", *INCLUDES, "-o", str(obj), str(src)],
                         capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise SystemExit(f"nasm {src}: {res.stderr}")


def link(obj: Path, bench_obj: Path, exe: Path) -> None:
    subprocess.run(["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", str(exe), str(obj), str(bench_obj),
                    *(str(BUILD_DIR / f"{name}.o") for name in SUPPORT)], check=True)


def run(exe: Path, timeout: float) -> str:
    try:
        res = subprocess.run([str(exe), "--test-only", "--seed", "1"], capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return "no return"
    failed = sum(1 for line in res.stdout.splitlines() if line.startswith("{") and json.loads(line).get("pass") is False)
    return "ok" if res.returncode == 0 else f"exit {res.returncode}, {failed} parity cases failed"


def patched(source: str, kind: str, reg: int) -> str:
    if source.count(READ_BEFORE) != 4:
        raise SystemExit("expected four accumulator FFMAs in the candidate, two per kernel")
    out, placed, seen = [], 0, 0
    for line in source.split("\n"):
        if kind == "read" and line.startswith(READ_BEFORE):
            if seen in (0, 2):  # the first half of each kernel's loop
                out.append(INSTRUCTION[kind].format(n=reg))
                placed += 1
            seen += 1
        out.append(line)
        if kind == "mov" and line.startswith(WRITE_AFTER):
            out.append(INSTRUCTION[kind].format(n=reg))
            placed += 1
    if placed != 2:
        raise SystemExit(f"expected two kernels in the candidate, found {placed}: is it in the emitter's text form?")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--regs", default="45,46,47")
    ap.add_argument("--counts", default="48", help="REGISTER_COUNT values to ask for")
    ap.add_argument("--kinds", default="mov,read")
    ap.add_argument("--timeout", type=float, default=12.0)
    ap.add_argument("--out", type=Path, default=HARNESS_DIR / "build" / "reg_probe")
    args = ap.parse_args()
    subprocess.run(["make", "-C", str(HARNESS_DIR), "SSE2=1", "all"], check=True, capture_output=True)
    source = args.candidate.read_text(encoding="utf-8")
    harness_source = (HARNESS_DIR / "q81_bench.asm").read_text(encoding="utf-8")
    stock = "    mov     r8d, 48             ; regs"
    if harness_source.count(stock) != 1:
        raise SystemExit("harness/q81_bench.asm does not set the register count in one place any more")
    args.out.mkdir(parents=True, exist_ok=True)
    table: dict = {}
    for count in (int(v) for v in args.counts.split(",")):
        bench_obj = BUILD_DIR / "q81_bench.o"
        if count != 48:
            src, bench_obj = args.out / f"q81_bench_rc{count}.asm", args.out / f"q81_bench_rc{count}.o"
            src.write_text(harness_source.replace(stock, stock.replace("48", str(count))), encoding="utf-8")
            nasm(src, bench_obj)
        for kind in args.kinds.split(","):
            for reg in (int(v) for v in args.regs.split(",")):
                src, obj, exe = (args.out / f"{kind}_R{reg}_rc{count}{ext}" for ext in (".asm", ".o", ""))
                src.write_text(patched(source, kind, reg), encoding="utf-8")
                nasm(src, obj)
                link(obj, bench_obj, exe)
                table[f"REGISTER_COUNT {count}, {kind} R{reg}"] = run(exe, args.timeout)
                print(f"REGISTER_COUNT {count}: {kind:>4} R{reg}: {table[f'REGISTER_COUNT {count}, {kind} R{reg}']}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
