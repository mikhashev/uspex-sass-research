#!/usr/bin/env python3
"""Cross-platform path and toolchain discovery helpers for uspex-sass-research."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"


def resolve_llm_asm_dir() -> Path:
    """Resolve `llm.asm` root from $LLM_ASM_DIR or sibling directory."""
    env_val = os.environ.get("LLM_ASM_DIR") or os.environ.get("LLM_ROOT")
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (REPO_ROOT.parent / "llm.asm").resolve()


LLM_ASM_DIR = resolve_llm_asm_dir()
DENSE_DIR = LLM_ASM_DIR / "00-engine" / "kernels" / "sm86" / "dense"
Q4K_DIR = DENSE_DIR / "q4k"
HTTP_SERVER_DIR = LLM_ASM_DIR / "00-engine" / "runtime" / "http-server"
SHARED_DIR = LLM_ASM_DIR / "shared"
SASS_TOOLCHAIN_DIR = LLM_ASM_DIR / "00-engine" / "tools" / "sass-toolchain"
QWEN35_TESTS_DIR = LLM_ASM_DIR / "00-engine" / "kernels" / "sm86" / "qwen35-moe" / "tests"
SASS_EMU_PATH = QWEN35_TESTS_DIR / "sass_emu.py"


def find_tool(name: str, env_var: str) -> Path:
    """Locate a CLI executable via env var, PATH, or OS-standard install directories."""
    env_path = os.environ.get(env_var)
    if env_path:
        p = Path(env_path).expanduser()
        if p.is_file():
            return p
    on_path = shutil.which(name)
    if on_path:
        return Path(on_path)

    candidates: list[Path] = []
    if os.name == "nt":
        exe = f"{name}.exe"
        if name in ("nasm", "ndisasm"):
            candidates.extend([
                Path(r"C:\Program Files\NASM") / exe,
                Path(r"C:\Program Files (x86)\NASM") / exe,
                Path.home() / "AppData" / "Local" / "bin" / "NASM" / exe,
                Path.home() / "AppData" / "Local" / "Programs" / "NASM" / exe,
            ])
        elif name == "nvdisasm":
            cuda_env = os.environ.get("CUDA_PATH")
            if cuda_env:
                candidates.append(Path(cuda_env) / "bin" / exe)
            toolkit = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
            if toolkit.is_dir():
                candidates.extend(sorted(toolkit.glob(f"*/bin/{exe}"), reverse=True))
    else:
        candidates.extend([
            Path("/usr/bin") / name,
            Path("/usr/local/bin") / name,
            Path("/usr/local/cuda/bin") / name,
        ])

    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"{name} not found on PATH, {env_var}, or standard locations")
