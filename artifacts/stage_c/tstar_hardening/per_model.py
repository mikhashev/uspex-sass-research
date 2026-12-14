#!/usr/bin/env python3
"""The sweep of run_t_ef/ summed per model: QKV, O and Down per layer on the kernel
the engine gives each, and lm_head timed as the largest prefix of rows and scaled
by rows, the rule of artifacts/stage_b_dispatch/README.md. The fused SwiGLU is not
timed by the harness and is not in the sums.

The second table sums T_ef once more on the faster kernel of each matvec: the most
that a perfect choice between the two kernels would be worth on the shapes of the
table. The engine gives the four-warp kernel to every shape with M at most 5120.

Usage: per_model.py [run_t_ef/summary.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOCAB = 151936
# model, layers, QKV, O, Down, lm_head as the largest prefix of rows the harness holds
MODELS = (
    ("0.6B", 28, "4096x1024", "1024x2048", "1024x3072", "131072x1024"),
    ("1.7B", 28, "4096x2048", "2048x2048", "2048x6144", "65536x2048"),
    ("4B", 36, "6144x2560", "2560x4096", "2560x9728", "32768x2560"),
    ("8B", 36, "6144x4096", "4096x4096", "4096x12288", "32768x4096"),
    ("14B", 40, "7168x5120", "5120x5120", "5120x17408", "26214x5120"),
    ("32B", 64, "10240x5120", "5120x8192", "5120x25600", "26214x5120"),
)
CANDIDATES = ("stock", "t_ref", "t_star", "t_ef", "t_ef_again")


def per_token(table: dict, layers: int, shapes: tuple[str, str, str], head: str) -> dict[str, float]:
    """Microseconds per token of each candidate: the three matvecs over the layers, and lm_head."""
    us = {name: 0.0 for name in CANDIDATES}
    for shape in shapes:
        kernel = table[shape]["engine"]
        for name in CANDIDATES:
            us[name] += table[shape][kernel]["ns"][name] / 1e3
    for name in CANDIDATES:
        us[name] = layers * us[name] + table[head]["1w"]["ns"][name] / 1e3 * VOCAB / int(head.split("x")[0])
    return us


def t_ef_faster(table: dict, layers: int, shapes: tuple[str, str, str], head: str) -> float:
    """Microseconds per token of T_ef with the faster kernel of each matvec: the most that a
    perfect choice between the two kernels would be worth, on the shapes of the table."""
    us = sum(min(table[shape][kernel]["ns"]["t_ef"] for kernel in ("1w", "4w")) / 1e3 for shape in shapes)
    return layers * us + table[head]["1w"]["ns"]["t_ef"] / 1e3 * VOCAB / int(head.split("x")[0])


def main(argv: list[str] | None = None) -> int:
    path = Path(argv[0]) if argv else HERE / "run_t_ef" / "summary.json"
    table = json.loads(path.read_text(encoding="utf-8"))["table"]
    rows = []
    print(f"{'model':6} {'stock':>7} {'T_ref':>7} {'T*':>7} {'T_ef':>7} {'T_ef 2nd':>8} | T_ef against stock, T_ref, T* | T* against stock   us per token")
    for name, layers, qkv, o, down, head in MODELS:
        us = per_token(table, layers, (qkv, o, down), head)
        faster = t_ef_faster(table, layers, (qkv, o, down), head)
        rows.append((name, us, faster))

        def against(a: str, b: str) -> str:
            return f"{(us[a] / us[b] - 1) * 100:+.1f} %"

        print(f"{name:6} {us['stock']:7.0f} {us['t_ref']:7.0f} {us['t_star']:7.0f} {us['t_ef']:7.0f} {us['t_ef_again']:8.0f} | "
              f"{against('t_ef', 'stock')}, {against('t_ef', 't_ref')}, {against('t_ef', 't_star')} | {against('t_star', 'stock')}")
    print("\nT_ef on the kernel the engine gives each matvec, and on the faster kernel of each: us per token, then the second against stock and against the first")
    for name, us, faster in rows:
        print(f"{name:6} {us['t_ef']:7.0f} {faster:7.0f} | {(faster / us['stock'] - 1) * 100:+.1f} %, {(faster / us['t_ef'] - 1) * 100:+.1f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
