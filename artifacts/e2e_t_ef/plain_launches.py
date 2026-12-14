#!/usr/bin/env python3
"""What the plain Q4_K matvec of the engine is launched for on a decode step, and what those
launches cost per token in the standalone timings.

Read in `gpu_model.asm` of the engine at its head, SM86 build: per layer the dispatcher
`bake_decode_matvec` gives every projection its kernel by the class of its weights. Q, K and V
go in one launch when the three share a class, Q and K in one launch and V in another when only
Q and K share it, and in three launches otherwise. Gate and up of the Q4_K class go in one
launch of `k_matvec_swiglu_q4_k_q8_1`, which is not the plain matvec. The head is one more
launch through the same dispatcher. The kernels of T_ef are the two plain Q4_K matvecs, so they
are in a decode step exactly as often as a plain Q4_K launch is.

The class of every weight is read here from the model files, the launches are derived from
them, and the time of the plain Q4_K launches is summed per model and per token from sweep
records: layers * (the Q4_K launches of a layer), plus the head when it is Q4_K. Two rules of
choice between the two plain kernels: the engine's (four warps while M is at most 5120) and the
rule of Stage B (four warps while K is at least 4096 and M at least 1536).

The sum is over standalone timings of one launch each. It is not the time of a decode step,
and it bounds nothing.

Usage: plain_launches.py --models <dir> --sweep <sweep.json> [--sweep ...] [--out <file>]

The model folder is read for the files named in MODELS below. The output names the files, the
classes and the shapes, and no path.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

Q4_K, Q6_K = 12, 14
TYPES = {0: "F32", 1: "F16", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", Q4_K: "Q4_K", 13: "Q5_K", Q6_K: "Q6_K", 30: "BF16"}
META_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
MODELS = (  # file, layers
    ("Qwen3-0.6B-Q4_K_M.gguf", 28),
    ("Qwen3-1.7B-Q4_K_M.gguf", 28),
    ("Qwen3-4B-Q4_K_M.gguf", 36),
)
RULES = {
    "engine": lambda m, k: "4w" if m <= 5120 else "1w",
    "stage_b": lambda m, k: "4w" if k >= 4096 and m >= 1536 else "1w",
}
LAYER_WEIGHTS = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--sweep", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


def read_gguf(path: Path) -> dict[str, tuple[int, list[int]]]:
    """Every tensor with its type and its dimensions as stored (K first, then M)."""
    with open(path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF" or version != 3:
            raise ValueError(f"{path.name}: not a GGUF version 3 file")

        def rd(fmt: str):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def string() -> str:
            n = rd("<Q")
            if n > 1 << 20:
                raise ValueError(f"{path.name}: a string of {n} bytes")
            return f.read(n).decode("utf-8", "replace")

        def value(kind: int):
            if kind == 8:
                return string()
            if kind == 9:
                element, n = rd("<I"), rd("<Q")
                return [string() for _ in range(n)] if element == 8 else [rd(META_SCALARS[element]) for _ in range(n)]
            return rd(META_SCALARS[kind])

        for _ in range(n_kv):
            string(), value(rd("<I"))
        here = f.tell()
        head = f.read(64)
        if not head[8:24].isascii() or struct.unpack_from("<Q", head)[0] > 256:  # a padded tensor section
            f.seek((here + 31) & ~31)
        else:
            f.seek(here)
        tensors = {}
        for _ in range(n_tensors):
            name, n_dims = string(), rd("<I")
            dims = [rd("<Q") for _ in range(n_dims)]
            tensors[name] = (rd("<I"), dims), rd("<Q")  # type, dimensions; offset
    return {name: value[0] for name, value in tensors.items()}


def matvec(weight: tuple[int, list[int]]) -> tuple[int, str]:
    """The class of a weight and the shape of its matvec as the harness names it: MxK."""
    kind, dims = weight
    return kind, f"{dims[1]}x{dims[0]}"


def launches(tensors: dict[str, tuple[int, list[int]]]) -> list[tuple[str, int, str]]:
    """Of one layer, then the head: every launch through the matvec dispatcher: what, class, shape MxK."""
    layer = {name: matvec(tensors[f"blk.0.{name}.weight"]) for name in LAYER_WEIGHTS}
    q, k, v = (layer[n] for n in ("attn_q", "attn_k", "attn_v"))
    rows_of = lambda *xs: sum(int(x[1].split("x")[0]) for x in xs)
    if q[0] == k[0] == v[0]:
        out = [("Q and K and V", q[0], f"{rows_of(q, k, v)}x{q[1].split('x')[1]}")]
    elif q[0] == k[0]:
        out = [("Q and K", q[0], f"{rows_of(q, k)}x{q[1].split('x')[1]}"), ("V", *v)]
    else:
        out = [("Q", *q), ("K", *k), ("V", *v)]
    out.append(("O", *layer["attn_output"]))
    g, u = layer["ffn_gate"], layer["ffn_up"]
    if g[0] == u[0] == Q4_K:
        out.append(("gate, up and SwiGLU, one launch of the fused kernel", Q4_K, g[1]))
    else:
        out += [("gate", *g), ("up", *u)]
    out.append(("Down", *layer["ffn_down"]))
    head = "output.weight" if "output.weight" in tensors else "token_embd.weight"
    out.append(("the head" + (", the tied embeddings" if head == "token_embd.weight" else ""), *matvec(tensors[head])))
    return out


def plain(rows: list[tuple[str, int, str]]) -> list[tuple[str, str]]:
    """The launches of the two plain Q4_K matvecs: what, shape."""
    return [(what, shape) for what, kind, shape in rows if kind == Q4_K and not what.startswith("gate")]


def report(args: argparse.Namespace) -> str:
    sweeps = [(path, json.loads(path.read_text(encoding="utf-8"))["shapes"]) for path in args.sweep]
    lines, plans = [], []
    for name, layers in MODELS:
        rows = launches(read_gguf(args.models / name))
        plans.append((name, layers, rows))
        of_plain = {what for what, _ in plain(rows)}
        lines.append(f"== {name}, {layers} layers; one layer, then the head")
        for what, kind, shape in rows:
            lines.append(f"   {what:52} {TYPES.get(kind, kind):5} {shape}" + ("   <- plain Q4_K matvec" if what in of_plain else ""))
        head_plain = any(what.startswith("the head") for what, _ in plain(rows))
        lines.append(f"   plain Q4_K matvec a decode step: {len(plain(rows)) - head_plain} a layer" + (", and for the head" if head_plain else ", not for the head"))
    for path, shapes in sweeps:
        lines.append(f"\n-- summed from {path.parent.name}/{path.name}: microseconds a token, the plain Q4_K launches only; "
                     "the rule of the engine, then the rule of Stage B")
        for name, layers, rows in plans:
            picks = plain(rows)
            missing = [s for _, s in picks if s not in shapes or "ns_per_launch" not in shapes[s]]
            if missing:
                lines.append(f"   {name:24} not in this sweep: {', '.join(missing)}")
                continue
            cells = []
            for rule_name, rule in RULES.items():
                chosen = {s: rule(*map(int, s.split("x"))) for _, s in picks}
                total = sum(layers * shapes[s]["ns_per_launch"][chosen[s]] / 1e3 if not what.startswith("the head") else shapes[s]["ns_per_launch"][chosen[s]] / 1e3
                            for what, s in picks)
                cells.append(f"{rule_name} {total:7.2f} (" + ", ".join(f"{s} {chosen[s]}" for _, s in picks) + ")")
            lines.append(f"   {name:24} " + " | ".join(cells))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    text = report(args)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
