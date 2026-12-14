#!/usr/bin/env python3
"""What the plain Q4_K matvec of the engine is launched for on a decode step, and what those
launches sum to per token in the standalone timings.

Read in `gpu_model.asm` of the engine at its head, SM86 build: per layer the dispatcher
`bake_decode_matvec` gives every projection its kernel by the class of its weights. Q, K and V
go in one launch when the three share a class, Q and K in one launch and V in another when only
Q and K share it, and in three launches otherwise. Gate and up of the Q4_K class go in one
launch of `k_matvec_swiglu_q4_k_q8_1`, which is not the plain matvec. The head is one more
launch through the same dispatcher. The kernels of T_ef are the two plain Q4_K matvecs, so on
a decode step they are launched exactly as often as a plain Q4_K launch is.

The class of every weight is read here from the model files, layer by layer, the launches are
derived from them, and the time of the plain Q4_K launches is summed per model and per token
from sweep records: over the layers, plus the head when it is Q4_K. Two rules of choice between
the two plain kernels: the engine's (four warps while M is at most 5120) and the rule of Stage B
(four warps while K is at least 4096 and M at least 1536).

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
from collections import Counter
from pathlib import Path

Q4_K = 12
TYPES = {0: "F32", 1: "F16", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", Q4_K: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16"}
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
            tensors[name] = (rd("<I"), dims)
            rd("<Q")  # offset
    return tensors


def shape(weight: tuple[int, list[int]]) -> str:
    """The matvec of a weight as the harness names it: MxK (the dimensions are stored K first)."""
    return f"{weight[1][1]}x{weight[1][0]}"


def layer_launches(tensors: dict[str, tuple[int, list[int]]], layer: int | None) -> list[tuple[str, int, str]]:
    """Of one layer (`layer` a number), or of the head (`layer` None): every launch through the
    matvec dispatcher: what, class of the weights, shape."""
    if layer is None:
        head = "output.weight" if "output.weight" in tensors else "token_embd.weight"
        return [("the head" + (", the tied embeddings" if head == "token_embd.weight" else ""), tensors[head][0], shape(tensors[head]))]
    w = {name: tensors[f"blk.{layer}.{name}.weight"] for name in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")}
    q, k, v = w["attn_q"], w["attn_k"], w["attn_v"]
    if q[0] == k[0] == v[0]:
        out = [("Q, K and V", q[0], f"{q[1][1] + k[1][1] + v[1][1]}x{q[1][0]}")]
    elif q[0] == k[0]:
        out = [("Q and K", q[0], f"{q[1][1] + k[1][1]}x{q[1][0]}"), ("V", v[0], shape(v))]
    else:
        out = [("Q", q[0], shape(q)), ("K", k[0], shape(k)), ("V", v[0], shape(v))]
    out.append(("O", w["attn_output"][0], shape(w["attn_output"])))
    g, u = w["ffn_gate"], w["ffn_up"]
    if g[0] == u[0] == Q4_K:
        out.append(("gate, up and SwiGLU, one launch of the fused kernel", Q4_K, shape(g)))
    else:
        out += [("gate", g[0], shape(g)), ("up", u[0], shape(u))]
    out.append(("Down", w["ffn_down"][0], shape(w["ffn_down"])))
    return out


def plain(rows: list[tuple[str, int, str]]) -> list[tuple[str, str]]:
    """The launches of the two plain Q4_K matvecs among these: what, shape."""
    return [(what, s) for what, kind, s in rows if kind == Q4_K and not what.startswith("gate")]


def report(args: argparse.Namespace) -> str:
    sweeps = [(path, json.loads(path.read_text(encoding="utf-8"))["shapes"]) for path in args.sweep]
    lines, plans = [], []
    for name, layers in MODELS:
        tensors = read_gguf(args.models / name)
        kinds = Counter(TYPES[kind] for kind, _ in tensors.values())
        by_layer = [layer_launches(tensors, i) for i in range(layers)]
        head = layer_launches(tensors, None)
        v_q6 = [i for i, rows in enumerate(by_layer) if rows[1][0] == "V" and TYPES[rows[1][1]] == "Q6_K"]
        lines.append(f"== {name}: {layers} layers; tensors by class: " + ", ".join(f"{n} {kind}" for kind, n in sorted(kinds.items(), key=lambda kv: -kv[1])))
        lines.append("   V and Down are Q6_K in these layers, Q4_K in the others: " + ", ".join(map(str, v_q6)))
        first_q4 = next(i for i in range(layers) if i not in v_q6)
        for tag, rows in (("a layer with V and Down in Q6_K", by_layer[v_q6[0]]), (f"a layer with V and Down in Q4_K", by_layer[first_q4]), ("the head", head)):
            lines.append(f"   {tag}:")
            for what, kind, s in rows:
                lines.append(f"      {what:52} {TYPES[kind]:5} {s}" + ("   <- plain Q4_K matvec" if (what, s) in plain(rows) else ""))
        counts = Counter(s for rows in by_layer for _, s in plain(rows))
        head_plain = plain(head)
        lines.append("   plain Q4_K matvec, launches a decode step: " + ", ".join(f"{n} x {s}" for s, n in sorted(counts.items(), key=lambda kv: tuple(map(int, kv[0].split("x")))))
                     + (f"; and the head {head_plain[0][1]}" if head_plain else "; not the head"))
        plans.append((name, layers, counts, head_plain))
    for path, shapes in sweeps:
        lines.append(f"\n-- summed from {path.parent.name}/{path.name}: microseconds a token, the plain Q4_K launches only; "
                     "by the rule of the engine, then by the rule of Stage B, with the kernel each shape is given")
        for name, layers, counts, head_plain in plans:
            cells = [(n, s) for s, n in counts.items()] + [(1, s) for _, s in head_plain]  # a count is already over all layers
            missing = [s for _, s in cells if s not in shapes or "ns_per_launch" not in shapes[s]]
            if missing:
                lines.append(f"   {name:24} not in this sweep: {', '.join(missing)}")
                continue
            out = []
            for rule_name, rule in RULES.items():
                total, given = 0.0, []
                for n, s in cells:
                    chosen = rule(*map(int, s.split("x")))
                    total += n * shapes[s]["ns_per_launch"][chosen] / 1e3
                    given.append(f"{s} {chosen}")
                out.append(f"{rule_name} {total:7.2f} (" + ", ".join(given) + ")")
            lines.append(f"   {name:24} " + " | ".join(out))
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
