"""Compute-block DAG specification and topology-preserving operators for EMIT_Q4K_DP4A_COMPUTE."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Sequence


@dataclass(frozen=True)
class ComputeOpSpec:
    """Single instruction node in the 24-instruction DP4A Q4_K compute block."""

    idx: int
    template: str
    op_name: str
    dst: str
    srcs: tuple[str, ...]
    # Tuple of (slot_bit_mask, logical_reg) for ALU/FMA operand-reuse detection.
    slot_srcs: tuple[tuple[int, str], ...]
    pipe: str
    baseline_stall: int


# Mirrors EMIT_Q4K_DP4A_COMPUTE (0..23) in llm.asm dense/q4k/kernels_q4k_dp4a_sm86.asm.
COMPUTE_OPS: tuple[ComputeOpSpec, ...] = (
    ComputeOpSpec(0, "shf_r_u32_i", "SHF.R.U32", "T1", ("QS",), (), "ALU", 1),
    ComputeOpSpec(1, "lop3_and_qs", "LOP3.LUT", "T0", ("QS",), ((1, "QS"),), "ALU", 1),
    ComputeOpSpec(2, "lop3_and_sc0", "LOP3.LUT", "T4", ("HDR1",), ((1, "HDR1"),), "ALU", 1),
    ComputeOpSpec(3, "prmt_sc1", "PRMT", "T6", ("HDR1",), ((1, "HDR1"),), "ALU", 2),
    ComputeOpSpec(4, "lop3_and_t1", "LOP3.LUT", "T1", ("T1",), ((1, "T1"),), "ALU", 1),
    ComputeOpSpec(5, "idp4a_lo", "IDP.4A.S8.S8", "T0", ("T0", "X0"), ((1, "T0"), (2, "X0")), "FMA", 1),
    ComputeOpSpec(6, "prmt_m0", "PRMT", "T5", ("HDR1", "R4"), ((1, "HDR1"), (4, "R4")), "ALU", 1),
    ComputeOpSpec(7, "prmt_m1", "PRMT", "T7", ("HDR1", "R5"), ((1, "HDR1"), (4, "R5")), "ALU", 3),
    ComputeOpSpec(8, "idp4a_hi", "IDP.4A.S8.S8", "T1", ("T1", "X1"), ((1, "T1"), (2, "X1")), "FMA", 1),
    ComputeOpSpec(9, "imad_dot0", "IMAD", "T0", ("T0", "T4", "R2"), ((1, "T0"), (2, "T4"), (4, "R2")), "FMA", 1),
    ComputeOpSpec(10, "f16_to_f32_h0", "HADD2.F32", "T2", ("HDR0",), (), "HADD2", 1),
    ComputeOpSpec(11, "f16_to_f32_h1", "HADD2.F32", "T3", ("HDR0",), (), "HADD2", 1),
    ComputeOpSpec(12, "fadd_m0", "FADD", "T5", ("T5",), ((1, "T5"),), "FMA", 1),
    ComputeOpSpec(13, "fadd_m1", "FADD", "T7", ("T7",), ((1, "T7"),), "FMA", 1),
    ComputeOpSpec(14, "imad_dot1", "IMAD", "T1", ("T1", "T6", "R2"), ((1, "T1"), (2, "T6"), (4, "R2")), "FMA", 1),
    ComputeOpSpec(15, "fadd_dot0", "FADD", "T0", ("T0",), ((1, "T0"),), "FMA", 5),
    ComputeOpSpec(16, "fadd_dot1", "FADD", "T1", ("T1",), ((1, "T1"),), "FMA", 1),
    ComputeOpSpec(17, "fmul_dot0", "FMUL", "T0", ("T0", "XDS0"), ((1, "T0"), (2, "XDS0")), "FMA", 1),
    ComputeOpSpec(18, "fmul_m0", "FMUL", "T5", ("T5", "XDS1"), ((1, "T5"), (2, "XDS1")), "FMA", 1),
    ComputeOpSpec(19, "fmul_m1", "FMUL", "T7", ("T7", "XDS3"), ((1, "T7"), (2, "XDS3")), "FMA", 6),
    ComputeOpSpec(20, "fadd_min", "FADD", "T5", ("T5", "T7"), ((1, "T5"), (2, "T7")), "FMA", 5),
    ComputeOpSpec(21, "ffma_dots", "FFMA", "T0", ("T1", "XDS2", "T0"), ((1, "T1"), (2, "XDS2"), (4, "T0")), "FMA", 6),
    ComputeOpSpec(22, "ffma_acc_pos", "FFMA", "ACC", ("T2", "T0", "ACC"), ((1, "T2"), (2, "T0"), (4, "ACC")), "FMA", 6),
    ComputeOpSpec(23, "ffma_acc_neg", "FFMA", "ACC", ("T3", "T5", "ACC"), ((1, "T3"), (2, "T5"), (4, "ACC")), "FMA", 6),
)

NUM_COMPUTE_OPS = len(COMPUTE_OPS)


def _build_dag() -> tuple[tuple[tuple[int, ...], ...], tuple[frozenset[int], ...]]:
    """Build direct RAW/WAR/WAW dependency edges + transitive closure inside 0..23."""
    preds: list[set[int]] = [set() for _ in range(NUM_COMPUTE_OPS)]
    n = NUM_COMPUTE_OPS
    for i in range(n):
        wi = COMPUTE_OPS[i].dst
        ri = set(COMPUTE_OPS[i].srcs)
        for j in range(i + 1, n):
            wj = COMPUTE_OPS[j].dst
            rj = set(COMPUTE_OPS[j].srcs)
            # Keep RAW, WAR, WAW (including ACC ordering 22 -> 23 for identical FP32 rounding).
            if wi in rj or wj in ri or wi == wj:
                preds[j].add(i)

    # Transitive reduction is not needed for correctness; keep all direct edges cleanly.
    succs: list[set[int]] = [set() for _ in range(n)]
    for j, ps in enumerate(preds):
        for p in ps:
            succs[p].add(j)

    # Reachability matrix for O(1) swap checks.
    reach = [set(succs[i]) for i in range(n)]
    changed = True
    while changed:
        changed = False
        for i in range(n - 1, -1, -1):
            extra = set()
            for nxt in reach[i]:
                extra.update(reach[nxt])
            if not extra.issubset(reach[i]):
                reach[i].update(extra)
                changed = True

    return tuple(tuple(sorted(ps)) for ps in preds), tuple(frozenset(r) for r in reach)


DAG_PREDS, DAG_REACH = _build_dag()
DAG_EDGES: tuple[tuple[int, int], ...] = tuple(
    (u, v) for v, us in enumerate(DAG_PREDS) for u in us
)


def is_valid_topological_order(order: Sequence[int]) -> bool:
    """Return True iff order is a permutation of 0..23 obeying all DAG edges."""
    if len(order) != NUM_COMPUTE_OPS or set(order) != set(range(NUM_COMPUTE_OPS)):
        return False
    pos = [0] * NUM_COMPUTE_OPS
    for idx, node in enumerate(order):
        pos[node] = idx
    return all(pos[u] < pos[v] for u, v in DAG_EDGES)


def sample_topological_order(rng: random.Random) -> list[int]:
    """Sample a uniformly valid topological ordering using randomized Kahn's algorithm."""
    indeg = [len(DAG_PREDS[i]) for i in range(NUM_COMPUTE_OPS)]
    succs: list[list[int]] = [[] for _ in range(NUM_COMPUTE_OPS)]
    for u, v in DAG_EDGES:
        succs[u].append(v)

    ready = [i for i in range(NUM_COMPUTE_OPS) if indeg[i] == 0]
    order: list[int] = []
    while ready:
        pick_idx = rng.randrange(len(ready))
        node = ready.pop(pick_idx)
        order.append(node)
        for nxt in succs[node]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    return order


def mutate_dag_swap(order: Sequence[int], rng: random.Random, steps: int = 1) -> list[int]:
    """Perform bounded legal adjacent swaps preserving all DAG dependencies."""
    cur = list(order)
    for _ in range(max(1, steps)):
        swappable = [
            pos
            for pos in range(len(cur) - 1)
            if cur[pos + 1] not in DAG_REACH[cur[pos]]
        ]
        if not swappable:
            break
        pos = rng.choice(swappable)
        cur[pos], cur[pos + 1] = cur[pos + 1], cur[pos]
    return cur


def crossover_dag_order(order_a: Sequence[int], order_b: Sequence[int], rng: random.Random) -> list[int]:
    """Merge prefix from order_a with remaining nodes ordered as in order_b (always DAG-legal)."""
    cut = rng.randint(1, NUM_COMPUTE_OPS - 1)
    prefix = list(order_a[:cut])
    seen = set(prefix)
    rest = [node for node in order_b if node not in seen]
    return prefix + rest


def order_kendall_distance(a: Sequence[int], b: Sequence[int]) -> int:
    """Compute Kendall tau inversion distance between two permutations of 0..23."""
    pos_b = [0] * len(b)
    for idx, node in enumerate(b):
        pos_b[node] = idx
    mapped = [pos_b[node] for node in a]
    inv = 0
    for i in range(len(mapped)):
        mi = mapped[i]
        for j in range(i + 1, len(mapped)):
            if mi > mapped[j]:
                inv += 1
    return inv
