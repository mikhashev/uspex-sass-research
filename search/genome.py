"""Candidate genome representation, structural niching, stall repair, and USPEX operators."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_fixed_latency import _required_latency  # noqa: E402
from search.dag import (  # noqa: E402
    COMPUTE_OPS,
    NUM_COMPUTE_OPS,
    crossover_dag_order,
    is_valid_topological_order,
    mutate_dag_swap,
    order_kendall_distance,
    sample_topological_order,
)

PIPELINE_MODES: tuple[str, ...] = (
    "baseline_w_pp",
    "x_pp",
    "wx_xds_pp",
    "wx_xds_pp_split",
)

LOAD_ORDERS: tuple[tuple[str, ...], ...] = (
    ("hdr", "qs", "xq", "xds"),
    ("hdr", "xq", "qs", "xds"),
    ("xq", "hdr", "qs", "xds"),
    ("qs", "hdr", "xq", "xds"),
    ("xds", "xq", "hdr", "qs"),
    ("xq", "xds", "hdr", "qs"),
)

YIELD_MODES: tuple[str, ...] = ("baseline", "yield_on_wait", "yield_on_high_stall")
REUSE_MODES: tuple[str, ...] = ("none", "auto_reuse")
W_CACHE_POLICIES: tuple[str, ...] = (
    "plain",
    "ef",
    "na",
    "ltc128",
    "ltc256",
    "ef_ltc128",
    "ef_ltc256",
    "na_ltc256",
)
X_CACHE_POLICIES: tuple[str, ...] = (
    "plain",
    "el",
    "constant",
    "lu",
    "el_ltc128",
    "const_el",
)
UNROLL_PTR_STRIDES: tuple[int, ...] = (1, 2, 4)
LOAD_PLACEMENTS: tuple[str, ...] = ("burst_top", "split_wx_mid", "staggered_2x2")

BASELINE_STALLS: tuple[int, ...] = tuple(op.baseline_stall for op in COMPUTE_OPS)
BASELINE_LOAD_STALLS: tuple[int, int, int, int] = (1, 1, 1, 2)
DEFAULT_REG_PERM: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)


def required_compute_stalls(compute_order: tuple[int, ...], sm120: bool = False) -> list[int]:
    """Return minimum legal stalls along compute_order satisfying SM86/SM120 RAW floors."""
    n = len(compute_order)
    mins = [1] * n
    # For each producer position p, find live downstream readers until overwritten.
    for p in range(n):
        prod_op = COMPUTE_OPS[compute_order[p]]
        for q in range(p + 1, n):
            cons_op = COMPUTE_OPS[compute_order[q]]
            if prod_op.dst in cons_op.srcs:
                req = _required_latency(prod_op.pipe, cons_op.pipe, sm120=sm120)
                if req is None:
                    req = 8
                have = sum(mins[p:q])
                if have < req:
                    need = req - have
                    # Prefer increasing producer stall p up to 11 (keeps noyld=1 legal), then q-1.
                    add_p = min(need, 11 - mins[p]) if mins[p] < 11 else 0
                    mins[p] += add_p
                    need -= add_p
                    if need > 0:
                        mins[q - 1] = min(15, mins[q - 1] + need)
            if cons_op.dst == prod_op.dst:
                break

    # Guarantee final ACC writer has >= 6 cycles to block exit (covers BRA+SHFL and loop FMA).
    acc_positions = [p for p in range(n) if COMPUTE_OPS[compute_order[p]].dst == "ACC"]
    if acc_positions:
        last_acc = acc_positions[-1]
        have_tail = sum(mins[last_acc:n])
        if have_tail < 6:
            mins[last_acc] = min(15, mins[last_acc] + (6 - have_tail))
    return mins


@dataclass(frozen=True)
class Genome:
    """Discrete genotype for Q4_K x Q8_1 SASS kernel transformations."""

    pipeline_mode: str = "baseline_w_pp"
    load_order: tuple[str, ...] = ("hdr", "qs", "xq", "xds")
    compute_order: tuple[int, ...] = tuple(range(NUM_COMPUTE_OPS))
    stall_overrides: tuple[int, ...] = BASELINE_STALLS
    load_stalls: tuple[int, int, int, int] = BASELINE_LOAD_STALLS
    yield_mode: str = "baseline"
    reuse_mode: str = "none"
    reg_perm: tuple[int, ...] = DEFAULT_REG_PERM
    w_cache_policy: str = "plain"
    x_cache_policy: str = "plain"
    unroll_ptr_stride: int = 1
    load_placement: str = "burst_top"

    def __post_init__(self) -> None:
        if self.pipeline_mode not in PIPELINE_MODES:
            raise ValueError(f"Unknown pipeline_mode: {self.pipeline_mode}")
        if set(self.load_order) != {"hdr", "qs", "xq", "xds"} or len(self.load_order) != 4:
            raise ValueError(f"Invalid load_order: {self.load_order}")
        if not is_valid_topological_order(self.compute_order):
            raise ValueError("Invalid topological compute_order")
        if len(self.stall_overrides) != NUM_COMPUTE_OPS:
            raise ValueError("stall_overrides length must be 24")
        if any(not (1 <= s <= 15) for s in self.stall_overrides):
            raise ValueError("stall_overrides must be in 1..15")
        if len(self.load_stalls) != 4 or any(not (1 <= s <= 15) for s in self.load_stalls):
            raise ValueError("load_stalls must be 4 values in 1..15")
        if self.yield_mode not in YIELD_MODES:
            raise ValueError(f"Unknown yield_mode: {self.yield_mode}")
        if self.reuse_mode not in REUSE_MODES:
            raise ValueError(f"Unknown reuse_mode: {self.reuse_mode}")
        if len(self.reg_perm) != 8 or set(self.reg_perm) != set(range(8)):
            raise ValueError(f"Invalid reg_perm: {self.reg_perm}")
        if self.w_cache_policy not in W_CACHE_POLICIES:
            raise ValueError(f"Unknown w_cache_policy: {self.w_cache_policy}")
        if self.x_cache_policy not in X_CACHE_POLICIES:
            raise ValueError(f"Unknown x_cache_policy: {self.x_cache_policy}")
        if self.unroll_ptr_stride not in UNROLL_PTR_STRIDES:
            raise ValueError(f"Invalid unroll_ptr_stride: {self.unroll_ptr_stride}")
        if self.load_placement not in LOAD_PLACEMENTS:
            raise ValueError(f"Unknown load_placement: {self.load_placement}")

    @classmethod
    def baseline(cls) -> "Genome":
        return cls()

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_mode": self.pipeline_mode,
            "load_order": list(self.load_order),
            "compute_order": list(self.compute_order),
            "stall_overrides": list(self.stall_overrides),
            "load_stalls": list(self.load_stalls),
            "yield_mode": self.yield_mode,
            "reuse_mode": self.reuse_mode,
            "reg_perm": list(self.reg_perm),
            "w_cache_policy": self.w_cache_policy,
            "x_cache_policy": self.x_cache_policy,
            "unroll_ptr_stride": self.unroll_ptr_stride,
            "load_placement": self.load_placement,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Genome":
        return cls(
            pipeline_mode=str(data["pipeline_mode"]),
            load_order=tuple(str(x) for x in data["load_order"]),
            compute_order=tuple(int(x) for x in data["compute_order"]),
            stall_overrides=tuple(int(x) for x in data["stall_overrides"]),
            load_stalls=tuple(int(x) for x in data["load_stalls"]),
            yield_mode=str(data["yield_mode"]),
            reuse_mode=str(data["reuse_mode"]),
            reg_perm=tuple(int(x) for x in data["reg_perm"]),
            w_cache_policy=str(data.get("w_cache_policy", "plain")),
            x_cache_policy=str(data.get("x_cache_policy", "plain")),
            unroll_ptr_stride=int(data.get("unroll_ptr_stride", 1)),
            load_placement=str(data.get("load_placement", "burst_top")),
        )

    def key(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def repair_stalls(genome: Genome, sm120: bool = False) -> Genome:
    """Raise any under-stalled compute slots along compute_order to legal SM86/SM120 floors."""
    order = genome.compute_order
    # Map logical-idx stalls into order positions, repair, and map back.
    stalls_by_pos = [max(1, min(15, genome.stall_overrides[op_idx])) for op_idx in order]
    n = len(order)
    for p in range(n):
        prod_op = COMPUTE_OPS[order[p]]
        for q in range(p + 1, n):
            cons_op = COMPUTE_OPS[order[q]]
            if prod_op.dst in cons_op.srcs:
                req = _required_latency(prod_op.pipe, cons_op.pipe, sm120=sm120) or 8
                have = sum(stalls_by_pos[p:q])
                if have < req:
                    need = req - have
                    add_p = min(need, 11 - stalls_by_pos[p]) if stalls_by_pos[p] < 11 else 0
                    stalls_by_pos[p] += add_p
                    need -= add_p
                    if need > 0:
                        stalls_by_pos[q - 1] = min(15, stalls_by_pos[q - 1] + need)
            if cons_op.dst == prod_op.dst:
                break

    acc_positions = [p for p in range(n) if COMPUTE_OPS[order[p]].dst == "ACC"]
    if acc_positions:
        last_acc = acc_positions[-1]
        have_tail = sum(stalls_by_pos[last_acc:n])
        if have_tail < 6:
            stalls_by_pos[last_acc] = min(15, stalls_by_pos[last_acc] + (6 - have_tail))

    repaired_by_idx = [1] * NUM_COMPUTE_OPS
    for pos, op_idx in enumerate(order):
        repaired_by_idx[op_idx] = stalls_by_pos[pos]

    load_stalls = tuple(max(2 if sm120 else 1, min(11, s)) for s in genome.load_stalls)
    return replace(
        genome,
        stall_overrides=tuple(repaired_by_idx),
        load_stalls=load_stalls,  # type: ignore[arg-type]
    )


def genome_distance(a: Genome, b: Genome) -> float:
    """Normalized structural distance in [0, 1] for USPEX diversity niching."""
    d_pipe = 0.0 if a.pipeline_mode == b.pipeline_mode else 0.22
    d_cache = (0.08 if a.w_cache_policy != b.w_cache_policy else 0.0) + (
        0.07 if a.x_cache_policy != b.x_cache_policy else 0.0
    )
    d_unroll = 0.0 if a.unroll_ptr_stride == b.unroll_ptr_stride else 0.08
    d_place = 0.0 if a.load_placement == b.load_placement else 0.07
    d_load = 0.0 if a.load_order == b.load_order else 0.06
    max_inv = NUM_COMPUTE_OPS * (NUM_COMPUTE_OPS - 1) / 2.0
    d_order = 0.20 * (order_kendall_distance(a.compute_order, b.compute_order) / max_inv)
    stall_diff = sum(abs(x - y) for x, y in zip(a.stall_overrides, b.stall_overrides))
    load_diff = sum(abs(x - y) for x, y in zip(a.load_stalls, b.load_stalls))
    d_stall = 0.14 * min(1.0, (stall_diff + load_diff) / 48.0)
    d_flags = (0.02 if a.yield_mode != b.yield_mode else 0.0) + (
        0.02 if a.reuse_mode != b.reuse_mode else 0.0
    )
    d_reg = 0.04 * (sum(1 for x, y in zip(a.reg_perm, b.reg_perm) if x != y) / 8.0)
    return min(1.0, d_pipe + d_cache + d_unroll + d_place + d_load + d_order + d_stall + d_flags + d_reg)


def sample_random_genome(
    rng: random.Random,
    *,
    pipeline_mode: str | None = None,
    allowed_pipelines: tuple[str, ...] = PIPELINE_MODES,
    sm120: bool = False,
) -> Genome:
    """Sample a statically legal candidate genome."""
    pool = allowed_pipelines or PIPELINE_MODES
    order = tuple(sample_topological_order(rng))
    mins = required_compute_stalls(order, sm120=sm120)
    stalls_by_idx = [1] * NUM_COMPUTE_OPS
    for pos, op_idx in enumerate(order):
        lo = mins[pos]
        hi = min(8, lo + 3)
        stalls_by_idx[op_idx] = rng.randint(lo, hi)

    load_floor = 2 if sm120 else 1
    load_stalls = tuple(rng.randint(load_floor, 3) for _ in range(4))
    reg_perm = list(DEFAULT_REG_PERM)
    rng.shuffle(reg_perm)
    g = Genome(
        pipeline_mode=pipeline_mode or rng.choice(pool),
        load_order=rng.choice(LOAD_ORDERS),
        compute_order=order,
        stall_overrides=tuple(stalls_by_idx),
        load_stalls=load_stalls,  # type: ignore[arg-type]
        yield_mode=rng.choice(YIELD_MODES),
        reuse_mode=rng.choice(REUSE_MODES),
        reg_perm=tuple(reg_perm),
        w_cache_policy=rng.choice(W_CACHE_POLICIES),
        x_cache_policy=rng.choice(X_CACHE_POLICIES),
        unroll_ptr_stride=rng.choice(UNROLL_PTR_STRIDES),
        load_placement=rng.choice(LOAD_PLACEMENTS),
    )
    return repair_stalls(g, sm120=sm120)


def mutate_genome(
    genome: Genome,
    rng: random.Random,
    sm120: bool = False,
    *,
    allowed_pipelines: tuple[str, ...] = PIPELINE_MODES,
) -> Genome:
    """Apply a domain-aware kernel mutation followed by stall-floor repair."""
    mode = genome.pipeline_mode
    load_order = genome.load_order
    compute_order = genome.compute_order
    stalls = list(genome.stall_overrides)
    load_stalls = list(genome.load_stalls)
    yield_mode = genome.yield_mode
    reuse_mode = genome.reuse_mode
    reg_perm = list(genome.reg_perm)
    w_cache = genome.w_cache_policy
    x_cache = genome.x_cache_policy
    unroll = genome.unroll_ptr_stride
    placement = genome.load_placement
    pool = allowed_pipelines or PIPELINE_MODES

    op_kind = rng.choices(
        [
            "dag_swap",
            "stall",
            "pipeline",
            "w_cache",
            "x_cache",
            "unroll",
            "load_placement",
            "load_order",
            "load_stall",
            "flags",
            "reg_perm",
        ],
        weights=[0.18, 0.16, 0.12, 0.12, 0.10, 0.08, 0.08, 0.05, 0.05, 0.03, 0.03],
        k=1,
    )[0]

    if op_kind == "dag_swap":
        compute_order = tuple(mutate_dag_swap(compute_order, rng, steps=rng.randint(1, 3)))
    elif op_kind == "stall":
        for _ in range(rng.randint(1, 3)):
            idx = rng.randrange(NUM_COMPUTE_OPS)
            stalls[idx] = max(1, min(11, stalls[idx] + rng.choice((-2, -1, 1, 2))))
    elif op_kind == "pipeline":
        alts = [p for p in pool if p != mode]
        mode = rng.choice(alts) if alts else mode
    elif op_kind == "w_cache":
        w_cache = rng.choice([c for c in W_CACHE_POLICIES if c != w_cache])
    elif op_kind == "x_cache":
        x_cache = rng.choice([c for c in X_CACHE_POLICIES if c != x_cache])
    elif op_kind == "unroll":
        unroll = rng.choice([u for u in UNROLL_PTR_STRIDES if u != unroll])
    elif op_kind == "load_placement":
        placement = rng.choice([lp for lp in LOAD_PLACEMENTS if lp != placement])
    elif op_kind == "load_order":
        alts = [lo for lo in LOAD_ORDERS if lo != load_order]
        load_order = rng.choice(alts)
    elif op_kind == "load_stall":
        slot = rng.randrange(4)
        load_stalls[slot] = max(1, min(5, load_stalls[slot] + rng.choice((-1, 1))))
    elif op_kind == "flags":
        if rng.random() < 0.5:
            yield_mode = rng.choice(YIELD_MODES)
        else:
            reuse_mode = "auto_reuse" if reuse_mode == "none" else "none"
    else:
        i, j = rng.sample(range(8), 2)
        reg_perm[i], reg_perm[j] = reg_perm[j], reg_perm[i]

    mutated = Genome(
        pipeline_mode=mode,
        load_order=load_order,
        compute_order=compute_order,
        stall_overrides=tuple(stalls),
        load_stalls=tuple(load_stalls),  # type: ignore[arg-type]
        yield_mode=yield_mode,
        reuse_mode=reuse_mode,
        reg_perm=tuple(reg_perm),
        w_cache_policy=w_cache,
        x_cache_policy=x_cache,
        unroll_ptr_stride=unroll,
        load_placement=placement,
    )
    return repair_stalls(mutated, sm120=sm120)


def crossover_genome(a: Genome, b: Genome, rng: random.Random, sm120: bool = False) -> Genome:
    """DAG-legal crossover merging schedules and parameter blocks of two parent genomes."""
    compute_order = tuple(crossover_dag_order(a.compute_order, b.compute_order, rng))
    stalls = tuple(
        a.stall_overrides[i] if rng.random() < 0.5 else b.stall_overrides[i]
        for i in range(NUM_COMPUTE_OPS)
    )
    load_stalls = tuple(
        a.load_stalls[i] if rng.random() < 0.5 else b.load_stalls[i] for i in range(4)
    )
    child = Genome(
        pipeline_mode=a.pipeline_mode if rng.random() < 0.5 else b.pipeline_mode,
        load_order=a.load_order if rng.random() < 0.5 else b.load_order,
        compute_order=compute_order,
        stall_overrides=stalls,
        load_stalls=load_stalls,  # type: ignore[arg-type]
        yield_mode=a.yield_mode if rng.random() < 0.5 else b.yield_mode,
        reuse_mode=a.reuse_mode if rng.random() < 0.5 else b.reuse_mode,
        reg_perm=a.reg_perm if rng.random() < 0.5 else b.reg_perm,
        w_cache_policy=a.w_cache_policy if rng.random() < 0.5 else b.w_cache_policy,
        x_cache_policy=a.x_cache_policy if rng.random() < 0.5 else b.x_cache_policy,
        unroll_ptr_stride=a.unroll_ptr_stride if rng.random() < 0.5 else b.unroll_ptr_stride,
        load_placement=a.load_placement if rng.random() < 0.5 else b.load_placement,
    )
    return repair_stalls(child, sm120=sm120)


def local_relaxation_neighbors(
    genome: Genome, rng: random.Random, max_neighbors: int = 8, sm120: bool = False
) -> list[Genome]:
    """Generate USPEX local-relaxation neighbors across stalls, flags, macro-axes, and 1-step DAG."""
    candidates: list[Genome] = []
    seen = {genome.key()}

    def _add(cand: Genome) -> None:
        c = repair_stalls(cand, sm120=sm120)
        k = c.key()
        if k not in seen:
            seen.add(k)
            candidates.append(c)

    # 1. Exact tightened stall relaxation (drop all stalls to minimum legal floor).
    mins = required_compute_stalls(genome.compute_order, sm120=sm120)
    tight_stalls = [1] * NUM_COMPUTE_OPS
    for pos, op_idx in enumerate(genome.compute_order):
        tight_stalls[op_idx] = mins[pos]
    _add(
        replace(
            genome,
            stall_overrides=tuple(tight_stalls),
            load_stalls=(2, 2, 2, 2) if sm120 else (1, 1, 1, 1),
        )
    )

    # 2. Macro-axis single-step flips (cache policy, unroll stride, load placement) and flags.
    for wc in rng.sample(W_CACHE_POLICIES, min(3, len(W_CACHE_POLICIES))):
        if wc != genome.w_cache_policy:
            _add(replace(genome, w_cache_policy=wc))
    for xc in rng.sample(X_CACHE_POLICIES, min(3, len(X_CACHE_POLICIES))):
        if xc != genome.x_cache_policy:
            _add(replace(genome, x_cache_policy=xc))
    for u in UNROLL_PTR_STRIDES:
        if u != genome.unroll_ptr_stride:
            _add(replace(genome, unroll_ptr_stride=u))
    for lp in LOAD_PLACEMENTS:
        if lp != genome.load_placement:
            _add(replace(genome, load_placement=lp))

    _add(replace(genome, reuse_mode="auto_reuse" if genome.reuse_mode == "none" else "none"))
    for ym in YIELD_MODES:
        if ym != genome.yield_mode:
            _add(replace(genome, yield_mode=ym))

    # 3. Single-step compute stall trims and 1-swap DAG refinement.
    for op_idx in rng.sample(range(NUM_COMPUTE_OPS), min(4, NUM_COMPUTE_OPS)):
        if genome.stall_overrides[op_idx] > 1:
            st = list(genome.stall_overrides)
            st[op_idx] -= 1
            _add(replace(genome, stall_overrides=tuple(st)))

    for _ in range(3):
        _add(replace(genome, compute_order=tuple(mutate_dag_swap(genome.compute_order, rng, steps=1))))

    # 4. Modulo-4 register bank swizzle.
    perm = list(genome.reg_perm)
    i, j = rng.sample(range(8), 2)
    perm[i], perm[j] = perm[j], perm[i]
    _add(replace(genome, reg_perm=tuple(perm)))

    if len(candidates) > max_neighbors:
        rng.shuffle(candidates)
        candidates = candidates[:max_neighbors]
    return candidates
