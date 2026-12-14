#!/usr/bin/env python3
"""What the decode profile is bound by: the bytes each kernel streams against its time.

Usage: profile_bandwidth.py --engine <asm-llm-gpu of the profiling build, or its kernels_sm86.o>
                            [--profile artifacts/e2e_t_ef/profile_decode] [--grid artifacts/e2e_t_ef/crossover/stock.json]
                            [--arm C] [--kernel k_fused_qk_rope_gqa]

Reads the summary of the decode profile (profile_decode.py), the traces of one call per model,
and the grid of the two plain kernels (crossover/stock.json), and prints, per model, for the
engine with the rule (arm C):

- the weight kernels: the bytes a launch streams (the classes of the weights and the shapes are
  those of `plain_launches.py`, read from the files and the engine's source: Q, K, O, gate and
  up Q4_K, V and Down Q6_K in half the layers, the head Q6_K), the time a launch takes, and the
  bandwidth that is, against the best the two plain kernels reach in the grid at volumes near it;
- the attention kernel (`--kernel`, the name it has under the arm`: with the cache in FP16 it is
  k_fused_qk_rope_gqa_f16): of every call of the arm, a straight line through its time step by
  step over the 127 steps: what it grows per position and layer, with the standard error, and
  what it is at 512 positions; and how far that line carries to more positions. A weight kernel
  does not grow;
- what share of a step the weight kernels are and at what bandwidth on the whole;
- the most each could still save: the fused kernel at the rate of the best plain kernel near
  its volume and at the best rate any cell of the grid shows, and every weight kernel at that
  best rate.

The times are those of the profile: of a kernel from the completion of the QMD before it to its
own. They say what is bound by what; they are not the speed of the engine.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile_decode  # noqa: E402

Q4, Q6 = 160 / 256, 210 / 256                  # bytes a weight: Q4_K 144 + 16 for 256, Q6_K 128 + 64 + 16 + 2 for 256
VOCAB = 151936
KV_HEADS, HEAD_DIM, CACHE_BYTES = 8, 128, 4       # the three models; the engine's decode cache on this target keeps K and V as FP32
# name: hidden, intermediate, layers, query heads, layers with V and Down in Q6_K (the rest Q4_K)
MODELS = {"Qwen3-0.6B-Q4_K_M.gguf": (1024, 3072, 28, 16, 14), "Qwen3-1.7B-Q4_K_M.gguf": (2048, 6144, 28, 16, 14), "Qwen3-4B-Q4_K_M.gguf": (2560, 9728, 36, 32, 18)}
PEAK = 360.0                                    # GB/s of the card the profile was taken on, 192 bits at 15 Gbps
STEPS_READ = 127


def grid_bands(grid: Path) -> list[tuple[float, float, str]]:
    """Of the two plain kernels, the best bandwidth a cell reaches, by the cell's volume in MB: (MB, GB/s of the better kernel, shape)."""
    d = json.loads(grid.read_text())
    out = []
    for shape, c in d["shapes"].items():
        ns = c["ns_per_launch"]
        out.append((c["bytes_160"] / 1e6, c["bytes_160"] / min(ns["1w"], ns["4w"]), shape))     # bytes a nanosecond is GB/s
    return sorted(out)


def near(bands: list[tuple[float, float]], mb: float, factor: float = 1.3) -> tuple[float, float, float]:
    """The plain kernels' best bandwidth in the cells from mb/factor to mb*factor MB: least, median, greatest."""
    xs = [g for m, g, _ in bands if mb / factor <= m <= mb * factor]
    return (min(xs), statistics.median(xs), max(xs)) if xs else (0.0, 0.0, 0.0)


def per_step(trace: Path, names: dict, kernel: str) -> list[float]:
    """Microseconds the kernel takes a decode step, step by step."""
    chains = profile_decode.decode_chains(profile_decode.graphs_of(trace.read_bytes(), names))
    return [sum(stamp - before for (n, stamp), (_, before) in zip(ch[1:], ch) if n == kernel) / 1e3 for ch in chains]


def line_through(ys: list[float]) -> tuple[float, float, float, float]:
    """The least-squares line of `ys`, a figure per step, against the step: (a step, at the first step, R squared, the standard error of the slope)."""
    xs = list(range(len(ys)))
    mx, my = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    residual = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
    r2 = 1 - sum(r * r for r in residual) / sum((y - my) ** 2 for y in ys)
    error = (sum(r * r for r in residual) / (len(ys) - 2) / sum((x - mx) ** 2 for x in xs)) ** 0.5
    return slope, my - slope * mx, r2, error


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--profile", type=Path, default=HERE / "profile_decode")
    p.add_argument("--grid", type=Path, default=HERE / "crossover" / "stock.json")
    p.add_argument("--engine", type=Path, required=True, help="asm-llm-gpu of the profiling build: the kernel names are read from the pack next to it")
    p.add_argument("--arm", default="C")
    p.add_argument("--kernel", default="k_fused_qk_rope_gqa", help="the attention kernel as it is named under the arm")
    args = p.parse_args(argv)
    bands = grid_bands(args.grid)
    summary = json.loads((args.profile / "summary.json").read_text())
    names = profile_decode.kernel_names(args.engine.with_name("kernels_sm86.o"))
    top = max(g for _, g, _ in bands)
    print(f"card: {PEAK:g} GB/s at most; in the grid of the plain kernels the better of the two reaches "
          f"{top:.0f} GB/s at most, over {len(bands)} cells from {bands[0][0]:.2f} to {bands[-1][0]:.1f} MB; "
          f"the grid was timed on the harness, the profile in the engine's chain of launches\n")
    for model, (hidden, inter, layers, heads, q6_layers) in MODELS.items():
        e = summary["models"][model]["engines"][args.arm]
        us, launches = e["kernel_us"], e["launches_per_step"]
        step = e["step_us"]["mean"]
        print(f"== {model[:-5]}: hidden {hidden}, intermediate {inter}, {layers} layers, {heads} query heads; a step {step:.0f} us on arm {args.arm}")

        def line(title: str, kernel: str, weight_bytes: float) -> tuple[float, float]:
            mb, t, n = weight_bytes / 1e6, us[kernel], launches[kernel]
            gbps = mb * 1e6 / (t * 1e-6) / 1e9
            lo, mid, hi = near(bands, mb / n)
            print(f"   {title:34s} {n:5.0f} x {t / n:7.2f} us = {t:8.1f} us  {100 * t / step:5.1f} %   {mb:8.1f} MB  {gbps:6.1f} GB/s ({100 * gbps / PEAK:4.1f} % of the card; "
                  f"the plain kernels near {mb / n:.1f} MB a launch: {lo:.0f} / {mid:.0f} / {hi:.0f})")
            return t, mb * 1e6 / (t * 1e3)

        def ceiling(what: str, t: float, gbps: float, rate: float) -> None:
            saved = t * (1 - gbps / rate)
            print(f"      {what}, {rate:.0f} GB/s: {t * gbps / rate:7.1f} us instead of {t:.1f}, {saved:5.1f} us less a step, {100 * saved / step:4.2f} % of it")

        q4_layers = layers - q6_layers
        gate_up, v_down = 2 * inter * hidden * Q4 * layers, q6_layers * (hidden * hidden + hidden * inter) * Q6
        fused_t, fused_g = line("fused gate and up, Q4_K", "k_matvec_swiglu_q4_k_q8_1", gate_up)
        cells = sorted(bands, key=lambda b: abs(b[0] - gate_up / 1e6 / launches["k_matvec_swiglu_q4_k_q8_1"]))[:4]
        print("         the plain kernels in the nearest cells of the grid: " + "; ".join(f"{s} {m:.2f} MB at {g:.0f} GB/s" for m, g, s in cells))
        ceiling("the fused kernel, at the rate of the best plain kernel near its volume", fused_t, fused_g, near(bands, gate_up / 1e6 / launches["k_matvec_swiglu_q4_k_q8_1"])[2])
        ceiling("the fused kernel, at the best rate a cell of the grid shows", fused_t, fused_g, top)
        line("head, Q6_K", "k_matvec_q6_k_q8_1", VOCAB * hidden * Q6)
        line("V and Down, Q6_K, four warps", "k_matvec_q6_k_q8_1_4w", v_down)
        # O in every layer; Q and K where V is Q6_K, Q, K and V where it is Q4_K; Down where it is Q4_K
        plain = (layers * hidden * heads * 128 + q6_layers * (heads + 8) * 128 * hidden
                 + q4_layers * (heads + 16) * 128 * hidden + q4_layers * hidden * inter)
        one, four = us.get("k_matvec_q4_k_q8_1", 0.0) + us.get("k_matvec_q4_k_q8_1_4w", 0.0), launches.get("k_matvec_q4_k_q8_1", 0) + launches.get("k_matvec_q4_k_q8_1_4w", 0)
        total_mb = (gate_up + VOCAB * hidden * Q6 + v_down + plain * Q4) / 1e6
        print(f"   {'plain Q4_K projections':34s} {four:5.0f} x {one / four:7.2f} us = {one:8.1f} us  {100 * one / step:5.1f} %   {plain * Q4 / 1e6:8.1f} MB  "
              f"{plain * Q4 / (one * 1e3):6.1f} GB/s ({100 * plain * Q4 / (one * 1e3) / PEAK:4.1f} % of the card)")
        weight_us = one + us["k_matvec_swiglu_q4_k_q8_1"] + us["k_matvec_q6_k_q8_1"] + us["k_matvec_q6_k_q8_1_4w"]
        print(f"   every weight kernel together: {weight_us:.0f} us = {100 * weight_us / step:.1f} % of the step, {total_mb:.0f} MB, "
              f"{total_mb * 1e6 / weight_us / 1e3:.0f} GB/s on the whole")
        ceiling("every weight kernel, at the best rate a cell of the grid shows", weight_us, total_mb * 1e6 / weight_us / 1e3, top)

        # the call prefilled 512 tokens: the first decode step attends to 512 positions
        lines, slope, at_512 = [], 0.0, 0.0
        for trace in sorted(args.profile.glob(f"{model[:-5]}.{args.arm}[0-9].fd3.bin")):
            att_steps = per_step(trace, names, args.kernel)
            slope, at_512, r2, error = line_through(att_steps)
            lines.append(f"{trace.name[-10:-8]}: mean {statistics.mean(att_steps):6.1f} us, first eight {statistics.mean(att_steps[:8]):.0f}, last eight {statistics.mean(att_steps[-8:]):.0f}; "
                         f"{slope * 1e3 / layers:5.1f} ns a position a layer (+- {error * 1e3 / layers:.1f}), {at_512 / layers:5.2f} us a layer at 512 positions, R squared {r2:.3f}")
        att = us[args.kernel]
        print(f"   attention ({args.kernel}): {att:.0f} us = {100 * att / step:.1f} % of the step ({heads} CTAs of 512 threads a layer, the KV range not split); by call:")
        print("\n".join("      " + line for line in lines))
        fused = per_step(args.profile / f"{model[:-5]}.{args.arm}1.fd3.bin", names, "k_matvec_swiglu_q4_k_q8_1")
        print(f"   the fused gate and up kernel over the same steps: {statistics.mean(fused[:8]):.0f} and {statistics.mean(fused[-8:]):.0f} us: it does not depend on the position")
        # one CTA a query head reads its KV head's K and V rows of every position: a row is HEAD_DIM * 4 bytes with the cache in FP32
        row_bytes = HEAD_DIM * (2 if args.kernel.endswith("_f16") else CACHE_BYTES)
        att_mb = (512 + (STEPS_READ - 1) / 2) * layers * KV_HEADS * row_bytes * 2 / 1e6
        print(f"   the cache it reads over the {STEPS_READ} steps: {att_mb:.0f} MB a step on the whole, {att_mb / att * 1e3:.0f} GB/s of it over the kernel's time; "
              f"each row is read by {heads // KV_HEADS} CTAs")
        for pos in (512, 1024, 2048, 4096):
            at = at_512 + slope * (pos - 512)
            print(f"      at {pos:4d} positions, on the line of the last call, if nothing else changed: attention {at:6.0f} us, the step {(step - att + at):6.0f} us, attention {100 * at / (step - att + at):4.1f} % of it")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
