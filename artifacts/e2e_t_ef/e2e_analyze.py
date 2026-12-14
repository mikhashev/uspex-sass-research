#!/usr/bin/env python3
"""The analysis of the end-to-end decode check, exactly as `PREREG_E2E_T_EF.md` section 4 states it.

Reads the `calls.jsonl` of `three_arms.py` and writes, per model:
- for every contrast, the 16 (or n) block values r_j = 100 * ln(t_X / t_Y) of decode time, their
  median, and the sign-test interval from the order statistics: primary contrasts at coverage
  at least 1 - 0.05/6 (Bonferroni over six), secondary at least 0.95;
- the verdict of each primary contrast (FASTER, SLOWER, NO EFFECT OF MDE OR MORE, BELOW MDE,
  INCONCLUSIVE);
- the negative control on prefill, and COMPROMISED when it fails;
- the time reduction (1 - t1/t0) and the speed-up (t0/t1 - 1) from the median times;
- the parity calls: held and recorded criteria.

Usage: e2e_analyze.py <run dir> [--mde 1.0] [--out <file.md>]
Exit code: 0 when the run is complete and analysable, 2 when it is not (a missing or failed
call, an incomplete block, a held parity criterion that fails); the report says which.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

ARMS = ("A", "B", "C", "D")
PRIMARY = (("kernel", "B", "A"), ("rule", "C", "A"))
SECONDARY = (("both", "D", "A"), ("kernel under the new rule", "D", "C"), ("rule under the new kernel", "D", "B"))
HELD = (("B", "A"), ("D", "C"))
RECORDED = (("C", "A"), ("D", "B"))
N_PRIMARY_TESTS = 6          # two primary contrasts on three models
ALPHA = 0.05
PREFILL_LIMIT = 1.0          # percent, the negative control


def sign_interval_rank(n: int, alpha: float) -> tuple[int, float]:
    """The largest k with 2 * P(Bin(n, 1/2) <= k - 1) <= alpha: the interval is [x_(k), x_(n+1-k)].
    Returns k (1-based) and the exact coverage. k = 0 means no interval of that coverage exists."""
    best = (0, 0.0)
    for k in range(1, n // 2 + 1):
        tail = sum(comb(n, i) for i in range(k)) / 2 ** n
        if 2 * tail <= alpha:
            best = (k, 1 - 2 * tail)
    return best


def contrast(values: list[float], alpha: float) -> dict:
    xs = sorted(values)
    n = len(xs)
    k, coverage = sign_interval_rank(n, alpha)
    lo, hi = (xs[k - 1], xs[n - k]) if k else (None, None)
    return {"n": n, "values": values, "estimate": statistics.median(xs), "interval": [lo, hi], "coverage": coverage}


def verdict(c: dict, mde: float) -> str:
    lo, hi = c["interval"]
    est = c["estimate"]
    if lo is None:
        return "INCONCLUSIVE"
    if hi < 0 and est <= -mde:
        return "FASTER"
    if lo > 0 and est >= mde:
        return "SLOWER"
    # the last three are exclusive: an interval that excludes 0 is BELOW MDE, one that holds 0 and
    # lies inside (-MDE, +MDE) is NO EFFECT OF MDE OR MORE
    if hi < 0 or lo > 0:
        return "BELOW MDE" if -mde < est < mde else "INCONCLUSIVE"
    if -mde < lo and hi < mde:
        return "NO EFFECT OF MDE OR MORE"
    return "INCONCLUSIVE"


def load(run_dir: Path) -> list[dict]:
    with open(run_dir / "calls.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def blocks_of(rows: list[dict]) -> tuple[dict, list[str]]:
    """model -> block -> arm -> perf; and the problems that make the run not analysable."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    problems = []
    for r in rows:
        if r.get("kind") != "timed":
            continue
        where = f"{r['model']} block {r['block']} arm {r['arm']}"
        if r.get("returncode") != 0:
            problems.append(f"{where}: exit {r.get('returncode')}")
        elif not r.get("perf"):
            problems.append(f"{where}: no perf block")
        else:
            out[r["model"]][r["block"]][r["arm"]] = r["perf"]
    for model, blocks in out.items():
        for b, arms in blocks.items():
            missing = [a for a in ARMS if a not in arms]
            if missing:
                problems.append(f"{model} block {b}: missing {''.join(missing)}")
    return out, problems


def parity_of(rows: list[dict]) -> tuple[dict, list[str]]:
    ids: dict = defaultdict(dict)
    for r in rows:
        if r.get("kind") == "parity":
            ids[r["model"]][r["arm"]] = r.get("token_ids") if r.get("returncode") == 0 else None
    out, problems = {}, []
    for model, arms in ids.items():
        out[model] = {"held": [], "recorded": []}
        for kind, pairs in (("held", HELD), ("recorded", RECORDED)):
            for x, y in pairs:
                a, b = arms.get(x), arms.get(y)
                if a is None or b is None:
                    entry = {"arm": x, "against": y, "equal": False, "common_prefix": None}
                else:
                    prefix = next((i for i, (p, q) in enumerate(zip(a, b)) if p != q), min(len(a), len(b)))
                    entry = {"arm": x, "against": y, "equal": a == b, "common_prefix": prefix, "lengths": [len(a), len(b)]}
                out[model][kind].append(entry)
                if kind == "held" and not entry["equal"]:
                    problems.append(f"{model}: held parity {x} = {y} fails")
    return out, problems


def analyse(rows: list[dict], mde: float, stopped: str | None = None) -> dict:
    blocks, problems = blocks_of(rows)
    parity, parity_problems = parity_of(rows)
    problems += parity_problems
    if stopped:
        problems.append(f"the driver stopped: {stopped}")
    for model in blocks:
        if model not in parity:
            problems.append(f"{model}: timed calls without parity calls")
    result = {"mde_pct": mde, "problems": problems, "parity": parity, "models": {}}
    alpha_primary = ALPHA / N_PRIMARY_TESTS
    for model, bl in sorted(blocks.items()):
        complete = [bl[b] for b in sorted(bl) if all(a in bl[b] for a in ARMS)]

        def r(x: str, y: str, field: str) -> list[float]:
            return [100 * math.log(blk[x][field] / blk[y][field]) for blk in complete]

        m = {"blocks": len(complete), "primary": {}, "secondary": {}, "prefill_control": {}, "times": {}}
        for name, x, y in PRIMARY:
            c = contrast(r(x, y, "decode_ms"), alpha_primary)
            c["verdict"] = verdict(c, mde)
            m["primary"][f"{name}: {x} against {y}"] = c
        for name, x, y in SECONDARY:
            m["secondary"][f"{name}: {x} against {y}"] = contrast(r(x, y, "decode_ms"), ALPHA)
        inter = [dc - ba for dc, ba in zip(r("D", "C", "decode_ms"), r("B", "A", "decode_ms"))]
        m["secondary"]["interaction: (D-C) - (B-A)"] = contrast(inter, ALPHA)
        compromised = False
        for x in ("B", "C", "D"):
            c = contrast(r(x, "A", "prefill_ms"), ALPHA)
            lo, hi = c["interval"]
            c["fails"] = lo is not None and (lo > 0 or hi < 0) and abs(c["estimate"]) > PREFILL_LIMIT
            compromised |= c["fails"]
            m["prefill_control"][f"{x} against A"] = c
        m["compromised"] = compromised
        for a in ARMS:
            m["times"][a] = {"decode_ms_median": statistics.median(blk[a]["decode_ms"] for blk in complete),
                             "prefill_ms_median": statistics.median(blk[a]["prefill_ms"] for blk in complete),
                             "decode_tps_median": statistics.median(blk[a]["decode_tps"] for blk in complete)}
        t0 = m["times"]["A"]["decode_ms_median"]
        for a in ("B", "C", "D"):
            t1 = m["times"][a]["decode_ms_median"]
            m["times"][a]["time_reduction_pct_vs_A"] = (1 - t1 / t0) * 100
            m["times"][a]["speedup_pct_vs_A"] = (t0 / t1 - 1) * 100
        result["models"][model] = m
    result["analysable"] = not problems
    return result


def fmt(x) -> str:
    return "-" if x is None else f"{x:+.3f}"


def report(res: dict) -> str:
    lines = ["# End-to-end decode check: analysis", "",
             f"MDE {res['mde_pct']} % of decode time. r = 100 ln(t_X / t_Y), per block; estimate = median; "
             "interval from order statistics (sign test).", ""]
    if res["problems"]:
        lines += ["**Not analysable under the registration:**", ""] + [f"- {p}" for p in res["problems"]] + [""]
    for model, m in res["models"].items():
        lines += [f"## {model}", "", f"{m['blocks']} complete blocks" + ("; **COMPROMISED** (prefill control)" if m["compromised"] else ""), "",
                  "| contrast | estimate | interval | coverage | verdict |", "|---|---:|---|---:|---|"]
        for name, c in m["primary"].items():
            lines.append(f"| {name} | {fmt(c['estimate'])} | [{fmt(c['interval'][0])}, {fmt(c['interval'][1])}] | {c['coverage']:.4f} | {c['verdict']} |")
        for name, c in m["secondary"].items():
            lines.append(f"| {name} (secondary) | {fmt(c['estimate'])} | [{fmt(c['interval'][0])}, {fmt(c['interval'][1])}] | {c['coverage']:.4f} | - |")
        lines += ["", "| arm | decode ms | prefill ms | decode tok/s | time reduction vs A | speed-up vs A |", "|---|---:|---:|---:|---:|---:|"]
        for a, t in m["times"].items():
            lines.append(f"| {a} | {t['decode_ms_median']:.2f} | {t['prefill_ms_median']:.3f} | {t['decode_tps_median']:.2f} | "
                         f"{fmt(t.get('time_reduction_pct_vs_A'))} % | {fmt(t.get('speedup_pct_vs_A'))} % |")
        lines += ["", "Prefill control: " + "; ".join(f"{k} {fmt(c['estimate'])} [{fmt(c['interval'][0])}, {fmt(c['interval'][1])}]"
                                                    + (" FAILS" if c["fails"] else "") for k, c in m["prefill_control"].items()), ""]
        p = res["parity"].get(model)
        if p:
            lines.append("Parity: " + "; ".join(f"{e['arm']} = {e['against']}: {'equal' if e['equal'] else 'DIFFERENT'} (common prefix {e['common_prefix']})"
                                                for e in p["held"] + p["recorded"]))
            lines.append("")
        lines.append("Block values r_j, primary: " + "; ".join(f"{name}: " + ", ".join(f"{v:+.3f}" for v in c["values"]) for name, c in m["primary"].items()))
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path)
    p.add_argument("--mde", type=float, default=1.0, help="percent of decode time; the registration fixes 1.0")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    summary = args.run_dir / "summary.json"
    stopped = json.loads(summary.read_text(encoding="utf-8")).get("stopped") if summary.is_file() else None
    res = analyse(load(args.run_dir), args.mde, stopped)
    text = report(res)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 0 if res["analysable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
