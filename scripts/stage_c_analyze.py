#!/usr/bin/env python3
"""Stage C, the analysis: prints the verdict of PREREG_STAGE_C.md with the rule text
of its section 5 quoted verbatim, from the raw files of the runs.

Usage: stage_c_analyze.py --phase0 <dir> [--phase1 <dir> --confirm <dir>]
                          [--out <file.md>] [--curves <file.csv>] [--allow-unregistered]

Phase 0 alone prints its gate: noise, E, T*, T_ref, G, q and P, which gate
decided, and every number recomputed from aa_floor.jsonl, scan.jsonl and
retiming.jsonl next to the summary; a difference stops the analysis. With
Phase 1 and the confirmation pass the primary test follows: USPEX against
random on the ten confirmation medians per method, exact one-sided
Mann-Whitney, alternative "USPEX is faster", p < 0.05, and the primary rule.
A winner that failed parity takes the T_ref of its pass as its endpoint; with
fewer than 8 runs with an endpoint in a compared method there is no verdict.
Then the secondary readouts, reported and not part of the verdict: local
against random, the regret against T* per run, the curve of best-so-far against
billed evaluations per method, and the kernel goal, a verdict of its own.

Every run must be registered: FROZEN at its recorded commit, one freezing
commit for all, a clean tree, the kernel checkout at the registered commit.
Otherwise the report says so and the script
exits with 2, unless --allow-unregistered is given for an exploratory read.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import gpu_telemetry
from stage_c_common import FROZEN, LLM_ASM_HEAD, mann_whitney_exact, prereg_status
from stage_c_phase0 import (
    REGISTERED, STAGE_C_PIPELINES, effect_threshold, gate_a, gate_b, paired_noise, verdict as phase0_verdict,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_SEEDS = (101, 202, 303, 404, 505, 606, 707, 808, 909, 1010)
METHODS = ("random", "local", "uspex")
ALPHA = 0.05
MIN_RUNS = 8  # fewer runs with an endpoint in a compared method, and the exact test cannot reach alpha
KERNEL_GOAL_FLOOR_PCT = 2.0

# Section 5 of PREREG_STAGE_C.md, from its "Primary test" to the line on random.
RULE_FIRST, RULE_LAST = "- **Primary test:**", "  - If random is faster by the same rule"
RULE_TEXT = [
    "- **Primary test:** USPEX against random on the ten `T_w` values per method; exact one-sided",
    "  Mann-Whitney U, alternative \"USPEX is faster\", `p < 0.05`.",
    "- **Primary rule:**",
    "  - **SUPPORTED** if `p < 0.05` and `median(T_w random) - median(T_w uspex) >= E x T_ref`",
    "    (the same base as gate A).",
    "  - **NOT SUPPORTED** otherwise, with both gates passed.",
    "  - **UNINFORMATIVE** if either of the two compared methods has fewer than 8 runs with an",
    "    endpoint (the exact test cannot reach `p < 0.05` on very small samples; only a second device",
    "    fault under section 6 removes a run).",
    "  - If random is faster by the same rule, report it as such.",
]


def load(folder: Path, stage: str) -> dict:
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if stage == "search":
        if "runs" not in summary or "provenance" not in summary:
            raise ValueError(f"{folder} is not the output of the Phase 1 search")
    elif summary.get("stage") != stage:
        raise ValueError(f"{folder} is not the output of the {stage} run")
    return summary


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("{")]


def rule_text_at(commit: str) -> list[str]:
    """The rule as the registration has it at the commit, by its first and last line."""
    res = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{commit}:PREREG_STAGE_C.md"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"PREREG_STAGE_C.md is not in commit {commit[:12]}")
    lines = res.stdout.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith(RULE_FIRST))
    last = next(i for i, line in enumerate(lines) if line.startswith(RULE_LAST))
    return lines[first: last + 1]


def registration_of(summaries: dict[str, dict], folders: dict[str, Path]) -> dict:
    """Every run on the GPU, against the registered kernel checkout, FROZEN at its recorded
    commit, on a clean tree, and one freezing commit for them all."""
    from stage_c_common import freezing_commit

    problems, commits = [], set()
    for name, summary in summaries.items():
        prov = summary.get("provenance", {})
        if summary.get("mode") != "gpu":
            problems.append(f"{name} is a {summary.get('mode')} run")
        elif summary.get("registration", {}).get("purpose") == "shakedown":
            problems.append(f"{name} is a shakedown, the default combination and stock only")
        if prov.get("git_dirty"):
            problems.append(f"{name} was recorded from a dirty tree")
        head = str(prov.get("llm_asm_head") or "")
        if not head.startswith(LLM_ASM_HEAD):
            problems.append(f"{name} was recorded against llm.asm at {head[:12] or 'an unknown commit'}, not at {LLM_ASM_HEAD}")
        frozen = freezing_commit(str(prov.get("git_head", "")))
        if frozen is None:
            problems.append(f"{name} was recorded before the registration was {FROZEN}")
        else:
            commits.add(frozen)
    if len(commits) > 1:
        problems.append(f"the runs belong to different freezing commits: {sorted(c[:12] for c in commits)}")
    return {"ok": not problems, "problems": problems, "freezing_commit": next(iter(commits)) if len(commits) == 1 else None}


def registered_settings_problems(phase0: dict, phase1: dict | None, confirm: dict | None) -> list[str]:
    """What differs from the registration, for runs that claim to be registered."""
    from search.genome import Genome

    problems = []
    s0 = phase0["settings"]
    for key, value in REGISTERED.items():
        if s0[key] != (list(value) if isinstance(value, tuple) else value):
            problems.append(f"phase0: {key} {s0[key]} against the registered {value}")
    if phase0.get("stock_check", {}).get("ok") is not True:
        problems.append("phase0: did not check that the baseline genome is the upstream kernel")
    if phase1 is None:
        return problems
    if phase1["budget"] != REGISTERED["budget"]:
        problems.append(f"phase1: budget {phase1['budget']} against the registered {REGISTERED['budget']}")
    if phase1["pipelines"] != list(STAGE_C_PIPELINES):
        problems.append(f"phase1: pipelines {phase1['pipelines']} against the registered {list(STAGE_C_PIPELINES)}")
    if [int(x) for x in phase1["shape"].split("x")] != list(REGISTERED["shape"]) or phase1["variant"] != REGISTERED["variant"]:
        problems.append("phase1: not run at the registered shape and kernel")
    for key in ("l2_mb", "iters", "rounds"):
        if key in phase1 and phase1[key] != REGISTERED[key]:
            problems.append(f"phase1: {key} {phase1[key]} against the registered {REGISTERED[key]}")
    if confirm is not None:
        # Every registered seed was started. Whether enough runs survived is the rule on the
        # minimum sample, not a question of registration.
        started: dict[str, set[int]] = {}
        for r in confirm["runs"] + list(confirm["inputs"].get("phase1_excluded_runs", [])):
            started.setdefault(r["method"], set()).add(r["seed"])
        for m in METHODS:
            if sorted(started.get(m, ())) != list(EXPECTED_SEEDS):
                problems.append(f"confirmation: `{m}` was started on seeds {sorted(started.get(m, ()))}, not the ten registered")
        from stage_c_confirm import REGISTERED as CONFIRMED

        c = confirm["settings"]
        if (c["passes"], c["shuffle_seed"], c["stress"], c["parity_seeds"]) != (
            CONFIRMED["passes"], CONFIRMED["shuffle_seed"], CONFIRMED["stress"], list(CONFIRMED["parity_seeds"])
        ):
            problems.append("confirmation: not run with the registered passes, seed, stress and parity seeds")
    return problems


def recompute_phase0(summary: dict, folder: Path) -> dict:
    """Phase 0 again from its raw files, to be compared with its summary."""
    from search.genome import Genome

    settings = summary["settings"]
    aa = load_jsonl(folder / "aa_floor.jsonl")
    pairs = []
    for i in range(1, settings["aa_pairs"] + 1):
        sides = {r["side"]: r["elapsed_us"] for r in aa if r.get("pair") == i}
        pairs.append((sides["A"], sides["B"]))
    scan = load_jsonl(folder / "scan.jsonl")
    candidates = [r for r in scan if r["kind"] == "candidate"]
    retiming = load_jsonl(folder / "retiming.jsonl")
    medians: dict[str, float] = {}
    for r in retiming:
        if r.get("kind") != "warmup":
            medians.setdefault(r["item"], []).append(r["elapsed_us"])
    # The calls of stock that begin every block, in the order of the files.
    warmup = {"aa_floor": next((r["elapsed_us"] for r in aa if r.get("kind") == "warmup"), None),
              "scan": next((r["elapsed_us"] for r in scan if r.get("kind") == "warmup"), None),
              "retiming": [r["elapsed_us"] for r in retiming if r.get("kind") == "warmup"]}
    medians = {item: statistics.median(v) for item, v in medians.items()}
    t_ref_key = Genome.from_dict(summary["retiming"]["t_ref"]["genome"]).key()
    t_star = min(v for item, v in medians.items() if item != "stock")
    noise = paired_noise(pairs)
    e = effect_threshold(noise, settings["floor_pct"])
    a = gate_a(medians[t_ref_key], t_star, e)
    b = gate_b([r["elapsed_us"] for r in candidates if r["status"] == "ok"], len(candidates), t_star, e, settings["budget"])
    return {"warmup": warmup, "noise_pct": noise, "E_pct": e, "T_star": t_star, "T_ref": medians[t_ref_key], "stock": medians["stock"],
            "medians": medians, "stock_scan_us": [r["elapsed_us"] for r in scan if r["kind"] == "stock"],
            "G_pct": a["G_pct"], "q": b["q"], "P": b["P"], "verdict": phase0_verdict(a, b), "scanned": len(candidates)}


def compare_phase0(summary: dict, again: dict) -> list[str]:
    """Differences between the summary of Phase 0 and what its raw files give."""
    ret = summary["retiming"]
    pairs = [
        ("noise", summary["aa_floor"]["noise_pct"], again["noise_pct"]),
        ("E", summary["E_pct"], again["E_pct"]),
        ("T*", ret["t_star"]["median_us"], again["T_star"]),
        ("T_ref", ret["t_ref"]["median_us"], again["T_ref"]),
        ("stock", ret["stock"]["median_us"], again["stock"]),
        ("G", summary["gate_a"]["G_pct"], again["G_pct"]),
        ("q", summary["gate_b"]["q"], again["q"]),
        ("P", summary["gate_b"]["P"], again["P"]),
        ("scanned", summary["scan"]["scanned"], again["scanned"]),
    ]
    out = [f"{name}: summary {a!r}, raw files {b!r}" for name, a, b in pairs if abs(a - b) > 1e-9 * max(1.0, abs(a), abs(b))]
    out += [f"median of {it['item'][:12]}: summary {it['median_us']!r}, raw files {again['medians'].get(it['item'])!r}"
            for it in ret["items"] if abs(it["median_us"] - again["medians"].get(it["item"], float("nan"))) > 1e-9]
    if summary["scan"]["stock_us"] != again["stock_scan_us"]:
        out.append("the stock timings of the scan differ from the summary")
    # A run without the warm-up calls has none in either; one with them has them in both.
    warm = {"aa_floor": summary["aa_floor"].get("warmup_us"), "scan": summary["scan"].get("warmup_us"),
            "retiming": summary["retiming"].get("warmup_us", [])}
    if warm != again["warmup"]:
        out.append(f"warm-up calls: summary {warm}, raw files {again['warmup']}")
    if (summary["verdict"], summary["decided_by"]) != (again["verdict"]["verdict"], again["verdict"]["decided_by"]):
        out.append(f"verdict: summary {summary['verdict']} by {summary['decided_by']}, raw files {again['verdict']}")
    return out


def primary_rule(uspex: list[float], random: list[float], e_pct: float, t_ref: float) -> dict:
    """The primary rule of section 5, and its mirror for random."""
    m_u, m_r = statistics.median(uspex), statistics.median(random)
    needed = e_pct / 100 * t_ref
    faster = mann_whitney_exact(uspex, random)
    mirror = mann_whitney_exact(random, uspex)
    return {
        "median_uspex": m_u, "median_random": m_r, "difference": m_r - m_u, "needed": needed,
        "U": faster["U"], "p": faster["p"], "labelings": faster["labelings"],
        "supported": faster["p"] < ALPHA and (m_r - m_u) >= needed,
        "random_faster": mirror["p"] < ALPHA and (m_u - m_r) >= needed,
        "p_random_faster": mirror["p"],
    }


def best_so_far(trace: list[dict], budget: int) -> list[float | None]:
    """The fastest time among the first k billed evaluations, for k = 1..budget."""
    first_ok: dict[int, float] = {}
    for r in trace:
        if r.get("status") == "ok" and r.get("elapsed_us") is not None and not r.get("cached"):
            first_ok[r["eval_idx"]] = min(r["elapsed_us"], first_ok.get(r["eval_idx"], float("inf")))
    out, best = [], None
    for k in range(1, budget + 1):
        if k in first_ok:
            best = first_ok[k] if best is None else min(best, first_ok[k])
        out.append(best)
    return out


def curves_of(folder: Path, runs: list[dict], budget: int) -> dict[str, list[list[float | None]]]:
    out: dict[str, list[list[float | None]]] = {}
    for r in runs:
        trace = load_jsonl(folder / f"{r['method']}_seed{r['seed']}.jsonl")
        out.setdefault(r["method"], []).append(best_so_far(trace, budget))
    return out


def kernel_goal(confirm: dict, noise_pct: float) -> dict:
    """The best confirmed winner against stock in the same pass; its own verdict."""
    best = confirm.get("best_winner")
    if not best:
        return {"verdict": "NO WINNER", "reason": "no confirmed winner passed parity"}
    gain = -best["vs_stock_pct"]
    threshold = effect_threshold(noise_pct, KERNEL_GOAL_FLOOR_PCT)
    stress = confirm.get("stress") or {}
    stress_ok = stress.get("status") == "ok" and not stress.get("failed") and bool(stress.get("runs")) and all(r["pass"] for r in stress["runs"])
    passed = gain >= threshold and stress_ok
    return {"verdict": "PASS" if passed else "FAIL", "gain_pct": gain, "threshold_pct": threshold,
            "median_us": best["median_us"], "stock_us": confirm["stock_median_us"], "stress_ok": stress_ok}


def fmt(x: float | None, digits: int = 2) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def analyze(args: argparse.Namespace) -> tuple[str, int]:
    phase0 = load(args.phase0, "phase0")
    names = {"phase0": args.phase0}
    summaries = {"phase0": phase0}
    phase1 = confirm = None
    if args.phase1 or args.confirm:
        if not (args.phase1 and args.confirm):
            raise ValueError("--phase1 and --confirm go together")
        phase1, confirm = load(args.phase1, "search"), load(args.confirm, "confirmation")
        names.update(phase1=args.phase1, confirm=args.confirm)
        summaries.update(phase1=phase1, confirm=confirm)
    reg = registration_of(summaries, names)
    if reg["ok"]:
        reg["problems"] = registered_settings_problems(phase0, phase1, confirm)
        reg["ok"] = not reg["problems"]
    out: list[str] = []
    out.append("# Stage C analysis\n")
    out.append(f"Phase 0: `{args.phase0}`" + (f", Phase 1: `{args.phase1}`, confirmation: `{args.confirm}`" if phase1 else "") + "\n")
    if not reg["ok"]:
        out.append("**NOT REGISTERED.** " + "; ".join(reg["problems"]) + ". Everything below is exploratory.\n")
    else:
        out.append(f"Registered: every run {FROZEN} at freezing commit `{reg['freezing_commit'][:12]}`, clean trees.\n")

    # Phase 0, from its summary and again from its raw files.
    again = recompute_phase0(phase0, args.phase0)
    differences = compare_phase0(phase0, again)
    s, a, b = phase0["settings"], phase0["gate_a"], phase0["gate_b"]
    out.append("## Phase 0\n")
    out.append(f"Shape {s['shape'][0]}x{s['shape'][1]}, kernel `{s['variant']}`, `--l2-mb {s['l2_mb']} --iters {s['iters']} --rounds {s['rounds']}`; "
               f"A/A floor {s['aa_pairs']} pairs of runs of {s['aa_rounds']} rounds.\n")
    out.append("| quantity | value |\n|---|---|")
    if again["warmup"]["aa_floor"] is not None:
        w = again["warmup"]
        out.append(f"| the call of stock that begins each block, in no median | A/A {w['aa_floor']:.2f} us; scan {w['scan']:.2f} us; "
                   f"re-timing, per pass: {', '.join(f'{x:.2f}' for x in w['retiming'])} us |")
    out.append(f"| noise, median absolute paired difference | {phase0['aa_floor']['noise_pct']:.3f} % |")
    out.append(f"| E = max(3 x noise, {s['floor_pct']} %) | {phase0['E_pct']:.3f} % |")
    out.append(f"| combinations scanned / timed / rejected | {phase0['scan']['scanned']} / {phase0['scan']['timed']} / {sum(phase0['scan']['rejected'].values())} |")
    out.append(f"| T*, the fastest re-timed median | {phase0['retiming']['t_star']['median_us']:.2f} us |")
    out.append(f"| T_ref, the default combination | {phase0['retiming']['t_ref']['median_us']:.2f} us |")
    out.append(f"| stock | {phase0['retiming']['stock']['median_us']:.2f} us |")
    out.append(f"| gate A (signal): G = (T_ref - T*) / T_ref against E | {a['G_pct']:+.3f} % against {a['E_pct']:.3f} %: {'pass' if a['pass'] else 'FAIL'} |")
    out.append(f"| gate B (power): q, P = 1 - (1 - q)^{s['budget']} against 0.95 | {b['q']:.4f}, {b['P']:.4f}: {'pass' if b['pass'] else 'FAIL'} |")
    out.append("")
    out.append(gpu_telemetry.describe(phase0.get("telemetry")) + "\n")
    if differences:
        out.append("**STOP: the summary of Phase 0 and its raw files disagree.**\n")
        out.extend(f"- {d}" for d in differences)
        return "\n".join(out) + "\n", 1
    out.append("Every number above was recomputed from `aa_floor.jsonl`, `scan.jsonl` and `retiming.jsonl` and matches the summary.\n")
    if phase0["verdict"] != "PROCEED":
        out.append(f"**Phase 0 verdict: {phase0['verdict']}, decided by {phase0['decided_by']}.** Phase 1 is not run: the comparison could not tell the methods apart on this shape.\n")
        return "\n".join(out) + "\n", 0 if reg["ok"] else 2
    if phase1 is None:
        out.append("**Phase 0 verdict: both gates pass; Phase 1 is informative to run.**\n")
        return "\n".join(out) + "\n", 0 if reg["ok"] else 2

    # The rule, verbatim, and the primary test.
    commit = reg["freezing_commit"] or ("HEAD" if prereg_status("HEAD") == FROZEN else None)
    if commit is not None and rule_text_at(commit) != RULE_TEXT:
        raise RuntimeError("the rule text this script implements no longer matches PREREG_STAGE_C.md; update RULE_TEXT before reading a result")
    out.append("## Phase 1 and the confirmation pass\n")
    out.append("The rule, `PREREG_STAGE_C.md` section 5 as the registration has it:\n")
    out.append("```text\n" + "\n".join(RULE_TEXT) + "\n```\n")
    runs = confirm["runs"]
    excluded = list(confirm["inputs"].get("phase1_excluded_runs", []))
    by_method: dict[str, list[float]] = {}
    failed: dict[str, int] = {}
    for r in runs:
        by_method.setdefault(r["method"], []).append(r["T_w"])
        failed[r["method"]] = failed.get(r["method"], 0) + (r["endpoint"] == "t_ref")
    out.append(f"Runs with an endpoint: {len(runs)}; excluded by a second device fault: {len(excluded)}; "
               f"at T_ref for a winner that failed parity: {sum(failed.values())}.\n")
    out.append("| method | runs | at T_ref for a parity failure | median T_w, us | min | max | median regret (T_w - T*) / T* |\n|---|---|---|---|---|---|---|")
    t_star = phase0["retiming"]["t_star"]["median_us"]
    for m in METHODS:
        v = by_method.get(m, [])
        if v:
            regret = statistics.median((x - t_star) / t_star * 100 for x in v)
            out.append(f"| `{m}` | {len(v)} | {failed.get(m, 0)} | {statistics.median(v):.2f} | {min(v):.2f} | {max(v):.2f} | {regret:+.2f} % |")
        else:
            out.append(f"| `{m}` | 0 | 0 | - | - | - | - |")
    out.append("")
    if min(len(by_method.get("uspex", [])), len(by_method.get("random", []))) < MIN_RUNS:
        out.append(f"**UNINFORMATIVE: fewer than {MIN_RUNS} runs with an endpoint in a compared method.** "
                   "The exact test cannot reach its threshold on a sample that small; there is no verdict.\n")
        return "\n".join(out) + "\n", 0 if reg["ok"] else 2
    e_pct, t_ref = phase0["E_pct"], phase0["retiming"]["t_ref"]["median_us"]
    p = primary_rule(by_method["uspex"], by_method["random"], e_pct, t_ref)
    out.append("### Primary test: USPEX against random\n")
    out.append(f"Exact one-sided Mann-Whitney U, alternative \"USPEX is faster\": U = {p['U']:.1f}, p = {p['p']:.5f} "
               f"({p['labelings']} labelings). Median T_w: USPEX {p['median_uspex']:.2f} us, random {p['median_random']:.2f} us; "
               f"random minus USPEX {p['difference']:+.2f} us against the {p['needed']:.2f} us of E x T_ref.\n")
    if p["supported"]:
        out.append("**Verdict: SUPPORTED.**\n")
    else:
        out.append("**Verdict: NOT SUPPORTED**, with both gates passed.\n")
    if p["random_faster"]:
        out.append(f"Random is faster by the same rule (p = {p['p_random_faster']:.5f}); reported as such.\n")

    # Secondary: local against random, and the curves.
    out.append("### Secondary, reported and not part of the verdict\n")
    if by_method.get("local") and by_method.get("random"):
        lr = mann_whitney_exact(by_method["local"], by_method["random"])
        rl = mann_whitney_exact(by_method["random"], by_method["local"])
        out.append(f"Local against random, same test: U = {lr['U']:.1f}, p = {lr['p']:.5f}; the other way p = {rl['p']:.5f}. "
                   f"Median T_w: local {statistics.median(by_method['local']):.2f} us, random {statistics.median(by_method['random']):.2f} us.\n")
    curves = curves_of(args.phase1, runs, phase1["budget"])
    points = [k for k in (1, 10, 25, 50, 75, 100, 150, 200, 250, 300) if k <= phase1["budget"]]
    out.append("Best-so-far against billed evaluations, median over the runs of a method, us:\n")
    out.append("| evaluations | " + " | ".join(METHODS) + " |\n|---|" + "---|" * len(METHODS))
    for k in points:
        cells = []
        for m in METHODS:
            v = [c[k - 1] for c in curves.get(m, []) if c[k - 1] is not None]
            cells.append(fmt(statistics.median(v)) if v else "-")
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    out.append("")
    if args.curves:
        lines = ["method,seed,evaluations,best_so_far_us"]
        for m in METHODS:
            for r in runs:
                if r["method"] == m:
                    trace = load_jsonl(args.phase1 / f"{m}_seed{r['seed']}.jsonl")
                    lines.extend(f"{m},{r['seed']},{k},{v}" for k, v in enumerate(best_so_far(trace, phase1["budget"]), 1) if v is not None)
        args.curves.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if confirm.get("telemetry"):
        out.append(gpu_telemetry.describe({"all": confirm["telemetry"]["passes"]}) + "\n")
    goal = kernel_goal(confirm, phase0["aa_floor"]["noise_pct"])
    out.append("### Kernel goal, a verdict of its own\n")
    out.append(f"The best confirmed winner against stock in the same pass: {goal['median_us']:.2f} us against {goal['stock_us']:.2f} us, "
               f"{goal['gain_pct']:.2f} % off stock; threshold max(3 x noise, {KERNEL_GOAL_FLOOR_PCT} %) = {goal['threshold_pct']:.3f} %; "
               f"stress {'passes' if goal['stress_ok'] else 'FAILS or was not run'}.\n")
    out.append(f"**Kernel goal: {goal['verdict']}.**\n")
    return "\n".join(out) + "\n", 0 if reg["ok"] else 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--phase0", type=Path, required=True)
    p.add_argument("--phase1", type=Path)
    p.add_argument("--confirm", type=Path)
    p.add_argument("--out", type=Path, help="also write the report here")
    p.add_argument("--curves", type=Path, help="also write the best-so-far curves per run as CSV")
    p.add_argument("--allow-unregistered", action="store_true", help="read runs that are not registered, as exploratory")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    text, code = analyze(args)
    if code == 2 and args.allow_unregistered:
        code = 0
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
