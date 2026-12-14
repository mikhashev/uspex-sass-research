#!/usr/bin/env python3
"""The state of the GPU around each call of the harness: the SM and memory
clocks, the temperature, the power, the performance state and the reasons the
driver gives for throttling, read once before and once after the call, outside
every timed region. A reading is written next to the timing and decides
nothing: it never excludes, repeats or weighs one.

The driver is asked through nvidia-smi. sysfs would be the quieter source, but
the open kernel module has no hwmon for the card, and the proprietary one has
the temperature and the power there and not the clocks. A reading takes about
40 ms, two per call.
"""

from __future__ import annotations

import statistics
import subprocess
from datetime import datetime, timezone

QUERY = ("clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "pstate", "utilization.gpu", "clocks_throttle_reasons.active")
FIELDS = ("sm_clock_mhz", "mem_clock_mhz", "temp_c", "power_w", "pstate", "util_pct", "throttle_reasons")
TEXT_FIELDS = ("pstate", "throttle_reasons")
COMMAND = ["nvidia-smi", "--id=0", f"--query-gpu={','.join(QUERY)}", "--format=csv,noheader,nounits"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse(stdout: str) -> dict:
    """The first GPU's line of the query as a reading; what is not as it should be says so."""
    utc = _utc_now()
    values = [v.strip() for v in stdout.splitlines()[0].split(",")] if stdout.strip() else []
    if len(values) != len(FIELDS):
        return {"utc": utc, "error": f"expected {len(FIELDS)} values, got {values!r}"[:200]}
    reading = {"utc": utc}
    for name, value in zip(FIELDS, values):
        if name in TEXT_FIELDS:
            reading[name] = value
            continue
        try:
            reading[name] = int(value) if value.isdigit() else float(value)
        except ValueError:
            return {"utc": utc, "error": f"{name} is not a number: {value!r}"}
    return reading


def sample(timeout: float = 10.0) -> dict:
    """One reading of the first GPU. What could not be read says so in `error`; nothing is raised."""
    try:
        res = subprocess.run(COMMAND, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"utc": _utc_now(), "error": f"{type(exc).__name__}: {exc}"[:200]}
    if res.returncode != 0:
        return {"utc": _utc_now(), "error": (res.stderr.strip() or f"exit {res.returncode}")[:200]}
    return parse(res.stdout)


def require() -> dict:
    """A reading before a run on the GPU starts: one that cannot record the state of the GPU
    does not run."""
    reading = sample()
    if "error" in reading:
        raise RuntimeError(f"the state of the GPU cannot be read through nvidia-smi: {reading['error']}")
    return reading


def summarize(pairs: list[dict]) -> dict | None:
    """What the readings of a run show at a glance: how many, and the range of the state after
    each call. Described, not used."""
    if not pairs:
        return None
    after = [p["after"] for p in pairs if p and "error" not in p["after"]]
    out = {"calls": len(pairs), "readings": {"before": sum(1 for p in pairs if p and "error" not in p["before"]), "after": len(after)}}
    for name in ("sm_clock_mhz", "temp_c", "power_w"):
        values = [a[name] for a in after]
        if values:
            out[name] = {"min": min(values), "median": statistics.median(values), "max": max(values)}
    out["pstates_after"] = sorted({a["pstate"] for a in after})
    out["throttle_reasons_after"] = sorted({a["throttle_reasons"] for a in after})
    return out


def all_readings(rows: list[dict]) -> list[dict]:
    """The readings around the harness calls behind a stage's rows."""
    return [r["telemetry"] for r in rows if r.get("telemetry")]


def describe(block: dict | None) -> str:
    """One line for a report: the state of the GPU after the calls of a run."""
    if not block or not block.get("all") or "sm_clock_mhz" not in block["all"]:
        return "GPU state: not read in this run" if block else "GPU state: not read in this mode"
    a = block["all"]
    return (f"GPU after each call, recorded and not weighed: SM clock {a['sm_clock_mhz']['min']}-{a['sm_clock_mhz']['max']} MHz, "
            f"{a['temp_c']['min']}-{a['temp_c']['max']} degrees C, {a['power_w']['min']:.1f}-{a['power_w']['max']:.1f} W "
            f"(after {a['readings']['after']} of {a['calls']} calls); performance states "
            f"{', '.join(a['pstates_after'])}; throttle reasons {', '.join(a['throttle_reasons_after'])}.")
