#!/usr/bin/env python3
"""The state of the GPU around each call of the harness: the SM and memory
clocks, the temperature, the power, the performance state and the reasons the
driver gives for throttling, read once before and once after the call, outside
every timed region. A reading is written next to the timing and decides
nothing: it never excludes, repeats or weighs one.

Two sources, one for a whole run, chosen before the run starts and written to
its summary. NVML, the library the driver ships, read through ctypes in about
15 us. And nvidia-smi, a process of about 40 ms, where the library does not
load or does not say what nvidia-smi says. sysfs is not a source: the open
kernel module has no hwmon for the card, and the proprietary one has the
temperature and the power there and not the clocks.

Usage from a script that runs the harness: require() once before anything
runs, sample() before and after each call, source() for the summary.
"""

from __future__ import annotations

import ctypes
import statistics
import subprocess
from datetime import datetime, timezone

QUERY = ("clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "pstate", "utilization.gpu", "clocks_throttle_reasons.active")
FIELDS = ("sm_clock_mhz", "mem_clock_mhz", "temp_c", "power_w", "pstate", "util_pct", "throttle_reasons")
TEXT_FIELDS = ("pstate", "throttle_reasons")
COMMAND = ["nvidia-smi", "--id=0", f"--query-gpu={','.join(QUERY)}", "--format=csv,noheader,nounits"]
LIBRARY = "libnvidia-ml.so.1"
# NVML's constants: what is asked for, its one status that is not an error, and its state for
# a card whose performance state it does not know.
CLOCK_SM, CLOCK_MEM, TEMPERATURE_GPU, NVML_SUCCESS, PSTATE_UNKNOWN = 1, 2, 0, 0, 32
# What two readings of one moment have to share for NVML to be trusted over nvidia-smi.
SAME = ("sm_clock_mhz", "mem_clock_mhz", "temp_c", "pstate")
POWER_TOLERANCE_W = 2.0

_source: str | None = None
_nvml: "_Nvml | None" = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _Nvml:
    """The calls of NVML this needs. Their names have changed between drivers, so each is
    looked up under its later and its earlier name."""

    def __init__(self, lib) -> None:
        def one(*names):
            for name in names:
                if hasattr(lib, name):
                    return getattr(lib, name)
            raise OSError(f"{LIBRARY} has none of {', '.join(names)}")

        c = ctypes
        self.init = one("nvmlInit_v2", "nvmlInit")
        self.handle_by_index = one("nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex")
        self.clock = one("nvmlDeviceGetClockInfo")
        self.temperature = one("nvmlDeviceGetTemperature")
        self.power = one("nvmlDeviceGetPowerUsage")
        self.pstate = one("nvmlDeviceGetPerformanceState", "nvmlDeviceGetPState_v2", "nvmlDeviceGetPState")
        self.utilization = one("nvmlDeviceGetUtilizationRates")
        self.reasons = one("nvmlDeviceGetThrottleReasons", "nvmlDeviceGetCurrentClocksThrottleReasons")
        self.error_string = one("nvmlErrorString")
        for f in (self.init, self.handle_by_index, self.clock, self.temperature, self.power, self.pstate, self.utilization, self.reasons):
            f.restype = c.c_int
        self.error_string.restype, self.error_string.argtypes = c.c_char_p, [c.c_int]
        self.handle_by_index.argtypes = [c.c_uint, c.POINTER(c.c_void_p)]
        self.clock.argtypes = self.temperature.argtypes = [c.c_void_p, c.c_int, c.POINTER(c.c_uint)]
        self.power.argtypes = [c.c_void_p, c.POINTER(c.c_uint)]
        self.pstate.argtypes = [c.c_void_p, c.POINTER(c.c_int)]
        self.reasons.argtypes = [c.c_void_p, c.POINTER(c.c_ulonglong)]

        class Utilization(ctypes.Structure):
            _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

        self.utilization.argtypes = [c.c_void_p, c.POINTER(Utilization)]
        self._utilization = Utilization
        self._check(self.init())
        self.device = c.c_void_p()
        self._check(self.handle_by_index(0, c.byref(self.device)))

    def _check(self, status: int) -> None:
        if status != NVML_SUCCESS:
            raise OSError(f"status {status}: {(self.error_string(status) or b'?').decode(errors='replace')}")

    def read(self) -> dict:
        c = ctypes
        sm, mem, temp, power, state, reasons = c.c_uint(), c.c_uint(), c.c_uint(), c.c_uint(), c.c_int(), c.c_ulonglong()
        util = self._utilization()
        dev = self.device
        for status in (self.clock(dev, CLOCK_SM, c.byref(sm)), self.clock(dev, CLOCK_MEM, c.byref(mem)),
                       self.temperature(dev, TEMPERATURE_GPU, c.byref(temp)), self.power(dev, c.byref(power)),
                       self.pstate(dev, c.byref(state)), self.utilization(dev, c.byref(util)),
                       self.reasons(dev, c.byref(reasons))):
            self._check(status)
        return {
            "sm_clock_mhz": sm.value, "mem_clock_mhz": mem.value, "temp_c": temp.value,
            "power_w": power.value / 1000,  # milliwatts
            "pstate": "unknown" if state.value == PSTATE_UNKNOWN else f"P{state.value}",
            "util_pct": util.gpu, "throttle_reasons": f"0x{reasons.value:016x}",
        }


def parse(stdout: str) -> dict:
    """The first GPU's line of nvidia-smi's query as a reading; what is not as it should
    be says so in `error`."""
    values = [v.strip() for v in stdout.splitlines()[0].split(",")] if stdout.strip() else []
    if len(values) != len(FIELDS):
        return {"error": f"expected {len(FIELDS)} values, got {values!r}"[:200]}
    reading = {}
    for name, value in zip(FIELDS, values):
        if name in TEXT_FIELDS:
            reading[name] = value
            continue
        try:
            reading[name] = int(value) if value.isdigit() else float(value)
        except ValueError:
            return {"error": f"{name} is not a number: {value!r}"}
    return reading


def _load_nvml() -> "_Nvml":
    return _Nvml(ctypes.CDLL(LIBRARY))


def _read_nvml() -> dict:
    """NVML, or what went wrong with it. The library is loaded once."""
    global _nvml
    try:
        if _nvml is None:
            _nvml = _load_nvml()
        return _nvml.read()
    except (OSError, AttributeError, ValueError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}


def _read_nvidia_smi(timeout: float) -> dict:
    try:
        res = subprocess.run(COMMAND, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}
    if res.returncode != 0:
        return {"error": (res.stderr.strip() or f"exit {res.returncode}")[:200]}
    return parse(res.stdout)


def _agree(a: dict, b: dict) -> bool:
    return all(a[k] == b[k] for k in SAME) and abs(a["power_w"] - b["power_w"]) <= POWER_TOLERANCE_W


def require(timeout: float = 10.0) -> dict:
    """Before a run on the GPU starts. Reads through nvidia-smi and through NVML, and takes
    one source for the whole run: NVML where the library loads and says what nvidia-smi
    says about the clocks, the temperature and the state, else nvidia-smi. A run that can
    read the GPU through neither does not start."""
    global _source, _nvml
    _source, _nvml = None, None
    tool, direct = _read_nvidia_smi(timeout), _read_nvml()
    if "error" in tool and "error" in direct:
        raise RuntimeError(f"the state of the GPU cannot be read: nvidia-smi: {tool['error']}; NVML: {direct['error']}")
    _source = "nvml" if "error" not in direct and ("error" in tool or _agree(direct, tool)) else "nvidia-smi"
    return {"source": _source, "reading": {"utc": _utc_now(), **(direct if _source == "nvml" else tool)},
            "nvml": direct.get("error", "agrees with nvidia-smi" if "error" not in tool else "nvidia-smi not read")}


def source() -> str | None:
    """The source of this run; none before require()."""
    return _source


def sample(timeout: float = 10.0) -> dict:
    """One reading of the first GPU by the source of this run, by nvidia-smi where none was
    chosen. What could not be read says so in `error`; nothing is raised, and the run keeps
    its source."""
    reading = _read_nvml() if _source == "nvml" else _read_nvidia_smi(timeout)
    return {"utc": _utc_now(), **reading}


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
    return (f"GPU after each call, read through {block.get('source', 'the source of the run')} and recorded, not weighed: "
            f"SM clock {a['sm_clock_mhz']['min']}-{a['sm_clock_mhz']['max']} MHz, "
            f"{a['temp_c']['min']}-{a['temp_c']['max']} degrees C, {a['power_w']['min']:.1f}-{a['power_w']['max']:.1f} W "
            f"(after {a['readings']['after']} of {a['calls']} calls); performance states "
            f"{', '.join(a['pstates_after'])}; throttle reasons {', '.join(a['throttle_reasons_after'])}.")
