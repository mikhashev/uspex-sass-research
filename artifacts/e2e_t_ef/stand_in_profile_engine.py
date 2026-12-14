#!/usr/bin/env python3
"""A stand-in for the profiling build of the engine, for dry-runs of `profile_decode.py`. Nothing here touches a GPU.

It prints what the engine prints, through the stand-in of the end-to-end check, and writes what the profiling
build writes: to descriptor 3 the records of the QMDs (the offset of the kernel in the pack, a word, the
timestamp of the GPU), a few chains of a prefill and then one chain per decode step; to descriptor 4 the time
the host took to select a token, eight bytes a step. The offsets are those of a kernel pack the test makes
(`test_profile_decode.py`): the kernels of KERNELS in that order, each of its size, from the start of the pack.

A decode step takes, in nanoseconds: embedding 500, then per layer RMSNorm 1000, Q, K and V 2000, RoPE 500,
attention 800, RMSNorm 1000, Gate and Up 3000, SwiGLU 700, Down 2500; then RMSNorm 1000, LM head 4000, argmax
600. FAKE_LAYERS sets the layers (2), FAKE_PREFILL_CHAINS the chains of the prefill (2). With
FAKE_TRACE_BROKEN set, the stamps of one chain go backwards, as a trace that cannot be read. A call
with `--kv-fp16` on its command line takes 400 ns, not 800, for attention: the engine's option made visible.

Usage: a wrapper per engine, `FAKE_ARM=A exec python3 stand_in_profile_engine.py "$@"`, given to the driver
in place of the engine's binary, with a kernel pack next to it.
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stand_in_engine  # noqa: E402

KERNELS = [("k_embed_q6_k", 0x100), ("k_rmsnorm", 0x100), ("k_matvec_q4_k_q8_1_4w", 0x100), ("k_rope", 0x100), ("k_gqa", 0x100),
           ("k_matvec_q4_k_q8_1", 0x100), ("k_swiglu", 0x100), ("k_embed_batch_q6_k", 0x100), ("k_gemm_hmma", 0x100),
           ("k_matvec_q6_k", 0x100), ("k_argmax", 0x100)]
STEP = [("k_embed_q6_k", 500), ("k_rmsnorm", 1000), ("k_matvec_q4_k_q8_1_4w", 2000), ("k_rope", 500), ("k_gqa", 800),
        ("k_rmsnorm", 1000), ("k_matvec_q4_k_q8_1", 3000), ("k_swiglu", 700), ("k_matvec_q4_k_q8_1_4w", 2500)]
END = [("k_rmsnorm", 1000), ("k_matvec_q6_k", 4000), ("k_argmax", 600)]


def offsets() -> dict[str, int]:
    out, at = {}, 0
    for name, size in KERNELS:
        out[name] = at
        at += size
    return out


def by_offset() -> dict[int, str]:
    """The same the other way round: the offset of a kernel to its name, as `profile_decode.kernel_names` gives the names of a pack."""
    return {offset: name for name, offset in offsets().items()}


def pack_source() -> str:
    return "\n".join(["section .rodata"] + [f"global {name}\n{name}: times {size} db 0" for name, size in KERNELS]) + "\n"


def trace(layers: int, steps: int, prefill: int, broken: bool, cache_half: bool = False) -> bytes:
    offsets_, out, stamp = offsets(), bytearray(), 10_000_000
    step = [part if part[0] != "k_gqa" or not cache_half else ("k_gqa", 400) for part in STEP]
    chains = [[("k_embed_batch_q6_k", 9000), ("k_gemm_hmma", 20000), ("k_gemm_hmma", 20000), ("k_rmsnorm", 1000)]] * prefill
    chains += [(step[:1] + step[1:] * layers + END) for _ in range(steps)]
    for number, chain in enumerate(chains):
        for position, (name, took) in enumerate(chain):
            stamp += took
            use = stamp - 2 * took if broken and number == prefill + 5 and position == 3 else stamp
            out += struct.pack("<IIQ", offsets_[name], 0, use)
    return bytes(out)


def main(argv: list[str]) -> int:
    code = stand_in_engine.main(argv)
    try:
        os.write(3, trace(int(os.environ.get("FAKE_LAYERS", "2")), int(argv[argv.index("-n") + 1]) if "-n" in argv else 64,
                          int(os.environ.get("FAKE_PREFILL_CHAINS", "2")), bool(os.environ.get("FAKE_TRACE_BROKEN")), "--kv-fp16" in argv))
        os.write(4, struct.pack("<Q", 2500) * 8)
    except OSError:
        pass                                     # the descriptors are not open: a dry-run that reads nothing
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
