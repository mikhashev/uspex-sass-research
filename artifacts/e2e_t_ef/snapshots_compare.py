#!/usr/bin/env python3
"""Two snapshots made by `ci_steps.sh`, file for file.

Usage: snapshots_compare.py <out-dir before> <out-dir after> <snapshot> [<snapshot> ...]

A snapshot is <out-dir>/snap_<name>.txt, a line per built file: its sha256, its size, its path.
Prints per snapshot how many files each has, how many are the same bytes, which differ, and
which stand in one snapshot only. The exit code is 0 when every file of every snapshot is the
same, 1 otherwise.
"""

from __future__ import annotations

import sys
from pathlib import Path


def read(folder: Path, name: str) -> dict[str, tuple[str, int]]:
    out = {}
    for line in (folder / f"snap_{name}.txt").read_text().splitlines():
        digest, size, path = line.split(" ", 2)
        out[path] = (digest, int(size))
    return out


def compare(folder_before: Path, folder_after: Path, name: str) -> bool:
    """Print the comparison of one snapshot; say whether every file is the same."""
    a, b = read(folder_before, name), read(folder_after, name)
    same = sorted(p for p in a if p in b and a[p] == b[p])
    differs = sorted(p for p in a if p in b and a[p] != b[p])
    only_a = sorted(p for p in a if p not in b)
    only_b = sorted(p for p in b if p not in a)
    print(f"== snapshot {name}: {len(a)} files before, {len(b)} after; the same bytes: {len(same)}; "
          f"different: {len(differs)}; only before: {len(only_a)}; only after: {len(only_b)}")
    for p in differs:
        print(f"   different: {p}  {a[p][1]} bytes, sha256 {a[p][0][:16]} before; {b[p][1]} bytes, sha256 {b[p][0][:16]} after")
    for p in only_a:
        print(f"   only before: {p}")
    for p in only_b:
        print(f"   only after: {p}")
    return not (differs or only_a or only_b)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        raise SystemExit(__doc__)
    before, after, names = Path(argv[0]), Path(argv[1]), argv[2:]
    return 0 if all(compare(before, after, name) for name in names) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
