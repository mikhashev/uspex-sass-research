#!/usr/bin/env python3
"""The engine's tokenizer read against the vocabulary of the model file itself.

Written for the first calls on a build whose host code had never run with these kernels: the
text the engine prints for the token ids it generated is decoded here from the vocabulary in
the GGUF metadata, and the prompt's question is encoded here with the byte-level BPE of the
same file (the merges it stores), without the engine. The pre-tokenization is the one of the
GPT-2 family for text of ASCII letters, spaces and punctuation; other text is refused.

Usage: tokenizer_check.py --model <file.gguf> --sanity <dir written by sanity.py> [--out <file>]
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
WANTED = ("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges")


def metadata(path: Path) -> dict:
    """The tokenizer entries of the metadata of a GGUF version 3 file."""
    out = {}

    def rd(f, fmt: str):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    def string(f) -> str:
        return f.read(rd(f, "<Q")).decode("utf-8", "replace")

    def value(f, kind: int):
        if kind == 8:
            return string(f)
        if kind == 9:
            element, n = rd(f, "<I"), rd(f, "<Q")
            if element == 8:
                return [string(f) for _ in range(n)]
            if element not in (4, 5):
                raise ValueError(f"{path.name}: an array of element type {element}")
            return [rd(f, "<I" if element == 4 else "<i") for _ in range(n)]
        return rd(f, SCALARS[kind])

    with open(path, "rb") as f:
        magic, version, _, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF" or version != 3:
            raise ValueError(f"{path.name}: not a GGUF version 3 file")
        for _ in range(n_kv):
            key = string(f)
            v = value(f, rd(f, "<I"))
            if key in WANTED:
                out[key] = v
    return out


def byte_alphabet() -> tuple[dict[int, str], dict[str, int]]:
    """GPT-2's byte-level alphabet: a printable Latin-1 byte is itself, any other byte is 256 + its rank among the others."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    encode = dict(zip(bs, (chr(c) for c in cs)))
    return encode, {c: b for b, c in encode.items()}


def bpe(piece: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    """Byte-level BPE: the pair of neighbours with the least rank is merged, until none is left to merge."""
    parts = list(piece)
    while len(parts) > 1:
        best = min({(parts[i], parts[i + 1]) for i in range(len(parts) - 1)}, key=lambda p: ranks.get(p, 1 << 60))
        if best not in ranks:
            break
        out, i = [], 0
        while i < len(parts):
            if i < len(parts) - 1 and (parts[i], parts[i + 1]) == best:
                out.append(parts[i] + parts[i + 1])
                i += 2
            else:
                out.append(parts[i])
                i += 1
        parts = out
    return parts


def encode(text: str, vocab: dict[str, int], ranks: dict[tuple[str, str], int], alphabet: dict[int, str]) -> list[int]:
    """ASCII letters, spaces and punctuation: a word with an optional leading space, a run of punctuation, a run of spaces."""
    if not re.fullmatch(r"[A-Za-z ?!.,;:'\-]+", text):
        raise ValueError(f"not text of ASCII letters, spaces and punctuation: {text!r}")
    ids = []
    for piece in re.findall(r" ?[A-Za-z]+| ?[^\sA-Za-z]+|\s+", text):
        ids += [vocab[p] for p in bpe("".join(alphabet[b] for b in piece.encode("utf-8")), ranks)]
    return ids


def decode(ids: list[int], tokens: list[str], decoder: dict[str, int]) -> str:
    return bytes(decoder[ch] for i in ids for ch in tokens[i]).decode("utf-8", "replace")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = [json.loads(line) for line in (args.sanity / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    row = next((r for r in rows if r["model"] == args.model.name), None)
    if row is None:
        raise ValueError(f"{args.model.name} has no call in {args.sanity.name}")
    meta = metadata(args.model)
    tokens, merges = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"]
    vocab = {t: i for i, t in enumerate(tokens)}
    ranks = {tuple(m.split(" ")): i for i, m in enumerate(merges) if m.count(" ") == 1}
    alphabet, decoder = byte_alphabet()
    question = json.loads((args.sanity / "summary.json").read_text(encoding="utf-8"))["setting"]["prompt"]
    generated = row["token_ids"]["Gen token IDs"][0]
    prompt = row["token_ids"]["Prompt token IDs"][0]
    text = decode(generated, tokens, decoder)
    encoded = encode(question, vocab, ranks, alphabet)
    inside = prompt[prompt.index(198) + 1:prompt.index(151645)]  # between the end of "user" and <|im_end|>
    lines = [f"{args.model.name}: tokenizer {meta['tokenizer.ggml.model']}, pre {meta.get('tokenizer.ggml.pre')}; {len(tokens)} tokens, {len(merges)} merges",
             f"the text the engine printed : {row['text']!r}",
             f"the generated ids decoded   : {text!r}",
             f"the question as the engine's prompt has it: {inside}",
             f"the question encoded here, without the engine: {encoded}",
             f"generated ids equal the printed text once decoded: {text == row['text'].rstrip(chr(10))}",
             f"the question's ids equal the ones encoded here: {inside == encoded}"]
    out = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(out, encoding="utf-8")
    print(out, end="")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--sanity", type=Path, required=True)
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
