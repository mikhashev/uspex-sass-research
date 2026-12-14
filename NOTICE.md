# Third-party notices

## llm.asm

Parts of this repository are derived from, or are built from, `llm.asm`
(https://github.com/alesha-pro/llm.asm), used under the MIT License below:

- `harness/`: the benchmark includes llm.asm's kernel sources and shared modules at build time
  (`LLM_ASM_DIR`), and `harness/kernels_q81_set.asm` copies llm.asm instruction macros;
- `search/emitter.py` and the candidate kernels it emits (`*.asm` under `artifacts/`) are rewritten
  forms of llm.asm's Q4_K x Q8_1 decode kernels;
- `artifacts/` holds kernel images built from llm.asm (among the `*.bin` files), disassembly and
  listings of them (`*.dis`, `*.txt`), and diffs and patches against llm.asm (`*.diff`, `*.patch`).

---

MIT License

Copyright (c) 2026 Alexey Fateev (alesha-pro)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
