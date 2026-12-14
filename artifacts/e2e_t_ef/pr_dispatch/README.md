# Draft of the dispatch-rule PR to llm.asm

Not opened, not pushed anywhere outside this repository.

- `dispatch.diff`: the change, against upstream `80a76a9` (`git apply` from the root of an llm.asm checkout).
- `COMMIT_MESSAGE.txt`: the commit message.
- `PR_BODY.md`: the PR description. The two repository checks at its end are still to be run and their output pasted.

What was checked when the draft was made:
- `gpu_model.asm` assembles with `nasm -Werror -f elf64` with and without `-DSASS_SM120`, `SSE2=0` and `1`.
- With `-DSASS_SM120` the object is byte-identical before and after the change; without it the objects differ.
- Between `f7b06d2`, where the end-to-end check measured the rule, and `80a76a9`, `gpu_model.asm` changed only inside `SASS_SM120` blocks.

Upstream conventions this draft follows (read from the upstream history and PRs on 2026-12-15):
- PRs come from forks and are squash-merged by the repository owner; titles like `perf(sm120): ...`.
- The PR template: Summary, the four Policy Check boxes, and Verification with exact commands and hardware.
- Speed claims name the GPU, driver and model SHA256, the pairing of runs, medians, and end with "No other hardware or model speed claim".
- `Co-Authored-By: Claude ...` trailers and the "Generated with Claude Code" footer appear in merged upstream work.

Opened 2026-12-15 as alesha-pro/llm.asm#349 from the fork's branch `dense-q4k-dispatch-k-rule` at `e0f706d` (base `80a76a9`). The files here are the opened version. Against the diff the CI-style checks ran on, the final commit changes only comments and `ENGINEERING.md` (naming SM89, which takes the same path); `gpu_model.o` reassembles byte-identical.

Revised 2026-12-15 after an outside review (the rule reached GPUs never measured): the rule is now opt-in, `-DQ4K_DISPATCH_BY_K`, head `ae8b4d6`. Without the define `gpu_model.o` is byte-identical to `80a76a9` in all four flavours; with it, byte-identical to the object of the first revision, on which the CI-style checks ran. The raw 90-cell grid was posted as a PR comment (`PR_GRID_COMMENT.md`).
