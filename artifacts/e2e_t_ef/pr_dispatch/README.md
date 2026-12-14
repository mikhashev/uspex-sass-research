# Draft of the dispatch-rule PR to llm.asm

Not opened, not pushed anywhere outside this repository.

- `dispatch.diff`: the change, against upstream `80a76a9` (`git apply` from the root of an llm.asm checkout).
- `COMMIT_MESSAGE.txt`: the commit message.
- `PR_BODY.md`: the PR description. The two repository checks at its end are still to be run and their output pasted.

What was checked when the draft was made:
- `gpu_model.asm` assembles with `nasm -Werror -f elf64` with and without `-DSASS_SM120`, `SSE2=0` and `1`.
- With `-DSASS_SM120` the object is byte-identical before and after the change; without it the objects differ.
- Between `f7b06d2`, where the end-to-end check measured the rule, and `80a76a9`, `gpu_model.asm` changed only inside `SASS_SM120` blocks.
