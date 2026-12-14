# End-to-end check of the candidate in the engine

The drivers are `shakedown.py` (one engine against itself on the engine's own bench),
`sanity.py` (one engine, once per model, on a fixed prompt or on the synthesized prompt of the
bench), `pair_bitwise.py` (the pair mode of
the harness on two kernel packs) and `crossover_t_ef.py` (the choice between the two kernels on
the grid of Stage B, once more with the kernels of the candidate); the readers of records and of
the engine are `crossover_report.py`, `plain_launches.py`, `register_scan.py`, `graft.py`,
`kernel_listing.py`, `tokenizer_check.py`, `sanity_compare.py` and `shakedown_report.py`; of
two builds of the harness, `compare_objects.py`; and `three_arms.py` is the driver of the main
run; each is described in its section. `stand_in_engine.py` is a stand-in for the engine that
prints on the streams the engine prints on, for dry-runs; `test_three_arms.py` and
`test_e2e_analyze.py` hold the reader of the driver, its criteria and the analysis to the real
records of step 0 and to dry-runs. `profile_decode.py` drives the decode profile on a profiling
build of the engine (made once; its section is the last one), `stand_in_profile_engine.py` is
its stand-in and `test_profile_decode.py` holds it to the record format of the engine and to
dry-runs; `profile_bandwidth.py` reads from the profile what each kernel is bound by, and
`profile_compare.py` sets two arms of a profile side by side, by time and by the tokens
generated. `ci_steps.sh` runs, in a worktree of a clone of the engine's repository, the steps of
that repository's CI that this host can run and hashes every built file; `snapshots_compare.py`
sets two such runs against each other.
The main run (`main_run/`) is the registered end-to-end check, completed; the rest is not registered.

**Step 0, made on the word for it**: the nine parity calls of arms B, C and D against the ids of
arm A (the section on `sanity_arm_a/`), and the pair mode of the harness on the two kernel packs
(its own section). Every strict pair holds. The four-warp and the one-warp kernel are not the
same bits on most of the twelve shapes, so the rule of Stage B does change what the engine
computes: on most of the shapes it touches a part of the output words comes out different, by
up to 3.1e-5 in absolute value.

**The main run, first start** (`main_run_first_start/`, its section): stopped by the driver at
the parity calls of the first model, before any timed call, on a defect of the driver's reader.
Fixed and held by tests; made again, and completed (`main_run/`, its section).

## The stock engine does not run on this host

### Default build: `shakedown_tg128/`, `shakedown_tg512/`

`shakedown.py` on the stock engine of a clean checkout of the engine at its head, built with
`make` (the default: host code with AVX2 and FMA), three models in Q4_K_M, one warm-up call and
ten runs on each, at `--bench-tg 128` and at `--bench-tg 512`.

Measured: every one of the 66 calls ended with return code -4, the process killed by signal 4,
illegal instruction, 0.74 to 1.36 s after the start of the call; each call wrote the two banner
lines to stderr and nothing else. There is no perf block and no timing of any kind in these two
folders.

Measured, by the engine's own scan of the binary (`scripts/check_isa.py --profile avx1`,
`default_build/isa_default_build_avx1.txt`): 83 instruction forms beyond AVX1, of which 13 are
AVX2 forms and 70 are in the class "FMA/F16C/AVX2/BMI or later". Measured, from `lscpu`
(`default_build/cpu.txt`): the host CPU is an Ivy Bridge part with AVX and F16C and without
AVX2 and FMA. The instruction that faulted was not traced, so which of these forms it was is
not known.

### The same source built for the SSE2 baseline: `default_build/`

Built from the same clean checkout with `make -C kernels/sm86/dense BUILD=build/sse2 SSE2=1`.

Measured: the kernel pack `kernels_sm86.o` has one sha256 in both builds; the host objects
`gpu_model.o`, `main.o`, `sampling.o` and `gguf_loader.o` differ, `nvrm.o` and
`tokenizer_gguf.o` do not (`default_build/builds_sha256.txt`). The scan against the SSE2 profile
finds 9509 instructions and none beyond SSE2 (`default_build/isa_sse2_build_sse2.txt`).

This build was started by hand on the smallest model, every call bounded by a timeout:

| Call | What happened |
|---|---|
| `--bench-pp 512 --bench-tg 128` | model loaded ("baked 271-QMD chained GPU graph"), then no further output until the process was killed after about two minutes; one core at 100 %, the GPU at 0 % utilization in the samples taken during the wait |
| `--pp-serial --bench-pp 2 --bench-tg 8` | the same, killed at 45 s |
| the same with `--kv-fp16` | the same, killed at 30 s |
| the same with `--kv-fp32` | the same, killed at 30 s |
| `make test-hello` (the engine's proof of life: one 256-thread kernel, its semaphore release, a copy engine round trip) | passes (`default_build/test_hello_sse2.log`) |

The stderr of each call is in `default_build/sse2_call_*.stderr`. GPU and driver:
`default_build/gpu.txt`. The engine's own readme names RTX 3090, 3080 Ti, A40 and RTX A6000 as
the GPUs and drivers 610.x and 595.x as the drivers it was run on.

So on this host the launch path of the engine works and the model graph does not complete,
with either prefill path and with each of the three KV cache formats. Which launch of the graph stops, and why, is the next section.

## Why the engine hangs on this host: `hang/`

Measured, in the kernel log during the four calls above (`hang/xid.txt`, the journal prefix
removed, times in UTC): each call produced Xid 13 on the engine's compute channel
(`Class 0000c7c0`, `name=asm-llm-gpu`): "Graphics SM Warp Exception: Out Of Range Register",
with "Multiple Warp Errors" on the same SM. The batched prefill produced 28 such reports in
its first second, each of the one-token calls four. After that the channel was stopped and the
host went on waiting for a flag the GPU never wrote.

Measured earlier the same day on this GPU with the harness, outside this stage (the files are
not in this repository): with a register count of 48 in the launch a kernel that writes or
reads R45 runs, and the same kernel with R46 or with R47 stops after its first line with the
same Xid 13; with a register count of 56 the same kernels run. On this host the last two
registers below the count are not usable.

Read from the engine (`register_scan.py`, `hang/register_scan.txt`, with the engine's own
decoder): the first launch of the decode graph is the embedding kernel, and with Q6_K
embeddings, as these three files have, it is `k_embed_q6_k` with a register count of 32. It
writes R30 at its sixteenth instruction. The batched prefill begins with `k_embed_batch_q6_k`,
the same. Two more kernels of the pack touch a register below their count by less than two:
`k_gemm_q4_k_hmma_sm86` (R127 with a count of 128) and `k_qk_norm_rope_kv_batch_bias` (R39
with 40). Every other kernel of the decode path is inside: the two plain Q4_K matvecs reach
R43 under 48, the Q6_K ones R43 and R45.

Tested on the word of the owner of the node (`hang/start.txt`, `hang/starts_kernel_log.txt`):
two starts, each the one-token call on the smallest model, the kernel log followed from before
the start.

- The SSE2 build as it was, under the debugger: the host in `gpu_wait_u64`, at the compare of
  its spin loop, in all five readings a second apart, in no syscall. 13 Xid lines, as before,
  on four SMs (the embedding of this model is four blocks of 256 threads), and nothing after
  them.
- The same source with the register count of the two Q6_K embedding kernels at 34 (branch
  `dense-q4k-embed-count-34`, commit 7bf08c0, two lines of the host code; the kernel pack the
  same bytes as stock): no Xid line, and the engine printed its perf block and exited normally:
  "Prefill: 2 tok in 3.85 ms", "Decode: 1 tok in 2.12 ms". One call; not a timing.
- A third start, the same build with a normal prefill of 512 tokens (`--bench-pp 512
  --bench-tg 8`, no `--pp-serial`; `hang/start.txt`, third block of
  `hang/starts_kernel_log.txt`): no Xid line, the same 24 driver lines as the second start, the
  perf block and a normal exit: "Prefill: 512 tok in 30.17 ms", "Decode: 8 tok in 20.78 ms".
  One call; not a timing. So the batched GEMM `k_gemm_q4_k_hmma_sm86`, which touches R127 under
  a count of 128, ran on this host without the exception. The kernel at a count of 40,
  `k_qk_norm_rope_kv_batch_bias`, is not launched for these files (the host code takes it for a
  model with a bias; read, not measured).

Measured, then: on this host the engine stopped at its first launch, the embedding kernel,
which writes R30 under a register count of 32, and it passes once that count is 34, in the
token-by-token prefill and in a batched prefill of 512 tokens. So "the two registers below the
count are not usable" is not a rule for every count on this host: it was seen at 32 (here) and
at 48 (the morning's experiment on the harness), and not at 128. Not known: why it holds at 32
and 48; whether it holds at 40, 56 and the other counts. A count of 34 belongs to every arm of
a comparison alike. What the engine computes on this host is the next section but one.

## The candidate in the engine as text: `graft.py`

`graft.py write` puts the bodies of the two kernels of the candidate file into the engine's
kernel file, keeping the comment blocks, and adds the one definition the candidate's kernels
use and the engine lacks (`S_LDG_HINT`). Done on a second checkout of the engine on its own
branch: the first graft stood on the same commit as the stock checkout, and the branch now
carries the graft on the host change of the arms (the next section); `~/llm.asm` is not
touched. Measured with `graft.py check` on
built objects: the two kernels in the engine's `kernels_sm86.o` are the same bytes as in a
harness object built from the candidate file, 3328 and 3584 bytes. The stock kernels are 2560
and 2816 bytes, and the same check says different for them.

Measured: the engine's gate `make verify-sass` fails on that checkout with "unknown encoding"
for the loads with the eviction hints. The gate's table for SM86 (`tools/sass-toolchain/isa.py`)
knows the plain `LDG.E` forms only. With four forms added to it, as an experiment on that
checkout and not a proposal, the gate passes: errors 0, warnings 1357, notes 776, against 1348
and 768 on stock. On the dense kernel pack alone (`sass.py verify --json`): 509 warnings and
332 notes against 500 and 324, all of the difference on the two kernels. Warnings: on each
kernel `scoreboard-WAW` 1 -> 2 and `scoreboard-WAR` 3 -> 6 and 2 -> 5; and one `scoreboard-RAW`
on the one-warp kernel, which stock does not have. Notes: `register-bank` 4 -> 8 on each.

Read, with the engine's decoder, where that finding is: in the loop of the candidate's one-warp
kernel the loads of two of the four rounds write R14 on barrier 2 (`@P1 LDG.E.EF.64 R14`,
instructions 39 and 101 of the kernel as the decoder counts them), and the tail after the loop
writes R14 with the `add_res` flag from the constant buffer and reads it two instructions
later. The gate does not track predicates: it takes every `@P1` load as issued. In each of the
four rounds the loop predicate is written once (instructions 38, 69, 100, 135) and not again
before the exit of the round (67, 98, 129, 164), which is under `@!P1`; so a round that is left
issued none of its own loads, and the loads of the rounds before it were waited on inside the
round that consumed them. So no path leaves the loop with a load into R14 in flight: the
finding is a false positive of the gate on this kernel. An earlier reading of mine, that exit
paths with the load in flight exist, was wrong in the same way as the gate.

So the candidate in the engine needs, besides the two kernels, four entries in the gate's
table, which is outside `dense/`; and the candidate's one-warp kernel raises one scoreboard
finding of the gate that stock does not, a false positive on a path that cannot be taken.

Measured once more, each of the three kernel sets the search rendered put into the same
kernel pack by the same `graft.py write`, and the gate run from a copy of the toolchain whose
table holds every load form the three use (`graft/isa_experiment_all_forms.patch`;
`graft/verify_json_t_ref.jsonl`, `verify_json_t_star.jsonl`, `verify_json_candidate.jsonl`):

| kernels in the pack | slots | warnings | notes | the one-warp kernel | the four-warp kernel |
|---|---|---|---|---|---|
| stock, as shipped | 16048 | 500 | 324 | 1 `scoreboard-WAW`, 3 `scoreboard-WAR` | 1, 2 |
| T_ref, the stock genome as the search renders it | 16048 | 503 | 324 | 2, 3, 1 `scoreboard-RAW` | 2, 2 |
| T* | 16144 | 509 | 332 | 2, 6, 1 `scoreboard-RAW` | 2, 5 |
| the candidate | 16144 | 509 | 332 | 2, 6, 1 `scoreboard-RAW` | 2, 5 |

(in each cell: `scoreboard-WAW`, then `scoreboard-WAR`, then `scoreboard-RAW`; `register-bank`
notes 4, 4, 8, 8 on each kernel.) So the `scoreboard-RAW` is not the candidate's: the search's
rendering of the stock genome raises it too, and T* with it, with the same instructions. The
one-warp kernel of each is listed in `graft/loop_*.txt` (`kernel_listing.py`; the listings of
T* and of the candidate were made with the table of the patch above). T_ref: the loop predicate
is written at instructions 42, 77 and 112; the guarded load into R14 on barrier 2 is
instruction 43; the exit at 71 is under `@!P1` and so is reached only when that load was not
issued; barrier 2 is waited at 82, before the exit at 106; the tail writes R14 at 128 and reads
it at 130, which is the gate's finding. T* and the candidate have the same one-warp kernel
once their loads are written alike: they differ in the encodings of the loads only (here the
predicate is written at 38, 69, 100, 135, 166; the loads into R14 are at 39 and 101, waited at
74 and 140; the exits are at 67, 98, 129, 164; the tail writes R14 at 182 and reads it at 184).
So it is one false positive in all three. The kernel as shipped differs in one allocation: the
guarded loads of its loop go to R24, R28, R16 and R20, and its loads of R30 and R32 carry no
predicate; no load of the loop touches R14, which is an address before the loop and the flag
after it. It raises nothing.

## The arms as checkouts: `arms/`

Four worktrees of the clone of the engine, each built with
`make -C 00-engine/kernels/sm86/dense BUILD=build/sse2 SSE2=1`. `arms/builds.txt` holds the
branches, the commits, the sizes and the hashes of the binaries and of their kernel packs, and
the engine's scan for instructions beyond SSE2 (none in the four). Arm A has run on the GPU in
the call told in the section on the hang, the three calls of the next section and the shakedown;
arms B, C and D in the three parity calls each of the next section and in nothing else. No arm
has run in the main run.

All four carry the same host change, the register count 34 at the two Q6_K embedding kernels
(`arms/count_34.diff`), so that each differs from arm A in one thing:

- **Arm A, stock**: the engine as shipped, with that host change. Its kernel pack is the stock
  pack by bytes.
- **Arm B, the kernels of the candidate**: arm A with the two plain Q4_K matvecs replaced
  (`graft.py write`). The branch holds a second commit with the gate's table entries for the
  loads of the candidate; it serves `make verify-sass` only and is not in the binary. The two
  kernels of the built pack equal the candidate's by bytes (`graft.py check`: 3328 and 3584
  bytes).
- **Arm C, the rule of Stage B**: arm A with the `Q4_K` branch of `bake_decode_matvec` taking the
  four-warp kernel where the rule of Stage B does, `K >= 4096 and M >= 1536` in place of
  `M <= 5120` (`arms/dispatch_stage_b.diff`); Q6_K and Q8_0 keep the choice of the engine. The
  kernel pack is the stock pack by bytes.
- **Arm D, both**: arm B with the dispatcher of arm C
  (`arms/dispatch_stage_b_on_t_ef.diff`). The kernel pack is arm B's by bytes.

The plan named three arms, A, B and C. Arm D was built after the shakedown, without the GPU,
because the claims registry describes arm C as the kernels of the candidate under the rule of
Stage B, and with A, B and C as above that combination is not measured. The main run takes the
four: the question was put with three and four as the answers, and the answer was four.

What the arms should differ by in the plain Q4_K launches of a decode token is in the table of
sums below: on stock kernels the rule of Stage B against the rule of the engine, and on the
kernels of the candidate the same against the same. Those are sums of standalone launches, not
decode time.

**The driver of the main run is a draft.** `three_arms.py` takes three or four binaries and,
per model, makes one call of every engine outside the bench on the synthesized prompt of the
bench (`--bench-pp`, `--tokens`, `--seed`) or on a fixed prompt (`--parity-prompt`); the token
sequences go against the stock engine's under the criteria written below, and a strict pair that
does not hold stops the run. Then one warm-up call of the stock engine, and blocks of one call
per engine, each a run of the engine's bench with `--bench-pp 512 --bench-tg 512`. The order
inside a block turns through orders in which every engine stands once in each place and every
pair of neighbours occurs as often as every other, since one call heats the card for the next:
all six permutations with three engines, ABDC, BCAD, CDBA, DACB with four (a Williams square;
the driver checks the balance). The summary holds per engine the median, the least and the
greatest of prefill and of decode time and, block by block, the difference of each other engine
against the stock engine in percent of the stock engine; every call is in `calls.jsonl`.
The run stops, with the exit code 3 and the reason in `summary.json`, on a call that exits with
anything but 0, prints no perf block or does not end in time, on a strict pair that does not
hold, and on a line with Xid in the kernel log; the log is kept in `kernel_log.txt` without the
journal's prefix, and no call is dropped for its value. With `--require-clean` the run is
refused, before its folder exists, unless the tree is clean, the registration of the end-to-end
check reads FROZEN at the commit, the checkout of every engine is clean, and the sha256 of every
engine's binary, and of the kernel pack next to it, begins as the table of the registration
says (a build of another hash is not the registration). The models run smallest first, in
whatever order they are named.
It is dry-run on `stand_in_engine.py`, which prints on the streams the engine prints on, with
three and with four; and in a copy of the
repository with the registration set to FROZEN by hand: `--require-clean` accepts four engines
that stand in the registration's table and refuses a dirty tree, a dirty checkout of an engine,
a registration that is not FROZEN, a registration without the table, and two engines given in
each other's place, each before the folder exists. The records of a complete dry-run and of a
stopped one were read by the analysis script of the registration's draft (`e2e_analyze.py`)
without a change: a report and the exit code 0 for the first, the exit code 2 and the reasons
for the second. The reader of the token ids and the criteria are held by `test_three_arms.py`
to the real records of step 0. The design is fixed by the registration; the first start of the
run, and the defect it found, are in the next section.

**The dispatcher change on the current main of the engine's repository, without the GPU.** Two
records in `arms/`. `dispatch_pr_build_checks.txt`: the main of the engine's repository had moved
nineteen commits past the commit the registered check was made at; for the SM86 dense engine every
object is the same bytes at both commits, so the measurement holds for a change based on the newer
one; the change built there, in the form the registered check ran, and what it reaches.
`dispatch_pr_ci_checks.txt`: the exact diff of the draft of the pull request (the new rule under
`%ifdef SASS_SM120`, the old one kept for SM120), applied uncommitted in a worktree from clean at
the main of the engine's repository and put against the same main without it, in the steps of that
repository's CI that this host can run. The two checks the draft asks for pass
(`verify-static verify-sass`, errors 0, the summary of main; the tests of the SASS toolchain, 61 OK),
the whole SM120 target is the same 75 files as main, binaries and objects alike, as are the SM70
target, the 64 files of bare metal with the M3 engine blob, and everything of the default target
but `gpu_model.o` and the two binaries linked from it, `asm-llm-gpu` and the `asm-llm-gpu-os` of
the legacy boot ISO, with the same sizes as on main; in `gpu_model.o` only `bake_decode_matvec`
differs, 94 instructions before and 96 after. One thing the record adds to the draft's text: built
without `SASS_SM120`, the new rule is also in the `nvidia-ad10x` target (SM89), which is built from
the same file, and the Linux binary detects Ada at run time; there the rule was not measured. The
first record said the one-warp kernel served four rows; it serves one: a block of 128 threads takes
four rows, one per warp, and the record is corrected. After the pull request was opened its
reviewer asked that cards not measured keep the previous choice, and the pull request took the
rule behind a define off by default, `-DQ4K_DISPATCH_BY_K`: its head was checked the same way,
without the define every built file is the same bytes as main, with it the dispatcher's object is
the one checked before. `arms/dispatch_pr_opt_in.diff` is the proposal that preceded it, under
another name of the define; `arms/dispatch_pr_grid_table.md` the grid of the two kernels as a
table, of which the comment on the pull request has every cell the same.

**The four-timestep attention loop of the SM120 build on SM86, without the GPU.** After the
reading of the profile and its second measurement (the last two sections) the next candidate is
the attention kernel. The engine's source has, under `SASS_SM120`, a loop that keeps four
positions' K and V loads in flight a warp in the FP16-cache kernels; with it come the split of
the KV range over CTAs and the fused Q8_1 output, and all three take the host side of the SM120
build. In a fifth worktree of the clone (branch `dense-q4k-att-unroll4`, `809d3da`, on the
commit of arm C) the loop is brought to the SM86 build behind `ATT_FOUR_STEPS`
(`arms/att_four_steps.diff`: 33 lines added and 6 removed in `kernels_sm86.asm` and
`gpu_model.asm`): the loop as it is, one CTA a head as before, without the split and without the
fused output, and the host giving 96 registers to the FP16-cache kernels only. Checked without
the GPU:

- Without the define every object built is the untouched tree's by bytes, for SM86
  (`kernels_sm86.o` `8e954896c39cdac3`, the pack of the registration; `gpu_model.o`
  `dc9f6457be0e7cb4`) and for SM120 (`46a5e754729b144d` and `90506a279c48cc40`).
- With it, of the 62 kernels of the pack only the two FP16-cache kernels differ: 7423 to 9983
  and 7679 to 10239 bytes. The FP32-cache kernels are the same bytes.
- The engine's verifier against nvdisasm (`tools/sass-toolchain/sass.py verify --arch SM86`): 0
  errors over 16368 instructions, the warnings of the two kernels the same four as before, 12
  notes more in each. `make verify-static`, the dense `verify-sse2` (9514 instructions, none
  beyond SSE2) and `make test-audit` (22 tests) pass with the define.
- The highest register a live line of the loop names is R91 against the 96 given; the
  FP32-cache kernels stay at R45 against 48.

Not checked without the GPU: that the loop computes the same thing on SM86, whose latencies its
control codes were not written for, and what it gains. That is the next measurement, on the word
for it: the profiling build with the define (`2900de6adf9e5b17`, pack `c1fa2156e76ae79b`)
against the profiling build of arm C (`22a0f2342ac0776d`), both with `--kv-fp16`, two calls
each on every file with the order turned between the rounds, read with `profile_compare.py`:
the tokens, and the time of the attention per position. With 96 registers a CTA takes a whole
SM, so on the 4B file its 32 CTAs run as 28 and 4.

## The main run, first start: `main_run_first_start/`

Made on the word for it at 16:37:38Z, with the registration FROZEN at `5e8c9b8` (the commit
recorded as `git_head`, the tree clean) and the four engines equal to the table of the
registration. **Stopped by the driver after eleven seconds, before any timed call.**

What ran: the four parity calls of the first model, Qwen3-0.6B-Q4_K_M, in the order A, B, C, D
(`-m <model> --gpu 0 --bench-pp 512 --tokens --seed 42 -n 128`); all exited 0, 1.5 to 1.8 s of
wall time each. The driver had read no token id from any of the four and stopped by its own rule,
with the exit code 3 and the reason in `summary.json`. No warm-up call, no block, no time was
measured. The kernel log of the window holds 96 lines, none with Xid.

The cause was in the driver. For a call with `--tokens` the engine prints the ids on stderr,
each list under its header (`Prompt token IDs: ...`, then `Gen token IDs: ...` once the
generation is over), and prints on stdout the decoded text only. The driver took every integer
of stdout for an id. The stand-ins the dry-runs had been made on printed bare ids on stdout, the
same wrong idea, so they could not catch it: the reader had never been held to what the engine
prints. The raw stderr of the four calls was not kept either, so the reader cannot be checked on
them.

The fix, and what it is held to:

- **The driver reads the list under `Gen token IDs` on stderr, and nothing else**: not the 512
  ids of the prompt under their own header, not the numbers of the perf block. The ids of the
  prompt are kept in the row as `prompt_ids`.
- **`test_three_arms.py` holds the reader to the twelve real records of step 0**, where the
  stderr has the prompt, the generated ids and the perf block: it gives exactly the ids that
  `sanity.py` kept then; and the criteria, computed as the driver computes them, reproduce
  `sanity_compare_step0.txt`. It also holds the driver end to end on `stand_in_engine.py`: the
  parity rows carry the ids read from stderr, the frozen analysis reads the records, and a strict
  pair that does not hold stops the driver before the first block, with the reason kept.
- **The driver keeps the stderr of every parity call in its folder**
  (`parity_<arm>_<model>.stderr.txt`), so that what went from the engine to the driver can be
  read after any run.

**The parity call of the registration on the real engine: `parity_setting_a/`.** Made on the
word for it at 16:51:59Z, after the fix and before a second start: one call on arm A, the 0.6B
file, exactly the setting of the registration (`--bench-pp 512 --tokens --seed 42 -n 128`; by
`sanity.py --bench-pp 512`, which keeps the stderr and, of stdout, the hash and the length, the
decoded pieces of a synthesized prompt not being a text to keep). Exit 0, 1.6 s of wall time;
24 lines in the kernel log, the engine's usual ones, none with Xid. What the engine printed on
stderr: `Prompt token IDs: ` and 512 numbers, `100` to `611`, which is how the bench synthesizes
its prompt; then `Gen token IDs: ` and 128 numbers; then the perf block (prefill of 512 tokens
in 30.15 ms, 127 decode steps in 327.65 ms). The fixed reader gives exactly those two lists and
nothing of the rest, the same as `sanity.py` kept; `test_three_arms.py` holds it to this record.
(What the model makes of the synthesized prompt is a repetition: from the third token on, two
ids alternate. The parity calls of the run compare that continuation; token for token it is
still the engine's output, but a poor text.)

## The main run: `main_run/`

The second start, made on the word for it at 16:56:38Z with the registration FROZEN at `6cfd264`
(the commit recorded as `git_head`, the tree clean; the re-freeze `6a8ebd9` and the first freeze
`5e8c9b8` are its ancestors) and the four engines equal to the table of the registration.
**Completed at 17:18:08Z: 21.5 minutes, the exit code 0, no stop.** Twelve parity calls (four
arms, three files, 128 generated tokens each), three warm-up calls and 192 timed calls (16
blocks of four arms on three files), every one exited 0; 5315 lines in the kernel log, none
with Xid. The analysis of the registration (`e2e_analyze.py`, MDE 1 %) reads the records with
no problem (`analysis.md`, `analysis.json`). Nobody used the node during the run, and the chat
was not polled.

**Parity.** B equal to A and D equal to C on all three files, as held; C against A and D against
B equal as well, 128 tokens of 128 on each file. The stderr of every parity call is in the
folder (`parity_<arm>_<model>.stderr.txt`).

**The verdicts**, as the analysis gives them (`r = 100 ln(t_X / t_A)` on the decode time of a
block; the estimate is the median of the 16; the interval comes from the order statistics and
covers 99.58 % for the primary contrasts):

| file | kernel: B against A | rule: C against A |
|---|---|---|
| Qwen3-0.6B-Q4_K_M | +0.025 % [-0.013, +0.112]: NO EFFECT OF MDE OR MORE | -6.457 % [-6.825, -6.408]: FASTER |
| Qwen3-1.7B-Q4_K_M | -0.898 % [-1.082, -0.779]: BELOW MDE | -1.802 % [-1.935, -1.618]: FASTER |
| Qwen3-4B-Q4_K_M | -0.650 % [-0.713, -0.588]: BELOW MDE | -0.535 % [-0.595, -0.455]: BELOW MDE |

| file | arm | decode ms, median | prefill ms, median | decode tok/s | time against A | speed-up against A |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B-Q4_K_M | A | 1385.45 | 28.570 | 369.56 | - % | - % |
| Qwen3-0.6B-Q4_K_M | B | 1387.01 | 28.590 | 369.14 | -0.113 % | -0.113 % |
| Qwen3-0.6B-Q4_K_M | C | 1298.62 | 28.580 | 394.26 | +6.267 % | +6.686 % |
| Qwen3-0.6B-Q4_K_M | D | 1294.12 | 28.570 | 395.63 | +6.591 % | +7.057 % |
| Qwen3-1.7B-Q4_K_M | A | 2495.49 | 76.550 | 205.17 | - % | - % |
| Qwen3-1.7B-Q4_K_M | B | 2472.93 | 76.575 | 207.04 | +0.904 % | +0.912 % |
| Qwen3-1.7B-Q4_K_M | C | 2450.39 | 76.555 | 208.95 | +1.808 % | +1.841 % |
| Qwen3-1.7B-Q4_K_M | D | 2436.94 | 76.560 | 210.10 | +2.346 % | +2.403 % |
| Qwen3-4B-Q4_K_M | A | 5049.86 | 183.025 | 101.39 | - % | - % |
| Qwen3-4B-Q4_K_M | B | 5017.48 | 182.725 | 102.04 | +0.641 % | +0.646 % |
| Qwen3-4B-Q4_K_M | C | 5024.10 | 182.985 | 101.91 | +0.510 % | +0.513 % |
| Qwen3-4B-Q4_K_M | D | 4992.39 | 183.035 | 102.56 | +1.138 % | +1.151 % |

(time against A: `(1 - t_X / t_A)`, from the median times, in percent; speed-up against A:
`(t_A / t_X - 1)`. A positive number is less time.)

**The secondary contrasts** (intervals of 97.87 %; reported, no verdict carried):

| file | D against A | D against C (kernel under the rule) | D against B (rule under the kernel) | interaction (D - C) - (B - A) |
|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | -6.919 % [-7.078, -6.771] | -0.445 % [-0.571, -0.276] | -6.988 % [-7.135, -6.901] | -0.493 % [-0.666, -0.165] |
| Qwen3-1.7B-Q4_K_M | -2.365 % [-2.517, -2.288] | -0.613 % [-0.680, -0.459] | -1.481 % [-1.597, -1.379] | +0.350 % [+0.118, +0.491] |
| Qwen3-4B-Q4_K_M | -1.157 % [-1.183, -1.131] | -0.628 % [-0.645, -0.596] | -0.503 % [-0.558, -0.461] | +0.047 % [-0.071, +0.089] |

**The negative control on prefill fails nowhere:** for B, C and D against A on each file the
interval holds 0.

Read with the records: within one arm and file the sixteen decode times lie within 0.16 to
0.96 % of each other; the card read 44 to 63 C after the timed calls, up to its power limit of
170 W, the SM clock between 1860 and 1927 MHz. The order inside the blocks was the Williams
square of the registration.

## Does arm A compute correctly on this host: `sanity_arm_a/`

Before the stock engine was run against itself, it was run once per model outside the bench on
a fixed prompt (`sanity.py`: `--tokens --seed 42 -p "What is the capital of France?" -n 48`,
the question of the engine's own check against llama.cpp, which the engine wraps in its no-think
chat template; the engine's defaults otherwise, the cache in FP32 and the batched prefill). The
three calls exited normally, with no Xid line; 10.4 s of wall time in all.

| model | what the engine printed | generated tokens | prompt tokens |
|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | The capital of France is **Paris**. | 9 | 19 |
| Qwen3-1.7B-Q4_K_M | The capital of France is Paris. | 7 | 19 |
| Qwen3-4B-Q4_K_M | The capital of France is **Paris**. | 9 | 19 |

- **Read in the engine's documentation, not measured here:** its `verify_gguf.py` compares this
  answer with llama.cpp's on other hardware; the record of the SM120 port says that
  `Qwen3-0.6B-Q4_K_M` passes that check (the text above, token for token as `llama-cli` gives it
  in all four modes: both cache precisions, batched and token by token), and that
  `Qwen3-4B-Q4_K_M` gives llama.cpp's answer token by token and, batched, splits at token 5 on a
  near tie (`Paris.` against `**Paris**.`). On this host the 4B file gives the `**Paris**.`
  answer batched.
- **Measured against the model files themselves** (`tokenizer_check.py`, on the CPU, without
  the engine): for each of the three calls, the generated ids decoded from the vocabulary in
  the file give exactly the text the engine printed; and the ids of the question in the engine's
  prompt, `3838 374 279 6722 315 9625 30`, are what the byte-level BPE of the file's own merges
  gives for it. That is one question of ASCII letters: the engine's own check against llama.cpp
  has seven samples with Cyrillic, CJK and emoji, and this is not that.
- **Not done:** llama.cpp is not on this host, nor a build tool for it, so no greedy
  continuation has been compared with llama.cpp's here; the 1.7B answer is judged by sense only.

The generated ids are in `sanity_arm_a/calls.jsonl`; `sanity_compare.py` sets the ids of another
arm against these, call by call and model by model, under the criteria below.

**The criterion for those calls, written before the first of them** (the proposal of one
reviewer in the group, seconded by another; no arm but A has been called on the GPU at the time
of writing):

- **Held:** B against A, and D against C, the same ids token for token. B has A's dispatcher and
  kernels that the search found equal to the stock kernels' output bit for bit on every shape it
  compared them on (the record of Stage C); D has C's dispatcher and B's kernels. Anything else
  is a stop.
- **Recorded, not held:** C against A, and D against B: the length of the common prefix of the
  ids. The rule of Stage B moves shapes from the four-warp kernel to the one-warp kernel, and the
  two sum in different orders, so their outputs need not be the same bits; whether they are, on
  the shapes of these files, is what the pair mode of the harness below is for (they are not).

**The calls of arms B, C and D: `sanity_arm_b/`, `sanity_arm_c/`, `sanity_arm_d/`,
`sanity_compare_step0.txt`.** The same call, in the order B, C, D, from 15:47:02Z to 15:48:08Z,
on the word for it and after the criteria above were written. Nine calls, all exited normally,
1.3 to 6.5 s of wall time each; no Xid line from the first to the last (`step0_kernel_log.txt`,
which holds the lines of the pair mode below as well). Set against the calls of arm A by
`sanity_compare.py`:

| model | B, the kernels of the candidate | C, the rule | D, both | strict: B = A, D = C | recorded: C against A | recorded: D against B |
|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | the 9 ids of A | the 9 ids of A | the 9 ids of A | hold, hold | 9 of 9 | 9 of 9 |
| Qwen3-1.7B-Q4_K_M | the 7 ids of A | the 7 ids of A | the 7 ids of A | hold, hold | 7 of 7 | 7 of 7 |
| Qwen3-4B-Q4_K_M | the 9 ids of A | the 9 ids of A | the 9 ids of A | hold, hold | 9 of 9 | 9 of 9 |

Every strict pair holds. C gives the ids of A, and D the ids of B, on this question on all
three files: the rule changed no token here. That is seven to nine tokens on one question; the
pair mode below says why a token could change under the rule, and the main run makes its own
parity calls, on more tokens, before its first timed call.

## The stock engine against itself: `shakedown_a_tg128/`, `shakedown_a_tg512/`

Arm A on the engine's own bench, `shakedown.py` with `--runs 10 --bench-pp 512`, once with
`--bench-tg 128` and once with `--bench-tg 512`: per setting three models, one warm-up call each
and ten timed calls. 66 calls, all exited 0; no Xid line in the kernel log from the start to the
end, 14:43:39Z to 14:49:37Z. Nothing else of mine ran on the node: the chat was not polled. Read
with `shakedown_report.py`; the figures are in `shakedown_a_report.txt`.

| model | tg | decode ms: median (least … greatest) | range | neighbours, median / greatest | prefill ms: median (least … greatest) | range | neighbours, median / greatest |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 128 | 325.37 (323.72 … 341.68) | 5.52 % | 0.13 / 4.87 % | 28.37 (28.33 … 28.41) | 0.28 % | 0.11 / 0.25 % |
| | 512 | 1385.95 (1380.71 … 1386.89) | 0.45 % | 0.07 / 0.42 % | 28.34 (28.32 … 28.42) | 0.35 % | 0.21 / 0.35 % |
| Qwen3-1.7B-Q4_K_M | 128 | 604.97 (602.08 … 607.59) | 0.91 % | 0.33 / 0.91 % | 76.44 (76.39 … 76.46) | 0.09 % | 0.03 / 0.07 % |
| | 512 | 2494.89 (2487.86 … 2496.40) | 0.34 % | 0.08 / 0.29 % | 76.47 (76.44 … 76.58) | 0.18 % | 0.13 / 0.18 % |
| Qwen3-4B-Q4_K_M | 128 | 1227.06 (1225.76 … 1228.11) | 0.19 % | 0.03 / 0.11 % | 182.93 (177.34 … 183.01) | 3.10 % | 0.04 / 3.13 % |
| | 512 | 5047.90 (5045.52 … 5049.31) | 0.08 % | 0.02 / 0.06 % | 182.34 (177.80 … 183.24) | 2.98 % | 0.76 / 2.91 % |

(range: least to greatest, in percent of the median. Neighbours: the difference between two runs
next to each other, in percent of the pair's mean; its median and its greatest value over the
nine pairs.)

Measured, then:

- **Decode, the endpoint of the comparison.** With one exception the ten runs of a setting lie
  within 0.9 % of each other, and neighbouring runs differ by 0.02 to 0.33 % at the median. The
  exception: one run of the 0.6B file at 128 tokens, 5.0 % slower than its median, the other
  nine lying within 0.6 % of each other. Nothing in the record says what it was. The card read
  68 W before that call against 36 to 51 W before the others, so something had used the card a
  moment before; what, is not known. (This text, and the registration after it, said that the
  display was on this card. It is not. Read on the day of the first start of the main run: the
  connected output, `HDMI-A-3`, belongs to the device on `i915`, the graphics of the processor;
  every output of the card under test is disconnected. The X server holds that card open, 4 MiB,
  and prints nothing on it. So the desktop does not explain that reading.)
- **Prefill.** Within 0.4 % for the 0.6B and the 1.7B file. The 4B file has runs 1.3 to 3.1 %
  faster than its median in both settings, next to runs that agree to 0.05 %; no relation to the
  reading before the call was found.
- **The card on the 4B file**: at its power limit, 170 W (the limit of this card, and its
  ceiling: 100 to 170 W; the greatest SM clock 2100 MHz), the power-cap reason set in most
  readings and the SM clock at 1875 to 1920 MHz. The temperature rose from 29 C before the
  first call to 62 C at the last.
- **The warm-up call is slower than the runs that follow** on the 0.6B file: prefill 30.2 ms
  against 28.4 (+6 %), decode 329 ms against 325 (+1.2 %); on the other two files it lies among
  them.

For the registration, as a proposal and not a decision: a difference of 1 % in decode between
two engines is several times the neighbouring difference at the median, and single runs 5 %
apart occur, so the arms are to be compared block by block through medians, with the number of
blocks fixed from these figures. The batched prefill launches neither of the two plain Q4_K
matvecs nor the dispatcher that arms B and C change (read from the engine's source: both are
reached from the baked decode graph only), so prefill times equal between the arms are a check
on the comparison itself, and prefill differences would say the comparison is not clean.

## The two kernels against each other, word for word: `--pair-bitwise` of the harness

The rule of Stage B moves shapes from the four-warp kernel to the one-warp kernel, and which
of the two the engine launches is what arm C changes. Whether such a move may change what the
engine prints depends on whether the two kernels give the same bits on the same input, and they
sum in different orders. The harness compared each kernel with a reference in FP64 under a
tolerance until now, never the two with each other. So it has a mode for it
(`harness/q81_bench.asm`):

    q81_bench --pair-bitwise [--shape M K]

On each of the twelve shapes of the plain Q4_K launches in the three files (`pair_shapes` in the
harness), with `add_res` 0 and with 1: one set of weights and activations and one initial output
vector (the seed of the harness by default), the four-warp kernel and then the one-warp kernel
on them, and the two outputs compared word for word: how many of the M output words differ, and
the greatest absolute difference between a pair that does. It is no test with a verdict; a
touched canary counts as a failure. Nothing else in the harness changed (`compare_objects.py`, which takes a
function as what lies between two labels of the text section): built from the source before the
pair mode and from the source with it, 26 of the 27 functions that both have are the same
instruction for instruction once what may move is taken out, the entry code differs by the
option, by one branch and by one jump target (the first attempt below), and two functions are
new. Nothing beyond SSE2 in either build.

**The first attempt was refused by the harness before the graphics card was touched**
(`pair_bitwise_first_attempt/`, the two packs as first built, `d8f1a5c9…` and `c11c653f…`): both
runs exited with 2 and printed `{"kind":"error","stage":"args"}`. The new option could not be
reached: the checks of the options are chained by explicit jumps, and the one after `--regs`
jumped past the check of the new option. The comparison of the functions before and after had
asked what each function holds, not whether the new code is reached. The jump now goes to the
check of the new option. Without the GPU: `--pair-bitwise --shape` is refused at the shape
(`"stage":"shape"`), and `--bogus --shape` at the options (`"stage":"args"`).

**The second attempt ran** (`pair_bitwise.py`, `pair_bitwise/`, 15:52:31Z to 15:52:32Z, on the
word for it). Built for SSE2 with the stock kernels (`harness/build/pair/`, 323616 bytes,
sha256 `9ec1c2d3e2d7dcb8…`) and with the kernels of the candidate (`harness/build/pair_t_ef/`,
58536 bytes, sha256 `c98512d353097cfd…`); against the source at the commit before the fix, 157
of 158 functions are the same instruction for instruction and the entry code differs by that
one jump target. Two runs, both exited 0, 25 lines each, no Xid line, no canary touched. The
table as the driver set it is `pair_bitwise/report.txt`; the records of the two runs are
`stock.stdout.jsonl` and `candidate.stdout.jsonl` in the same folder.

In each pack, per shape and `add_res`: words of the M in which the two kernels differ, and the
greatest absolute difference between two such words. Both packs give the same two figures in
all 24 cases, so one pair of columns stands for both. The two columns before them say which of
the two kernels the engine as shipped takes for the shape (`M <= 5120`: four warps) and which
the rule of Stage B takes (`K >= 4096 and M >= 1536`: four warps).

| shape | the engine | the rule of Stage B | `add_res` 0 | `add_res` 1 |
|---|---|---|---|---|
| 1024 x 2048 | four warps | one warp, a change | 4 of 1024, 7.6e-6 | 3 of 1024, 7.6e-6 |
| 3072 x 1024 | four warps | one warp, a change | 8 of 3072, 7.6e-6 | 0 of 3072, 0.0e+00 |
| 4096 x 1024 | four warps | one warp, a change | 4 of 4096, 7.6e-6 | 0 of 4096, 0.0e+00 |
| 1024 x 3072 | four warps | one warp, a change | 78 of 1024, 1.5e-5 | 127 of 1024, 3.1e-5 |
| 2048 x 2048 | four warps | one warp, a change | 8 of 2048, 7.6e-6 | 12 of 2048, 1.5e-5 |
| 3072 x 2048 | four warps | one warp, a change | 52 of 3072, 1.5e-5 | 6 of 3072, 7.6e-6 |
| 4096 x 2048 | four warps | one warp, a change | 23 of 4096, 1.5e-5 | 36 of 4096, 1.5e-5 |
| 2048 x 6144 | four warps | four warps | 540 of 2048, 3.1e-5 | 288 of 2048, 3.1e-5 |
| 2560 x 4096 | four warps | four warps | 872 of 2560, 3.1e-5 | 576 of 2560, 2.3e-5 |
| 5120 x 2560 | four warps | one warp, a change | 195 of 5120, 2.3e-5 | 17 of 5120, 1.5e-5 |
| 6144 x 2560 | one warp | one warp | 101 of 6144, 3.1e-5 | 269 of 6144, 1.5e-5 |
| 2560 x 9728 | four warps | four warps | 1113 of 2560, 6.1e-5 | 1143 of 2560, 6.1e-5 |

Read from it:

- **The two kernels are not the same bits.** On 22 of the 24 cases at least one word differs:
  from 3 of 1024 to 1143 of 2560, which is 44.6 % of the words; by 7.6e-6 to 6.1e-5 in absolute
  value. The magnitudes of the words were not recorded, so this is not said in units of the last
  place. The two cases without a differing word are 3072 x 1024 and 4096 x 1024 with `add_res`
  1.
- **How many words differ depends on the shape.** At most 1.7 % of the words where K is 2048 or
  less, 0.3 to 4.4 % at K 2560, 7.6 and 12.4 % at K 3072 (M 1024), 14 to 45 % at K 4096 and
  more. That is one set of inputs per case.
- **What it means for the rule of Stage B.** The rule changes the kernel on eight of the twelve
  shapes (K below 4096 and at most 5120 rows: the engine takes four warps, the rule one), and on
  those eight the two kernels differ in 0 to 127 words per case, by at most 3.1e-5; on the other
  four the rule keeps the engine's kernel. The rule, then, is not the engine's computation sent
  another way: on most of the shapes it touches a part of the output words comes out different,
  by up to 3.1e-5 in absolute value. The magnitudes of the words were not recorded, so whether
  that is one unit in the last place or many is not known. The parity calls above are what that did to the tokens of one question: nothing, on
  three files. In the registration C against A stays a pair to record and not to hold, and the
  text of the pull request of the rule is to say this.
- **What it does not say: the stock kernels against the candidate's.** Each run compares the two
  kernels inside its own pack; the two packs are two binaries and were not compared with each
  other. That both give the same count and the same greatest difference in all 24 cases agrees
  with each kernel of the candidate giving the bits of the engine's kernel, as the search found
  on every shape it compared them on (the record of Stage C), but it is not that comparison. A
  direct one takes a digest of each output in the record; the harness prints one since the
  change below, and no run was made with it.

**A digest of each output, for the two packs against each other (written, not run).** The record
of a case now ends with `"digest_4w"` and `"digest_1w"`, sixteen hexadecimal digits each: FNV-1a
over the bytes of the output as it lies in memory. Two binaries share no buffer, so this is what
can be compared between them: the same digest is the same bits, bar a collision. `pair_bitwise.py`
compares them case by case, says how many are the same, and exits with 2 when one differs; it
takes `--seed` and `--shape` as well now, one run per value and the two combined, for other
inputs and for other shapes. Built for SSE2 with the stock kernels (`harness/build/pair_digest/`,
323888 bytes, sha256 `b0d68146…`) and with the kernels of the candidate
(`harness/build/pair_digest_t_ef/`, 58816 bytes, sha256 `58239f04…`); nothing beyond SSE2 in
either. Against the source at the commit before the change (`compare_objects.py`): 28 of the 29
functions the same, `run_pair_case` the one that differs, `digest64` and `out_hex64` new. The
two new functions were run on the CPU as they stand in the source, against values computed in
Python from the same bytes: six cases, all as expected. The driver was dry-run on fake harnesses:
equal digests, one that differs, records from before the digests, a harness that refuses.
`compare_objects.py` was also turned on the earlier defect, a copy of the source with the jump
after `--regs` sent past the pair mode again: it names the entry code as the function that
differs.

**Both binaries were started once without the word for it** (`pair_digest_init_unintended.txt`,
16:17:37Z): a row of a table of option strings, meant to be refused before the graphics card,
held no `--shape`. In each binary the initialisation of the driver's interface and seven
allocations ran, then the process ended on a closed pipe; no upload, no launch, no case. No Xid
line. The pair mode with the digests has not run.

## The grid of Stage B with the kernels of the candidate: `crossover/`

`crossover_t_ef.py` times the stock harness and a harness with the two kernels of the candidate
on the 90 cells of `artifacts/stage_b_dispatch/crossover.json`, in one session, and says for
three rules of choice how far behind the faster kernel each leaves each cell. The driver stops
on a dirty tree.

`crossover_first_start/` holds the log of the first start of the driver: it stopped in the
assembler, because the folder for the build had not been created. No timing was taken; the
driver was corrected and started again.

Run: 2026-12-14, 12:54:33 to 12:57:23 UTC, at `d5c98bc`, from a clean tree, `crossover_t_ef.py`
with its defaults (5 runs, 6 rounds, 32 iterations a round, seed 1): the stock harness and a
harness with the two kernels of the candidate, one after the other in one session, the two
kernels interleaved in every round. `crossover_report.py` reads the record; its output is
`crossover/report.txt`. The sweep records keep medians only.

Measured: how far behind the faster kernel of the cell each rule leaves a cell (the time under
the rule against the faster kernel of the same harness, in percent of the faster kernel's time;
mean over the 90 cells, then the worst cell):


| rule | stock kernels | the candidate's kernels |
|---|---|---|
| of the engine: four warps while M is at most 5120 | +6.44 % mean, +50.11 % at most | +6.80 % mean, +66.84 % at most |
| of Stage B: four warps while K is at least 4096 and M at least 1536 | +0.10 % mean, +4.66 % at most | +0.12 % mean, +3.05 % at most |

On stock this grid repeats the one of Stage B (0.1 % and 4.6 %; 6.5 % and 50 %,
`../stage_b_dispatch/README.md`), down to the worst cell of the rule of Stage B, `2560x3584`.
The heading of `crossover/report.txt` says "in percent of the cell's time under the rule"; the
figure is in percent of the faster kernel's time, which is what `rule_losses` computes, and the
two scripts now say so. In percent of the time under the rule the figures would be +5.13 % mean
and +33.38 % at most for the rule of the engine, +0.09 % and +4.46 % for the rule of Stage B.

Measured: on the candidate's kernels the rule of Stage B leaves more than 0.5 % on 6 of the 90
cells: `512x4096` +3.05 %, `2048x5120` +2.02 %, `2560x3584` +1.63 %, `512x5120` +1.53 %,
`3072x5120` +1.11 %, `1536x3584` +0.55 %. On stock it is 4 cells, the worst `2560x3584` +4.66 %.
In four cells the faster kernel is not the same for stock and for the candidate, beyond 0.5 %
on either side: `2560x3072`, `1536x3584`, `2048x5120`, `3072x5120`; in three of them a margin of
the four-warp kernel under stock (0.94 %, 2.40 %, 4.16 %) is a margin of the one-warp kernel
under the candidate (1.36 %, 2.02 %, 1.11 %).

Measured: the candidate against stock on the cells, kernel by kernel (time of the candidate
against time of stock, same kernel, same cell). The one-warp kernel is faster on 90 of 90 cells,
by 0.64 % to 14.43 %, median 5.33 %. The four-warp kernel is faster on 81 of 90, by up to
15.23 %, median 4.40 %, and slower by more than 0.5 % on six cells, all at K = 1024 with M at
least 3072: `3072x1024` +0.56 %, `6144x1024` +0.53 %, `8192x1024` +0.61 %, `12288x1024` +0.66 %,
`16384x1024` +0.78 %, `32768x1024` +0.84 %. The rule of the engine gives the four-warp kernel to
`3072x1024`.

Hold-out, measured: the rule of Stage B was chosen on the stock kernels and on this grid. Of
the 31 shapes of the earlier sweep (`../stage_c/tstar_hardening/run_t_ef/`), 13 are not cells
of the grid. On each of the 13, in both readings of the candidate, the rule takes the faster
kernel; the narrowest margins are at K = 5120: `17408x5120` 160.29 against 159.91 us,
`26214x5120` 240.32 against 239.68 us, `7168x5120` 67.36 against 67.12 us. The table is section
4 of the report.

The cell `4096x1024` with the four-warp kernel, measured: section 5 of the report lists every
reading of it in the records of the stage. They fall into two groups whatever the kernels,
14.09 to 14.30 us (three readings) and 15.02 to 15.36 us (eight). The one-warp kernel on the
same cell stays within 0.28 us for one set of kernels.

Not done: no rule other than the two above was tried on the candidate's kernels; nothing was
timed in the engine (see above).

## What the engine launches for the three files, and what the plain Q4_K launches sum to

`plain_launches.py` reads the class of every weight from the three model files, layer by
layer, and derives the launches of a decode layer from the source of the engine
(`gpu_model.asm`, SM86 build): one launch for Q, K and V together when the three classes agree,
Q and K together and V apart when only Q and K agree; gate and up of the Q4_K class in one
launch of `k_matvec_swiglu_q4_k_q8_1`; the head in one launch through the same dispatcher. Its
output is `plain_launches.txt`. Read from the files and from the source; not seen on a GPU.

Measured, from the files: Q, K, O, gate and up are Q4_K in every layer of the three files, and
the head (the tied embeddings) is Q6_K. V and Down are of one class in every layer: Q6_K in
half of the layers, Q4_K in the other half.

| model | layers with V and Down in Q6_K | count |
|---|---|---|
| 0.6B and 1.7B, 28 layers | 0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27 | 14 of 28 |
| 4B, 36 layers | 0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31, 32, 33, 34, 35 | 18 of 36 |

Computed from this and the source: the plain Q4_K matvec, the kernel the candidate changes,
is launched per token as follows, and not for the head.

| model | a layer with V and Down in Q6_K | a layer with V and Down in Q4_K | a decode step |
|---|---|---|---|
| 0.6B | Q and K `3072x1024`; O `1024x2048` | Q, K and V `4096x1024`; O `1024x2048`; Down `1024x3072` | 70 launches: 28 of `1024x2048`; 14 each of `3072x1024`, `4096x1024`, `1024x3072` |
| 1.7B | Q and K `3072x2048`; O `2048x2048` | Q, K and V `4096x2048`; O `2048x2048`; Down `2048x6144` | 70: 28 of `2048x2048`; 14 each of `3072x2048`, `4096x2048`, `2048x6144` |
| 4B | Q and K `5120x2560`; O `2560x4096` | Q, K and V `6144x2560`; O `2560x4096`; Down `2560x9728` | 90: 36 of `2560x4096`; 18 each of `5120x2560`, `6144x2560`, `2560x9728` |

The per-model sums of `../stage_c/tstar_hardening/README.md` (QKV, O, Down and the head in
every layer, every weight taken as Q4_K) do not describe these files: the head is not a plain
launch, and Down is one in half of the layers.

Measured on these twelve shapes (`../stage_c/tstar_hardening/run_t_ef/`; the four-warp kernel's
time against the one-warp kernel's, positive meaning the one-warp kernel is faster; two
readings of the candidate where they differ):

| shape | stock | the candidate | the kernel the rule of the engine gives |
|---|---|---|---|
| `3072x1024` | +46.3 % | +56.9 % | four warps |
| `4096x1024` | +39.5 % | +63.5 %, +56.0 % | four warps |
| `1024x2048` | +17.3 % | +9.2 % | four warps |
| `1024x3072` | +10.7 % | +9.6 % | four warps |
| `3072x2048` | +5.3 % | +3.0 % | four warps |
| `4096x2048` | +5.7 % | +3.6 % | four warps |
| `2048x2048` | +7.1 % | +2.8 % | four warps |
| `2048x6144` | -5.1 % | -1.2 % | four warps |
| `5120x2560` | +9.0 % | +10.4 % | four warps |
| `6144x2560` | +8.9 % | +9.9 % | one warp |
| `2560x4096` | -6.2 % | -4.4 % | four warps |
| `2560x9728` | -25.2 % | -5.6 % | four warps |

So the rule of the engine gives the slower kernel to 8 of the 12 shapes on the candidate's
kernels, and the rule of Stage B to none of the 12, on stock and on the candidate.

Computed, the sum of these launches per token from the standalone timings of that record, in
microseconds; the plain Q4_K launches only; by the rule of the engine, then by the rule of
Stage B:

| model | stock | the candidate (two readings) | the candidate against stock | the rule of Stage B against the rule of the engine |
|---|---|---|---|---|
| 0.6B | 653.89, 508.59 | 646.13 and 632.06, 481.47 and 479.10 | -1.2 % and -3.3 % under the rule of the engine; -5.3 % and -5.8 % under the rule of Stage B | stock -22.2 %; the candidate -25.5 % and -24.2 % |
| 1.7B | 1135.14, 1090.22 | 1026.46 and 1023.74, 1005.71 and 1003.17 | -9.6 % and -9.8 %; -7.8 % and -8.0 % | stock -4.0 %; the candidate -2.0 % and -2.0 % |
| 4B | 2731.23, 2688.90 | 2600.03 and 2599.99, 2553.26 and 2552.92 | -4.8 % and -4.8 %; -5.0 % and -5.1 % | stock -1.5 %; the candidate -1.8 % and -1.8 % |

The stock sums of the first session (`../stage_c/tstar_hardening/shapes/`) are within 1.9 % of
these: 665.96 and 513.28, 1137.88 and 1094.60, 2730.89 and 2689.85. On the 0.6B the two
readings of the candidate under the rule of the engine differ because `4096x1024` with the
four-warp kernel is in the sum fourteen times.

These are sums of standalone launches. They are not the time of a decode step and they bound
nothing; what share of a decode step these launches take was not measured.

Measured, between the grid of this session and the sweep of the earlier one, on the six
shapes that both hold (`3072x1024`, `1024x2048`, `3072x2048`, `2048x2048`, `5120x2560`,
`2560x4096`): for one set of kernels the one-warp kernel moved by at most 2.1 %; the four-warp
kernel by 3.7 % to 6.0 % on `3072x2048`, `2048x2048` and `5120x2560` (the later session the
slower) and by at most 0.7 % on the other three. The candidate against stock for one kernel
repeats between the sessions within 1.4 points on these six shapes.

## The decode profile: `profile_decode.py`, `profile_decode/`

To see where the time of a decode step goes before the next target is chosen. The engine has a
profiling build, `make -C 00-engine/kernels/sm86/dense BUILD=build/profile
SASS_DEFINES=-DPROFILE_QMD SSE2=1`, in which every QMD releases with the offset of its kernel in
the pack and the timestamp of the GPU, and the engine writes those records, sixteen bytes each,
to its descriptor 3. Built so, into a folder of its own that leaves the binaries of the
registration untouched, in the checkout of arm A (`ce5c58d7f02caec5`, 7bf08c0) and in that of
arm C (`22a0f2342ac0776d`, 9d44fe0); the kernel pack is the pack of the registration in both.

The driver makes, per model and engine, a number of calls on the setting of the parity calls
(`--bench-pp 512 --tokens --seed 42 -n 128`), the order of the engines turning between rounds,
keeps the two descriptors of every call in the folder, and reads from every trace the decode
steps: a step is the records from one embedding QMD to the next, and the time of a kernel is
from the completion of the QMD before it to its own; by stage, as the engine's own
`profile_qmd.py` sorts them, and by kernel, with the launches a step. It stops on a call that
exits with anything but 0, prints no perf block or does not end in time, on a line with Xid in
the kernel log, and on a trace that cannot be read; the raw trace stays in the folder then, and
what was read before a stop stands in the summary. Its times are of a profiled build: they say
where the time goes and are not the speed of the engine.

It is dry-run on a stand-in that writes the records in the format the engine's source has, with
a kernel pack the test assembles, so that the names are read with `nm` as in a run; the reader
is held to figures worked out by hand. One binary can be run under a second name with other
words on its command line (`--arm F=<binary> --engine-arg F=--kv-fp16`), which is how the same
engine is read two ways; `profile_compare.py <folder> --a C --b F` prints two arms side by
side: the step, the stages and the kernels that differ, the decode time of the engine's own
perf block, and whether the two generated the same tokens.

**The run**, on the word for it: started at 18:01:18Z, over at 18:02:24Z, the tree clean at
`de0d57d` with `--require-clean`, the exit code 0, no stop. Twelve calls, two engines, three
files, two rounds, the order of the engines turned between the rounds; every call exited 0;
308 lines in the kernel log, none with Xid; the card 29 to 51 C, up to 162 W. The reader met the
format of the engine at the first call: every trace holds one chain of the prefill (272 records,
348 on the 4B file) and 127 chains of the decode steps, 271 kernels each (347 on the 4B file),
254 steps read per engine and file. The two descriptors of every call are in the folder with the
engine's stderr, the calls in `calls.jsonl`, the summary in `summary.json`, the tables in
`profile.txt`; the descriptor 4 stayed empty (the host writes to it on the sampled path only).

Per decode step, embedding to the last kernel, on the profiling builds (so a little more than
the plain build's step, and not its speed): by stage and by kernel, with the launches a step.


**Qwen3-0.6B-Q4_K_M** (28 layers, 271 kernels a step; a step 2550 us on A, 2364 us on C, by call [2567.8, 2532.7] and [2363.9, 2364.9])

| stage | A: us | A: share | C: us | C: share |
|---|---:|---:|---:|---:|
| RMSNorm | 141.6 | 5.55 % | 139.7 | 5.91 % |
| Q, K and V | 445.9 | 17.48 % | 328.1 | 13.88 % |
| Attention and RoPE | 602.3 | 23.62 % | 598.2 | 25.30 % |
| Activation packing | 88.9 | 3.48 % | 87.6 | 3.71 % |
| O projection | 207.4 | 8.13 % | 167.5 | 7.08 % |
| Gate, Up and SwiGLU | 392.8 | 15.40 % | 391.1 | 16.54 % |
| Down projection | 284.5 | 11.15 % | 265.5 | 11.23 % |
| LM head | 380.9 | 14.93 % | 380.6 | 16.10 % |
| Select token | 6.1 | 0.24 % | 6.0 | 0.25 % |

| kernel | A: launches | A: us | A: share | C: launches | C: us | C: share |
|---|---:|---:|---:|---:|---:|---:|
| `k_fused_qk_rope_gqa` | 28 | 602.3 | 23.62 % | 28 | 598.2 | 25.30 % |
| `k_matvec_swiglu_q4_k_q8_1` | 28 | 392.8 | 15.40 % | 28 | 391.1 | 16.54 % |
| `k_matvec_q6_k_q8_1` | 1 | 380.9 | 14.93 % | 1 | 380.6 | 16.10 % |
| `k_matvec_q4_k_q8_1_4w` | 70 | 701.8 | 27.52 % | - | - | - |
| `k_matvec_q4_k_q8_1` | - | - | - | 70 | 526.7 | 22.28 % |
| `k_matvec_q6_k_q8_1_4w` | 28 | 235.9 | 9.25 % | 28 | 234.4 | 9.91 % |
| `k_rmsnorm_q8_1` | 57 | 141.6 | 5.55 % | 57 | 139.7 | 5.91 % |
| `k_quant_q8_1_vec` | 56 | 88.9 | 3.48 % | 56 | 87.6 | 3.71 % |
| `k_argmax_p1` | 1 | 3.8 | 0.15 % | 1 | 3.7 | 0.16 % |
| `k_argmax_p2` | 1 | 2.3 | 0.09 % | 1 | 2.3 | 0.10 % |

**Qwen3-1.7B-Q4_K_M** (28 layers, 271 kernels a step; a step 4716 us on A, 4626 us on C, by call [4719.7, 4711.8] and [4630.5, 4621.6])

| stage | A: us | A: share | C: us | C: share |
|---|---:|---:|---:|---:|
| RMSNorm | 151.9 | 3.22 % | 151.8 | 3.28 % |
| Q, K and V | 578.3 | 12.26 % | 551.1 | 11.91 % |
| Attention and RoPE | 603.4 | 12.80 % | 603.3 | 13.04 % |
| Activation packing | 91.4 | 1.94 % | 91.3 | 1.97 % |
| O projection | 350.0 | 7.42 % | 289.3 | 6.25 % |
| Gate, Up and SwiGLU | 1351.2 | 28.65 % | 1351.2 | 29.21 % |
| Down projection | 841.8 | 17.85 % | 840.6 | 18.17 % |
| LM head | 741.6 | 15.73 % | 741.7 | 16.03 % |
| Select token | 6.1 | 0.13 % | 5.6 | 0.12 % |

| kernel | A: launches | A: us | A: share | C: launches | C: us | C: share |
|---|---:|---:|---:|---:|---:|---:|
| `k_matvec_swiglu_q4_k_q8_1` | 28 | 1351.2 | 28.65 % | 28 | 1351.2 | 29.21 % |
| `k_matvec_q4_k_q8_1_4w` | 70 | 1189.8 | 25.23 % | 14 | 372.4 | 8.05 % |
| `k_matvec_q6_k_q8_1` | 1 | 741.6 | 15.73 % | 1 | 741.7 | 16.03 % |
| `k_fused_qk_rope_gqa` | 28 | 603.4 | 12.80 % | 28 | 603.3 | 13.04 % |
| `k_matvec_q6_k_q8_1_4w` | 28 | 580.4 | 12.31 % | 28 | 579.9 | 12.54 % |
| `k_matvec_q4_k_q8_1` | - | - | - | 56 | 728.8 | 15.75 % |
| `k_rmsnorm_q8_1` | 57 | 151.9 | 3.22 % | 57 | 151.8 | 3.28 % |
| `k_quant_q8_1_vec` | 56 | 91.4 | 1.94 % | 56 | 91.3 | 1.97 % |
| `k_argmax_p1` | 1 | 3.8 | 0.08 % | 1 | 3.5 | 0.08 % |
| `k_argmax_p2` | 1 | 2.3 | 0.05 % | 1 | 2.1 | 0.04 % |

**Qwen3-4B-Q4_K_M** (36 layers, 347 kernels a step; a step 9587 us on A, 9533 us on C, by call [9586.9, 9587.0] and [9529.7, 9536.5])

| stage | A: us | A: share | C: us | C: share |
|---|---:|---:|---:|---:|
| RMSNorm | 201.4 | 2.10 % | 200.8 | 2.11 % |
| Q, K and V | 1234.2 | 12.87 % | 1185.3 | 12.43 % |
| Attention and RoPE | 930.2 | 9.70 % | 928.1 | 9.74 % |
| Activation packing | 120.6 | 1.26 % | 120.2 | 1.26 % |
| O projection | 840.3 | 8.77 % | 839.2 | 8.80 % |
| Gate, Up and SwiGLU | 3310.7 | 34.53 % | 3311.3 | 34.74 % |
| Down projection | 2018.8 | 21.06 % | 2017.6 | 21.16 % |
| LM head | 924.6 | 9.64 % | 924.4 | 9.70 % |
| Select token | 6.2 | 0.06 % | 6.1 | 0.06 % |

| kernel | A: launches | A: us | A: share | C: launches | C: us | C: share |
|---|---:|---:|---:|---:|---:|---:|
| `k_matvec_swiglu_q4_k_q8_1` | 36 | 3310.7 | 34.53 % | 36 | 3311.3 | 34.74 % |
| `k_matvec_q4_k_q8_1_4w` | 72 | 2243.9 | 23.41 % | 54 | 1727.3 | 18.12 % |
| `k_matvec_q6_k_q8_1_4w` | 36 | 1295.4 | 13.51 % | 36 | 1293.3 | 13.57 % |
| `k_fused_qk_rope_gqa` | 36 | 930.2 | 9.70 % | 36 | 928.1 | 9.74 % |
| `k_matvec_q6_k_q8_1` | 1 | 924.6 | 9.64 % | 1 | 924.4 | 9.70 % |
| `k_matvec_q4_k_q8_1` | 18 | 554.0 | 5.78 % | 36 | 1021.5 | 10.72 % |
| `k_rmsnorm_q8_1` | 73 | 201.4 | 2.10 % | 73 | 200.8 | 2.11 % |
| `k_quant_q8_1_vec` | 72 | 120.6 | 1.26 % | 72 | 120.2 | 1.26 % |
| `k_argmax_p1` | 1 | 3.8 | 0.04 % | 1 | 3.8 | 0.04 % |
| `k_argmax_p2` | 1 | 2.3 | 0.02 % | 1 | 2.3 | 0.02 % |
Read from it:

- **What the rule took off, and where.** The plain Q4_K matvecs are 70 launches on the 0.6B and
  1.7B files and 90 on the 4B file. On A all of them but eighteen on the 4B file are the
  four-warp kernel; on C they are 70, 56 and 36 launches of the one-warp kernel. Their time went
  from 701.8 to 526.7 us (25 % of it, 6.9 % of the step) on the 0.6B file, from 1189.8 to 1101.2 us
  (7.4 %, 1.9 % of the step) on the 1.7B file, and from 2797.9 to 2748.8 us (1.8 %, 0.5 % of
  the step) on the 4B file: the pattern of the verdicts of the main run, in the profile.
- **What is left, by share.** The fused Gate and Up projection with SwiGLU, one launch a layer
  (`k_matvec_swiglu_q4_k_q8_1`, a one-warp Q4_K kernel over twice the intermediate width), is
  16.5 % of a step on the 0.6B file, 29.2 % on the 1.7B and 34.7 % on the 4B file, the largest
  kernel on the two larger files and on all three together. Then, on C: attention
  (`k_fused_qk_rope_gqa`) 25.3 / 13.0 / 9.7 %, the LM head (`k_matvec_q6_k_q8_1`, one launch,
  Q6_K) 16.1 / 16.0 / 9.7 %, the Q6_K four-warp matvec (28 or 36 launches) 9.9 / 12.5 / 13.6 %,
  and the plain Q4_K matvecs that remain 22.3 / 23.8 / 28.8 %.
- **The floor of a chained launch.** The least of the kernels take 1.6 us (`k_quant_q8_1_vec`,
  56 or 72 launches) and 2.3 us (`k_argmax_p2`) a launch: that is about what one QMD after
  another costs at this length, and it is in every kernel's time here. With 271 or 347 kernels a
  step it is of the order of 400 us of a 0.6B step and 500 us of a 4B step; the shares of the
  small kernels are mostly that, and a kernel's share is an upper bound on what making it free
  would gain.
- **Outside the graph.** The step as read here is 2550 us on A for the 0.6B file, where the plain
  build takes 2708 us a token; the rest is the host between two chains, and the profiled build's
  own work among it. Nothing here says how that part splits.

### What the profile is bound by: `profile_bandwidth.py`

What each weight kernel streams against the time it takes, and what in a step grows with the
position. `profile_bandwidth.py --engine <the profiling build's binary> [--profile <folder>]
[--grid <stock.json>] [--arm C]` reads the summary, the trace of the first call of a file and
the grid of the two plain kernels (`crossover/stock.json`), and needs the engine only for the
names of the kernels, read with `nm` from the pack next to the binary. The bytes are worked out
from the files: Q4_K is 160 bytes for 256 weights and Q6_K 210; the fused kernel streams gate
and up of a layer in one launch; the Q6_K four-warp kernel is V and Down in the layers where
they are Q6_K; the plain Q4_K launches are O in every layer, Q and K where V is Q6_K, Q, K and
V where it is Q4_K, and Down there; the head is one launch over the vocabulary. The output of
the run above is `profile_decode/bandwidth.txt`.

| file | fused kernel: launches | MB a launch | us a launch | GB/s | the plain kernels in the nearest cells of the grid, GB/s | at the best rate near that volume: us less a step | at the best rate any cell shows, 347 GB/s |
|---|---:|---:|---:|---:|---|---:|---:|
| Qwen3-0.6B | 28 | 3.93 | 13.97 | 281.5 | 275 to 280 | 13.2, 0.56 % | 74.2, 3.14 % |
| Qwen3-1.7B | 28 | 15.73 | 48.26 | 325.9 | 324 to 329 | 24.5, 0.53 % | 83.9, 1.81 % |
| Qwen3-4B | 36 | 31.13 | 91.98 | 338.4 | 339 to 342 | 35.4, 0.37 % | 86.3, 0.90 % |

| file | every weight kernel: us | of the step | MB | GB/s | at 347 GB/s: us less | attention: us | of the step | ns a position a layer, by call | at 2048 positions: us | of the step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1533 | 64.8 % | 414 | 270 | 340, 14.4 % | 598 | 25.3 % | 29.9, 29.9 | 1490 to 1830 | 45 to 51 % |
| Qwen3-1.7B | 3774 | 81.6 % | 1200 | 318 | 320, 6.9 % | 603 | 13.0 % | 20.9, 29.9 | 1480 to 1830 | 27 to 31 % |
| Qwen3-4B | 8278 | 86.8 % | 2745 | 332 | 379, 4.0 % | 928 | 9.7 % | 39.4, 36.2 | 2850 to 3010 | 25 to 26 % |

Read from it:

- **The fused kernel streams at the rate of the plain kernels at its volume.** In the engine's
  chain it takes 3.93 MB in 13.97 us on the 0.6B file, where the plain kernels, timed on the
  harness, take the cells of that size at 275 to 280 GB/s; 325.9 against 324 to 329 GB/s on the
  1.7B file; 338.4 against 339 to 342 on the 4B file. Against the best plain kernel in any cell
  near its volume it has 0.4 to 0.6 % of a step left; against the best rate any cell of the
  grid shows, 347 GB/s at 84 MB, 0.9 to 3.1 %. The fused kernel is the
  largest kernel on the two larger files because it is the largest stream of bytes, not because
  it is slower per byte.
- **All the weight kernels together** are 65, 82 and 87 % of a step at 270, 318 and 332 GB/s on
  the whole, the card's 360 at most. Even if every one of them streamed at the best rate the
  grid shows, a step would lose 14.4, 6.9 and 4.0 %: that is the ceiling of every change to the
  weight kernels together, and most of what is below it is in the small launches of the 0.6B
  file (the Q6_K four-warp kernel at 205 GB/s over 8.4 us launches, the plain Q4_K launches at
  244 GB/s over 7.5 us), where the floor of a launch is a tenth of the time.
- **Attention is the part that grows.** `k_fused_qk_rope_gqa` grows straight with the position
  where the weight kernels do not: a line through its time step by step has R squared 0.87 to
  0.99 and grows by 29.9, 29.9 and 39.4 ns a position a layer in the calls it fits best; the
  fused kernel takes 391 us a step at the first eight steps and at the last eight. The call
  prefilled 512 tokens and the kernel was 25.3, 13.0 and 9.7 % of a step; carried on as the
  lines of the calls, it is 45 to 51, 27 to 31 and 25 to 26 % at 2048 positions, the step 3270
  to 3600, 5510 to 5860 and 11450 to 11600 us, and 60 to 67, 40 to 47 and 39 to 41 % at 4096,
  the step 4505 to 5314, 6730 to 7570 and 14120 to 14500 us, if nothing else changed.
- **The rate of a position is not one number.** With 16 CTAs the FP32 kernel grows by 29.9 ns a
  position a layer in three calls of the two runs and by 20.9 to 21.5 in three; in the latter
  the line fits worse (R squared 0.85 to 0.87, a residual of 9 us against 3) because the first
  eight steps are faster, 577 us against 549, and the last eight are the same 648 us: the kernel
  starts at one rate and settles at the other. The SM clock reads 1905 to 1942 MHz after every
  call, P0, with no throttle reason. What makes the two rates is not known.
- **What the attention kernel does on this target.** One CTA a query head, 512 threads: 16 or
  32 CTAs on 28 SMs, the KV range not split. The decode cache is FP32 (`kv_head_stride` is
  `max_seq * 128 * 4` bytes), so every position of a layer is 1 KiB of K and V a KV head, read
  by each of the two or four query heads of that KV head: 132, 132 and 170 MB a step, 220, 219
  and 183 GB/s of it over the kernel's time, with the double or the quadruple of it in the
  loads issued. Each warp walks every sixteenth position with one K and one V load in flight an
  iteration. The SM120 build keeps the cache in FP16, keeps four positions' loads in flight a
  warp and splits the KV range over up to eight CTAs a head, with a merge; none of the three is
  in the SM86 build. Whether the kernel on this card is held by the latency of a warp's loads,
  by the bandwidth, or by the SMs it does not use, the profile does not say.
- **The uncertainty of a kernel's time.** The floor of a launch is in every kernel's time, and
  time moves between a kernel and its neighbours by about that much: 2 us is 15 % of a 0.6B
  fused-kernel launch and 2 % of a 4B one. The rates above are good to that; the Q6_K four-warp
  kernel's 359 GB/s on the 4B file, above any cell of the grid, is of that size.

### The same engine with the cache in FP16: `profile_kv_fp16/`

Whether the attention kernel is held by the bytes of the cache. The engine has `--kv-fp16` on
every target (the default of its serve mode): the decode cache keeps K and V as FP16 and
`k_fused_qk_rope_gqa_f16` runs in place of `k_fused_qk_rope_gqa`, with the same CTA a head, the
same one K and V load a warp an iteration, half the bytes. The profiling build of arm C was run
under two names, C as in the profile above and F with `--engine-arg F=--kv-fp16`, once on every
file: six calls, on the setting of the profile.

**The run**, on the word for it: started at 18:53:17Z, over at 18:53:54Z, the tree clean at
`e07bfad` with `--require-clean`, the engine `22a0f2342ac0776d` for both arms, the exit code 0,
no stop; every call exited 0; 157 lines in the kernel log, none with Xid; the card 29 to 47 C,
up to 163 W, the SM clock 1912 to 1942 MHz after every call. `profile_compare.py <folder> --a C
--b F` prints the two arms side by side (`compare.txt`); `profile_bandwidth.py` reads each
(`bandwidth_c.txt`, `bandwidth_f.txt`, the second with `--arm F --kernel
k_fused_qk_rope_gqa_f16`).

| file | attention, us a step: FP32 | FP16 | change | ns a position a layer: FP32 | FP16 | a step, us: FP32 | FP16 | change | tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B | 604.2 | 557.9 | -7.7 % | 21.5 | 28.7 | 2389 | 2326 | -2.6 % | the same 128 |
| Qwen3-1.7B | 606.2 | 563.5 | -7.0 % | 21.3 | 22.6 | 4634 | 4587 | -1.0 % | the same 128 |
| Qwen3-4B | 921.6 | 757.9 | -17.8 % | 39.3 | 27.9 | 9513 | 9367 | -1.5 % | the same 128 |

Read from it:

- **Not the bytes.** Half the bytes of the cache took 7 % off the kernel with 16 CTAs a layer
  and 18 % with 32. With the cache in FP16 the kernel reads 66, 66 and 85 MB a step, 118, 117
  and 112 GB/s over its time, a third of the card, and takes nearly as long as with twice the
  bytes. The attention kernel on this target is not held by the bandwidth of the cache.
- **What it points to.** What a warp has in flight, one K and one V load an iteration over a
  chain of five shuffles and two exponentials, and how many CTAs are at work, 16 or 32 on 28
  SMs. The SM120 build acts on both: four positions' loads in flight a warp and the KV range
  split over up to eight CTAs a head, with a merge. The FP16 cache is the smaller of the levers,
  and it is an option of the engine already.
- **The rates again.** The call of F on the 0.6B file grows by 28.7 ns a position a layer, as
  the calls of C that start at their slow rate; the calls of F on the 1.7B and 4B files fit
  worse (R squared 0.875 and 0.930), as the calls that change rate do. A reading of the
  attention kernel is a reading of the calls it was taken in: one call an arm is the least.
- **The tokens are the same**, 128 of 128 on every file, on the synthesized prompt of the bench:
  one prompt, and it says how the two caches differ there, not elsewhere.
