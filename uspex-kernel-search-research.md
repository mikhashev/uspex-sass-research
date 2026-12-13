# Research task: USPEX-inspired evolutionary kernel optimization for llm.asm

## Objective
Investigate whether a constrained evolutionary search can produce a correct, reproducibly faster GPU kernel for https://github.com/alesha-pro/llm.asm. If the evidence supports it, prepare a small, upstream-compatible pull request. A well-supported negative result is an acceptable research outcome.

This is a research assignment followed by a conditional implementation, not a request to invent benchmark results or build a general-purpose evolutionary framework.

## Motivation and hypothesis
Borrow the useful structure of USPEX: a population of valid candidates, domain-aware variation, local improvement before evaluation, diversity preservation, and selection based on measured fitness. Translate these ideas to GPU code and launch configurations. Fraser Price's artificial-life demonstrations motivated the conversation; the proposed optimizer uses an explicit objective and is a separate design.

Hypothesis: a small search over semantics-preserving kernel transformations and launch parameters can improve one existing kernel on a specified GPU more effectively than the same-budget random search or ordinary local tuning.

Relevant starting points:
- USPEX original algorithm: https://uspex-team.org/static/file/CPC-USPEX-2006.pdf
- USPEX variation operators: https://uspex-team.org/static/file/Lyakhov-CPC-2013.pdf
- Repository: https://github.com/alesha-pro/llm.asm

## 1. Discover the live repository before designing anything
Read AGENTS.md, contribution instructions, README, build rules, relevant tests, CI, recent changes and open PRs. Record the exact baseline commit. Paths and features mentioned below are leads to verify, not guaranteed interfaces.

Inspect the existing SASS toolchain, instruction validation, hazard/dependency analysis, reference emulators, kernel tests and benchmark entry points. Reuse existing machinery. Check for overlapping contributions before choosing a target. Respect the project's one-feature-per-PR policy and preserve untouched targets.

Possible leads include the SM86 dense kernels, SM120 decode work, and existing correctness harnesses. Choose ONE supported architecture and ONE kernel for the initial experiment. Hardware availability and reference-test quality should drive the choice. Avoid overlapping an active optimization PR.

## 2. Review related work and novelty
Briefly compare evolutionary autotuning and superoptimization with fixed-grid, random and local search. Look for applicable work such as AutoTVM, Ansor, OpenTuner, genetic programming/superoptimization and GPU instruction scheduling. Verify sources and explain which mechanisms actually transfer to this codebase.

Distinguish the proposed engineering contribution from an algorithmic novelty claim. Explain why USPEX-style relaxation has a useful analogue here: a bounded local parameter search or legal scheduling refinement, rather than a literal transfer of crystal physics.

## 3. Design a narrow search space
Start from an existing, correct kernel. Represent candidates as constrained parameters or legal transformations over a known template. Prefer a compact external development tool that emits existing assembly formats.

Candidate dimensions to investigate, only when supported by the selected kernel:
- launch geometry and work partitioning;
- unroll factors and tile sizes;
- register/shared-memory allocation choices within legal limits;
- instruction ordering constrained by data, memory, barrier and hardware scheduling dependencies;
- documented cache/load policy alternatives with verified encodings.

Do not mutate arbitrary machine-code bytes. Do not assume an instruction emulator validates real hardware hazards. Treat architecture-specific instruction legality, barriers, register limits and memory footprints as hard constraints.

Define mutation and, only if meaningful, crossover operators that preserve kernel interfaces and structural validity. Crossover is optional. Define deduplication, diversity maintenance, elitism and a reproducible seeded search. Reuse previous evaluations.

## 4. Correctness gates precede performance selection
Every candidate must pass applicable assembly/static checks, memory-safety checks, and comparison against a trusted reference before receiving a performance score.

Define the numerical contract in advance: exact equality where required; otherwise justified absolute/relative tolerances appropriate to the operation and data type. Include zeros, extreme values, cancellation, representative random distributions and supported edge shapes. Require finite-output behavior where the reference requires it. Check out-of-bounds writes with canaries or existing guards where possible.

Use training/search workloads and held-out shapes and seeds. Prevent the search from overfitting a single input or exploiting a weak test. For a promising candidate, run the repository's appropriate integration tests, including end-to-end model/token checks when available and relevant. Test fixtures must not silently relax the existing contract.

## 5. Evaluation and safety
Run under the normal supported OS/driver environment first. Bare-metal evolution and runtime self-modifying kernels are outside this initial scope.

Use a dedicated device if available. Never reset a GPU shared with a desktop, another user or a training job without authorization. Run candidates in isolated worker processes with deadlines, device synchronization and explicit error handling. A process timeout does not guarantee recovery from a GPU hang: stop the experiment on device faults and report the required recovery action. Bound memory, iteration count and total evaluation budget. Do not grant generated code network access or credentials.

Record GPU model, driver/toolchain versions, clocks/power/temperature information when accessible, baseline commit, build options, workload shapes and seeds. Warm up, synchronize around measurements, interleave baseline/candidate runs and use repeated trials. Report timing distributions and uncertainty, not only the best sample. Check results again in a fresh process.

Use measured latency as the primary fitness after correctness gates. Treat resource use and spill/occupancy information as constraints or diagnostics unless a clear multi-objective policy is justified. Do not call an estimated metric measured power or energy.

Compare under comparable total evaluation budgets, counting local-refinement evaluations:
1. existing baseline kernel;
2. random search over the same legal space;
3. simple local tuning;
4. proposed evolutionary search, preferably over multiple search seeds.

Set a practical improvement threshold based on measurement noise BEFORE selecting the winner. Re-test the winner on held-out workloads. If specializing for one shape/device, label and dispatch the specialization explicitly. Preserve the generic fallback.

## 6. Staged execution
A. Produce a concise feasibility note: target, reusable infrastructure, legal search space, test oracle, available hardware, expected cost and overlap with existing work.
B. Implement the smallest experiment and execute a bounded search. Log rejected candidates and failure reasons as well as winners.
C. Independently rebuild and validate the best candidate. Report both microbenchmark and relevant end-to-end results; explain overheads and regressions.
D. Make a go/no-go decision. A faster kernel does not establish that evolutionary search beat simpler search; evaluate those claims separately.

If suitable GPU hardware is unavailable, perform only the checks actually possible and clearly mark hardware validation as pending. Emulated correctness and assembled code are useful intermediate results. Do not describe them as measured GPU acceleration or a production-ready optimization.

## 7. Conditional PR
If a candidate passes correctness and demonstrates robust useful gains, prepare a focused patch with:
- the smallest justified kernel/configuration change;
- explicit architecture/shape dispatch where needed;
- regression tests;
- a reproducible benchmark command and machine-readable results;
- documented conditions, limitations and fallback behavior.

Keep research logs and large artifacts out of production paths. Follow repository policy for whether a reusable search utility belongs upstream. Do not bundle a broad research framework, unrelated backend changes or a runtime dependency into a kernel optimization PR.

Prepare a draft PR title/body and local branch/patch. Publish or open a remote PR only if the user explicitly authorizes it. Include exact baseline/candidate commits, hardware, correctness evidence, median timings/variation, held-out results, comparison budgets and known regressions. Avoid speedup claims from emulation or author estimates.

If results are negative or inconclusive, deliver the report and reproducible experiment without forcing an optimization PR.

## Deliverables
1. A concise research report with verified references and a go/no-go conclusion.
2. Working experimental code and exact reproduction commands.
3. Raw machine-readable evaluation records and a summary comparing all methods.
4. A tested minimal patch and draft PR if justified; otherwise concrete findings explaining the bottleneck or failed hypothesis.

Success means a reproducible, correct, useful result with honest provenance. Producing a PR at any cost is not the objective.
