# Checklist for experiments in this repository

**Status:** draft of 2026-12-14; in force once the owner accepts this text. Rules 1-4 and the
"Run scripts" section are adapted from the checklist of a sibling research repository (its
items 5, 12, 14, 17 and its run-script convention); rule 5 is added for this repository. Each rule names the incident in *this* repository that shows why it is here.

This file covers measurement and reporting. Kernel correctness gates (parity, static SASS
checks, stress) are described in `README.md` and `STAGE_A_FEASIBILITY.md` and are not repeated
here.

## Rules

1. **The measure, the item set and the threshold are fixed before the first look.** A run that
   decides a hypothesis has a registration file (`PREREG_*.md`), committed before the run.
   The registration names the shapes, the budget, the seeds, the endpoint, the statistical
   rule and what counts as failure. A number computed before the registration may be used only
   as declared calibration, listed in the registration.
   *Incident:* the target shape `5120x25600` was chosen after the baseline headroom on that
   shape had been seen; that choice is legitimate exploration, but results on it cannot also
   confirm the choice.

2. **The script that produced a recorded number is committed before the run, and every output
   carries the commit and the script hashes.** `search/run_search.py` records `git_head`,
   `git_dirty`, `llm_asm_head` and the SHA-256 of `search/*.py`; a run that decides a
   registration uses `--require-clean`. A number from a dirty tree is exploratory.
   *Incident:* before `cc3bedb` the search outputs carried no provenance, and the Stage B
   environment was recorded by hand in `env.txt`.

3. **A new readout is a new registration.** It never judges a registered hypothesis after the
   data exist. A readout invented after the data is reported as exploratory, in a section of
   its own.
   *Incident:* the per-model figures (for example "-6.0 % per token on a 32B model") are sums
   of chained micro-benchmarks weighted by layer shapes, not a measurement of the model; they
   are a readout of their own and need an end-to-end measurement before they support a claim.

4. **A numeric gate states what it proves, and its threshold comes from more than one
   realisation.** Before writing a gate: (a) say what it proves; identity of output is proven
   by comparing bytes, not by a tolerance; (b) derive a threshold from several processes, with
   a documented margin, never from one run; (c) check the resolution of the gated quantity;
   (d) be able to say how often a correct implementation fails the gate.
   *Incident:* the search baseline is timed once per process, and two processes gave 264.33 and
   261.41 us for the same binary while a candidate repeats within 0.03 %. A speedup computed
   against a single per-process baseline therefore moves by about 1 percentage point with the
   process, which is half of the 2.0 % improvement threshold.

5. **A test must be able to give the answer it is looking for.** Before a comparison runs, the
   registration shows that the instrument can tell the alternatives apart (a positive control,
   or a power argument with numbers). If it cannot, the outcome is *uninformative*, not
   *negative*.
   *Incident:* in the Stage B pilots the dominant genome axis had four values; with a budget of
   60, random search misses the best value with probability about (3/4)^60, roughly 3e-8, so
   the three methods could not differ.

## Run scripts

- **A run script captures its own stdout and stderr** into `<output folder>/run.log`, UTF-8 with
  LF endings. The log starts with the command line, the UTC start time and the commit, and ends
  with the UTC end time and the exit status, also after an exception. No shell redirect copies
  a log into the folder.
  *Current gap:* `run_search.py` writes `run.log` only after success, with `exit_code: 0`
  written as a constant, and does not capture stdout or stderr.
- **Order inside the script:** refusals first (pins, missing inputs, output folder already
  present), then the clean-tree check, then creation of the output folder. A refusal leaves no
  folder behind.
- **The outputs record the clean-tree snapshot taken at the start,** not a second `git status`
  taken later (after the run the output folder itself shows as untracked).
- **Raw outputs are committed with the run** (`run.log`, traces, summary). Failures, timeouts and
  rejected candidates stay in the record; nothing is deleted because it looks wrong.
- **No result value goes into a commit subject, a branch name or a run folder name before the
  run has been reviewed.** The output commit says "outputs of run X", not what X found.
- **A review is requested by commit hash,** and the reviewer reproduces at least one number from
  the raw files.

## Language and hygiene

Every tracked file is in English. No personal data, local user paths, chat references or
participant names in tracked files or commit messages.
