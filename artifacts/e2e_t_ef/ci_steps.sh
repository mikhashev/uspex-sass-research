#!/bin/bash
# ci_steps.sh <worktree> <out-dir> [diff]
#
# The steps of the engine job of the upstream CI (.github/workflows/ci.yml) that a Linux host
# without a GPU, QEMU, OVMF, xorriso and mtools can run, from the root of the given worktree of a
# clone of the engine's repository: read only for that repository, nothing is committed or
# pushed. The diff, when one is given, is applied to the source uncommitted and left so. After
# every step that builds a target, each built file is hashed into <out-dir>/snap_<target>.txt
# (sha256, bytes, path), to be set against the same snapshot of another tree, before and after
# a change (pr_ci_compare.py of the same folder does that). The order is not that of the job:
# the checks a pull request asks for come first. Two steps execute an AVX2 build and die with
# SIGILL on a CPU without AVX2, on main and on a change alike.
#
# Used for the record arms/dispatch_pr_ci_checks.txt: the same steps in two worktrees from
# clean, one left as it was and one with the diff of the pull request applied.
set -u
set -o pipefail
W=$1; OUT=$2; DIFF=${3:-}
[ -e "$OUT" ] && { echo "exists: $OUT"; exit 2; }
mkdir -p "$OUT"
cd "$W" || exit 2
{
  echo "commit: $(git rev-parse HEAD)"
  echo "status before:"
  git status --short
  echo "ignored build outputs before:"
  git status --short --ignored | grep '^!!' | cut -c1-120
} > "$OUT/tree.txt"
if [ -n "$DIFF" ]; then
  git apply --check "$DIFF" 2>&1 | tee "$OUT/apply.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "the diff does not apply"; exit 3; }
  git apply "$DIFF" || exit 3
fi
{
  echo "status after:"
  git status --short
  git diff --stat
} >> "$OUT/tree.txt"
EXITS=$OUT/exits.txt

step() {                                   # step <name> <directory> <command...>
  local name=$1 dir=$2; shift 2
  local t0=$(date +%s)
  ( cd "$dir" && "$@" ) > "$OUT/$name.log" 2>&1 < /dev/null
  local rc=$?
  echo "$name exit $rc $(( $(date +%s) - t0 )) s" | tee -a "$EXITS"
}

snap() {                                   # snap <name> <paths relative to the root of the worktree>...
  local name=$1; shift
  ( find "$@" -type f -printf '%s %p\n' 2> "$OUT/snap_$name.err" | sort -k2 | while read -r size path; do
      printf '%s %s %s\n' "$(sha256sum "$path" | cut -c1-64)" "$size" "$path"
    done ) > "$OUT/snap_$name.txt"
  echo "snapshot $name: $(wc -l < "$OUT/snap_$name.txt") files" | tee -a "$EXITS"
}

DENSE=00-engine/kernels/sm86/dense
Q35=00-engine/kernels/sm86/qwen35-moe
ISO=00-engine/baremetal/boot-legacy/boot-iso
ALL="$DENSE/build $Q35/build $ISO/build 00-engine/kernels/sm86/multi-arch/build 00-engine/runtime/cli/build 00-engine/runtime/http-server/build"

: > "$EXITS"
step 01_ga10x_verify_static_sass       .           make -C 00-engine verify-static verify-sass
snap ga10x 00-engine/bin $ALL
step 02_toolchain_tests                .           python3 -B -m unittest discover -s 00-engine/tools/sass-toolchain
step 03_gb20x_linux                    .           make -C 00-engine TARGET=nvidia-gb20x linux
snap gb20x 00-engine/bin $ALL
step 04_gv100_verify_static_sass       .           make -C 00-engine TARGET=nvidia-gv100 TARGET_BIN=bin/nvidia-gv100 verify-static verify-sass
step 05_sm70_cpu_tests                 .           make -C 00-engine/kernels/sm70/dense test-gguf-cpu test-sampling
snap gv100 00-engine/bin/nvidia-gv100 00-engine/kernels/sm70/dense/build
step 06_sse2_verify_and_parity         .           make -C $DENSE -j2 verify-sse2 test-sse2-parity
snap sse2 $DENSE/build/verify-sse2 $DENSE/build/parity-avx2 $DENSE/build/parity-sse2
step 07_qwen35_test_emu                .           make -C $Q35 test-emu
step 08_qwen35_test_decode_checks      .           make -C $Q35 test-decode-checks
step 09_qwen35_test_pdl                .           make -C $Q35 test-pdl
step 10_qwen35_test_prefill_ref        .           make -C $Q35 test-prefill-ref
step 11_merge_safetensors              .           python3 -B scripts/test_merge_safetensors.py
step 12_tiny_c_build                   00-engine/baremetal  make build/test_tiny_c build/native_http_sec
step 13_tiny_c_test                    00-engine/baremetal  python3 tests/test_tiny_c.py build/test_tiny_c
step 14_http_security_test             00-engine/baremetal  python3 tests/test_http_security.py build/native_http_sec
step 15_bmb_audit_all                  00-engine/baremetal  make bmb-audit-all
step 16_m3hw_audit                     00-engine/baremetal  make m3hw-audit
step 17_m5hw_audit                     00-engine/baremetal  make m5hw-audit
snap baremetal 00-engine/baremetal/build
echo "done $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$EXITS"
