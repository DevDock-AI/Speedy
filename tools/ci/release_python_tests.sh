#!/usr/bin/env bash
# The release jobs' Python step, shared by .github/workflows/release.yml (Qwen4 jobs) and ci.yml (release preflight):
# the same interpreter call, the same pip packages, the same unittest modules. Edit the list in release_test_modules.txt, not in a workflow.
# PYTHON: the interpreter (release Linux container: python3, Windows runner: python).
# SRC: the source tree to test (default: the checkout this script is in). release.yml runs this script from the
# workflow's own commit against an older tag's tree: only then (SRC set) is a listed module that tree does not have
# reported and skipped; without SRC a missing module fails. Every module the tree has runs; a failure fails the step.
set -euo pipefail
TOOLS="$(cd "$(dirname "$0")" && pwd)"
OLD_TREE_OK="${SRC:+1}"
SRC="${SRC:-$TOOLS/../..}"
PY="${PYTHON:-python3}"
# The modules: the tested tree's own tools/ci/release_test_modules.txt, so a rebuilt tag runs exactly the gate it was
# released with (newer modules would test it against its own older test files). A tree without the list (tags up to
# v0.7.1) ran the first three, in release.yml itself. Without SRC the list must exist.
LIST="$SRC/tools/ci/release_test_modules.txt"
if [ -f "$LIST" ]; then MODULES="$(grep -v '^[[:space:]]*#' "$LIST" | tr -s '[:space:]' ' ')"
elif [ -n "$OLD_TREE_OK" ]; then
  MODULES="tools.test_setup_qwen4 tools.test_setup_qwen4_mtp_ft tools.test_setup_qwen4_dl_retry"
  echo "NOTE: $LIST is not in this tree: the gate it was released with ($MODULES)"
else echo "ERROR: $LIST does not exist"; exit 1; fi
REQ="$TOOLS/requirements-release-tests.txt"
cd "$SRC"
"$PY" --version
"$PY" -m pip install --quiet --disable-pip-version-check -r "$REQ" \
  || "$PY" -m pip install --quiet --disable-pip-version-check --break-system-packages -r "$REQ"
run=()
for m in $MODULES; do
  if [ -f "${m//.//}.py" ]; then run+=("$m")
  elif [ -n "$OLD_TREE_OK" ]; then echo "NOTE: $m is not in this tree ($SRC): skipped"
  else echo "ERROR: $m is listed but tools/${m#tools.}.py does not exist"; exit 1; fi
done
[ ${#run[@]} -gt 0 ] || { echo "none of the release test modules exist in $SRC"; exit 1; }
"$PY" -m unittest "${run[@]}"
