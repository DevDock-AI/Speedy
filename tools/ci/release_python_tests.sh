#!/usr/bin/env bash
# The release jobs' Python step, shared by .github/workflows/release.yml (Qwen4 jobs) and ci.yml (release preflight):
# the same interpreter call, the same pip packages, the same unittest modules. Edit the list here, not in a workflow.
# PYTHON: the interpreter (release Linux container: python3, Windows runner: python).
# SRC: the source tree to test (default: the checkout this script is in). release.yml runs this script from the
# workflow's own commit against an older tag's tree: a listed module that tree does not have is reported and
# skipped; every module it has runs, and a failure fails the step.
set -euo pipefail
TOOLS="$(cd "$(dirname "$0")" && pwd)"
SRC="${SRC:-$TOOLS/../..}"
PY="${PYTHON:-python3}"
MODULES="tools.test_setup_qwen4 tools.test_setup_qwen4_mtp_ft tools.test_setup_qwen4_dl_retry"
REQ="$TOOLS/requirements-release-tests.txt"
cd "$SRC"
"$PY" --version
"$PY" -m pip install --quiet --disable-pip-version-check -r "$REQ" \
  || "$PY" -m pip install --quiet --disable-pip-version-check --break-system-packages -r "$REQ"
run=()
for m in $MODULES; do
  if [ -f "${m//.//}.py" ]; then run+=("$m"); else echo "NOTE: $m is not in this tree ($SRC): skipped"; fi
done
[ ${#run[@]} -gt 0 ] || { echo "none of the release test modules exist in $SRC"; exit 1; }
"$PY" -m unittest "${run[@]}"
