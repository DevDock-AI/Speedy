#!/usr/bin/env bash
# The release jobs' Python step, shared by .github/workflows/release.yml (Qwen4 jobs) and ci.yml (release preflight):
# the same interpreter call, the same pip packages, the same unittest modules. Edit the list here, not in a workflow.
# PYTHON: the interpreter (release Linux container: python3, Windows runner: python).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python3}"
"$PY" --version
"$PY" -m pip install --quiet --disable-pip-version-check -r tools/ci/requirements-release-tests.txt \
  || "$PY" -m pip install --quiet --disable-pip-version-check --break-system-packages -r tools/ci/requirements-release-tests.txt
"$PY" -m unittest tools.test_setup_qwen4 tools.test_setup_qwen4_mtp_ft tools.test_setup_qwen4_dl_retry
