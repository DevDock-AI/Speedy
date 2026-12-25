#!/usr/bin/env bash
# Every suite that needs no graphics card, side by side: the server, setup and tools, the terminal, the app's host.
#   tools/ci/suites.sh [folder for the logs]            exit 0: all passed.  Nothing is installed.
# PYTHON: an interpreter with requirements.txt (default .venv, else python3).  The app's tests need Node 22 or newer and the packages of
# apps/host: NODE_BIN is the folder of that node (default: the one on the PATH), HOST_MODULES a node_modules folder made from the same
# package-lock.json, for a checkout without its own (`npm ci` in apps/host makes one).  Without them that suite FAILS, it is not left out.
# One of the tools suite reads llama.cpp's gguf-py: from third_party/llama.cpp, or the folder in SPEEDY_GGUF_PY.
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"
LOGS="${1:-$(mktemp -d)}"; mkdir -p "$LOGS"; LOGS="$(cd "$LOGS" && pwd)"
PY="${PYTHON:-$([ -x .venv/bin/python ] && echo "$ROOT/.venv/bin/python" || echo python3)}"
[ -n "${NODE_BIN:-}" ] && PATH="$NODE_BIN:$PATH"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$ROOT:$ROOT/tools"

host() {
  local node; node="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
  [ "$node" -ge 22 ] || { echo "the app's tests need Node 22 or newer (found: $node): set NODE_BIN"; return 1; }
  cd apps/host || return 1
  if [ ! -e node_modules ]; then
    [ -d "${HOST_MODULES:-}" ] || { echo "apps/host has no node_modules: run npm ci there, or set HOST_MODULES"; return 1; }
    ln -s "$HOST_MODULES" node_modules; trap 'rm -f "$ROOT/apps/host/node_modules"' EXIT
  fi
  npm test
}
serve() { HF_ENDPOINT=http://127.0.0.1:9 "$PY" -m unittest discover -s serve -t . -p 'test_*.py'; }
tools() { "$PY" -m unittest discover -s tools -p 'test_*.py'; }
# A job started with & ignores Ctrl+C, and so would the servers these tests stop with it: the default is put back first.
CTRL_C='import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execv(sys.executable, [sys.executable] + sys.argv[1:])'
terminal() { "$PY" -c "$CTRL_C" -m unittest discover -s tests/terminal -p 'test_*.py' "$@"; }

declare -A pid
for s in serve tools terminal host; do ( $s ) > "$LOGS/$s.log" 2>&1 & pid[$s]=$!; done
bad=0
for s in host terminal tools serve; do
  if wait "${pid[$s]}"; then r=ok; else r=FAILED; bad=1; fi
  echo "$s: $r  $(grep -aE '^Ran |^(#|ℹ) (pass|fail) |^(OK|FAILED)' "$LOGS/$s.log" | tr '\n' ' ')"
  [ $r = ok ] || grep -aE '^(FAIL|ERROR):|^not ok|^✖|need Node|no node_modules' "$LOGS/$s.log" | sort -u | head -40
done
echo "logs: $LOGS"
exit $bad
