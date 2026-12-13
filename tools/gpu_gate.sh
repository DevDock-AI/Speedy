#!/usr/bin/env bash
# gpu_gate.sh: required pre-tag GPU test gate. CI runs only the CPU ctest set, so GPU-only
# tests (parity, prefill, MMQ) must pass here on a real NVIDIA card before any release tag.
# Configures a tests-on portable CUDA build, builds it, runs ctest serially (-j1: parallel GPU
# tests run out of VRAM and fail falsely), exits non-zero on any configure/build/test failure.
#
# usage: tools/gpu_gate.sh [--build-dir DIR] [--arch 86] [--shape flash_next|qwen4_35b]
#                          [--cpu-only] [--dry-run] [-- extra cmake args]
#   --cpu-only  configure/build without CUDA (checks the script only; NOT a valid gate)
#   --dry-run   print the commands, run nothing
# Stop any running server first: the GPU tests need most of a 10 GB card.
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$SRC/build-gpugate"
ARCH=86
SHAPE=flash_next
CUDA=ON
DRY=0
EXTRA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --build-dir) BUILD="$2"; shift 2 ;;
    --arch) ARCH="$2"; shift 2 ;;
    --shape) SHAPE="$2"; shift 2 ;;
    --cpu-only) CUDA=OFF; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "gpu_gate: unknown argument: $1" >&2; exit 2 ;;
  esac
done

CFG=(cmake -S "$SRC" -B "$BUILD" -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DSTRATA_ENABLE_CUDA="$CUDA" -DCMAKE_CUDA_ARCHITECTURES="$ARCH"
  -DSTRATA_PORTABLE=ON -DSTRATA_SHAPE="$SHAPE"
  -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_MMQ_TQ_OVERLAY=ON
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON
  -DSTRATA_BUILD_TESTS=ON)
[ ${#EXTRA[@]} -gt 0 ] && CFG+=("${EXTRA[@]}")
BLD=(cmake --build "$BUILD" -j)
TST=(ctest --test-dir "$BUILD" -j 1 --output-on-failure)

run() {
  echo "+ $*"
  [ "$DRY" = 1 ] || "$@"
}

# nvcc is often installed but not on PATH (CMake then fails with "No CMAKE_CUDA_COMPILER").
if [ "$CUDA" = ON ] && ! command -v nvcc >/dev/null 2>&1; then
  for d in "${CUDA_HOME:-}" /usr/local/cuda; do
    if [ -n "$d" ] && [ -x "$d/bin/nvcc" ]; then export PATH="$d/bin:$PATH"; break; fi
  done
fi
if [ "$DRY" = 0 ] && [ "$CUDA" = ON ] && ! command -v nvcc >/dev/null 2>&1; then
  echo "gpu_gate: nvcc not found; set CUDA_HOME or add the CUDA bin folder to PATH" >&2
  exit 3
fi
if [ "$DRY" = 0 ] && [ "$CUDA" = ON ] && ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "gpu_gate: nvidia-smi not found; this gate needs an NVIDIA GPU (use --dry-run or --cpu-only to check the script)" >&2
  exit 3
fi

run "${CFG[@]}" || { echo "gpu_gate: FAIL (configure)" >&2; exit 1; }
run "${BLD[@]}" || { echo "gpu_gate: FAIL (build)" >&2; exit 1; }
run "${TST[@]}" || { echo "gpu_gate: FAIL (ctest: see failures above)" >&2; exit 1; }

if [ "$DRY" = 1 ]; then echo "gpu_gate: dry run, nothing executed"
elif [ "$CUDA" = OFF ]; then echo "gpu_gate: CPU-only run passed (NOT a release gate)"
else echo "gpu_gate: PASS (all ctest tests, serial, CUDA sm_$ARCH)"; fi
