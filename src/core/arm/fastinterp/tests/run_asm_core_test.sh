#!/bin/bash
# Builds and runs the differential test of the arm64 assembly core.
#   On an arm64 host:        ./run_asm_core_test.sh
#   On x86_64 with qemu:     needs aarch64-linux-gnu-g++ and qemu-aarch64 (apt: g++-aarch64-linux-gnu
#                            qemu-user); the script uses them when it is not on arm64.
# Usage: run_asm_core_test.sh [iterations] [seed]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../../../.." && pwd)"
OUT="${TMPDIR:-/tmp}/asm_core_test"
if [ "$(uname -m)" = "aarch64" ] || [ "$(uname -m)" = "arm64" ]; then
    CXX=g++; RUN=
else
    CXX=aarch64-linux-gnu-g++; RUN=qemu-aarch64
fi
$CXX -std=c++20 -O1 -static -DFASTINTERP_USE_ASM=1 -I"$ROOT/src" \
    "$HERE/asm_core_test.cpp" "$HERE/../fastinterp_arm64.S" -o "$OUT"
$RUN "$OUT" "$@"
