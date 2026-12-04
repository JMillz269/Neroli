#!/bin/bash
# Runs random blocks through the real interpreter with and without the arm64 assembly core and
# compares what they leave behind. Needs the externals (fmt, boost, ...) checked out.
#   On arm64 hosts it runs natively; on x86_64 it needs aarch64-linux-gnu-g++ and qemu-aarch64.
# Usage: run_integration_test.sh [iterations] [seed]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../../../.." && pwd)"
OUT="${TMPDIR:-/tmp}/fastinterp_integration"
mkdir -p "$OUT/gen/common"
# The settings key header CMake generates (common/setting_keys.h), made the same way here
python3 - "$ROOT" "$OUT/gen/common/setting_keys.h" <<'PY'
import re, sys
root, out = sys.argv[1], sys.argv[2]
c = open(root + '/CMakeModules/GenerateSettingKeys.cmake').read()
keys = []
for block in re.findall(r'foreach\(KEY IN ITEMS\n(.*?)\n\s*\)\n', c, re.S):
    keys += re.findall(r'^\s*"([^"]+)"', block, re.M)
keys = list(dict.fromkeys(keys))
t = open(root + '/src/common/setting_keys.h.in').read()
t = t.replace('@SETTING_KEY_DEFINITIONS@', '\n'.join('DEFINE_KEY(%s)' % k for k in keys))
t = t.replace('@SETTING_KEY_LIST@', '\n'.join('"%s",' % k for k in keys))
open(out, 'w').write('#include <array>\n' + t)
PY
if [ "$(uname -m)" = "aarch64" ] || [ "$(uname -m)" = "arm64" ]; then
    CXX=g++; RUN=
else
    CXX=aarch64-linux-gnu-g++; RUN=qemu-aarch64
fi
INC="-I$ROOT/src -I$ROOT/externals/fmt/include -I$ROOT/externals/boost -I$ROOT/externals/xxHash
     -I$ROOT/externals/nihstro/include -I$ROOT/externals/microprofile -I$ROOT/externals/dynarmic/src
     -I$ROOT/externals/teakra/include -I$ROOT/externals/cryptopp -I$ROOT/externals/json
     -I$ROOT/externals/xbyak -I$OUT/gen"
COMMON="-std=c++20 ${FI_OPT:--O1} -static $INC -DFMT_HEADER_ONLY -DENABLE_SOFTWARE_RENDERER"
SRC="$HERE/interp_integration_test.cpp $HERE/../fastinterp.cpp $HERE/../fastinterp_decode.cpp
     $ROOT/src/video_core/renderer_metal/tests/log_stub.cpp"
$CXX $COMMON $SRC -o "$OUT/plain"
$CXX $COMMON -DFASTINTERP_USE_ASM=1 $FI_EXTRA $SRC "$HERE/../fastinterp_arm64.S" -o "$OUT/asm"
$RUN "$OUT/plain" "$@" > "$OUT/plain.txt"
$RUN "$OUT/asm" "$@" > "$OUT/asm.txt"
if diff -q "$OUT/plain.txt" "$OUT/asm.txt" > /dev/null; then
    echo "interpreter with the assembly core matches the C++ one: $(wc -l < "$OUT/asm.txt") blocks"
else
    echo "MISMATCH, first differences (block, hash):"
    diff "$OUT/plain.txt" "$OUT/asm.txt" | head -8
    exit 1
fi
