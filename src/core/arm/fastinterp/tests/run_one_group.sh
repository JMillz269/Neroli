#!/bin/bash
# Usage: run_one_group.sh VFP|FUSED count iterations seed  -- one opcode of the group at a time
HERE="$(cd "$(dirname "$0")" && pwd)"
G=$1; N=$2; IT=${3:-200}; SEED=${4:-1}
export TMPDIR=${TMPDIR:-/tmp}
"$HERE/run_integration_test.sh" 1 1 > /dev/null 2>&1 || true
OUT="$TMPDIR/fastinterp_integration"
RUN=; [ "$(uname -m)" = "aarch64" ] || RUN=qemu-aarch64
for i in $(seq 0 $((N-1))); do
  env FI_${G}_ONLY=$i $RUN $OUT/plain $IT $SEED > $OUT/p.txt 2>/dev/null
  env FI_${G}_ONLY=$i $RUN $OUT/asm $IT $SEED > $OUT/a.txt 2>/dev/null
  if cmp -s $OUT/p.txt $OUT/a.txt; then :; else echo "op index $i differs"; fi
done
echo group done
