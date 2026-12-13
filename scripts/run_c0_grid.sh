#!/usr/bin/env bash
# Compression phase, step 1: the C0 reference curve (docs/compression-ladder.md §5.1). NOT APPROVED YET: refuses to
# run unless MNCM_APPROVED=c0-grid is set (the user approves after the Phase 1a report).
# Usage: MNCM_APPROVED=c0-grid scripts/run_c0_grid.sh [WORKDIR]   env: ARM (B), RUNG (B4, = Phase 1a's selected
# shared config), SEEDS ("0 1 2"), EPOCHS (30), POINTS (subset of names below), EXTRA (extra train args, smoke only)
set -uo pipefail
[ "${MNCM_APPROVED:-}" = "c0-grid" ] || { echo "Compression phase not approved yet (set MNCM_APPROVED=c0-grid after approval)."; exit 3; }
W=${1:-$HOME/mncm-run}
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$W/venv/bin/python}
ARM=${ARM:-B}; RUNG=${RUNG:-B4}; SEEDS=${SEEDS:-0 1 2}; EPOCHS=${EPOCHS:-30}; EXTRA=${EXTRA:-}
OUT=$W/compress/c0; mkdir -p "$OUT/runs" "$OUT/eval"
$PY -c "import constriction" 2>/dev/null || $PY -m pip install -q "constriction==0.5.0"
# name ell2 ell3 k2      raw bits shared / full
GRID="S1 2 0 1024
S2 4 0 1024
S3 8 0 1024
S4 16 0 1024
S5 32 0 1024
F2 8 4 1024
F3 8 8 1024
F4 8 16 1024
F5 8 32 1024
K256 8 0 256
K4096 8 0 4096"
POINTS=${POINTS:-$(echo "$GRID" | cut -d' ' -f1 | tr '\n' ' ')}
fail=0
while read -r P L2 L3 K2; do
  [[ " $POINTS " == *" $P "* ]] || continue
  for s in $SEEDS; do
    N=${ARM}_C0-${P}_s$s
    if [ ! -f "$OUT/runs/$N.ckpt" ]; then
      $PY -I "$REPO/mncm/compress/train_c0.py" --ell2 "$L2" --ell3 "$L3" --k2 "$K2" --data "$W/data" --cache "$W/cache" \
        --out "$OUT/runs" --arm "$ARM" --rung "$RUNG" --name "$N" --seed "$s" --epochs "$EPOCHS" $EXTRA >> "$OUT/train.log" 2>&1 \
        || { echo "FAIL train $N"; fail=$((fail+1)); continue; }
    fi
    for role in val test; do
      [ -f "$OUT/eval/$N.$role.c0.json" ] && continue
      $PY -I "$REPO/mncm/compress/eval_c0.py" --data "$W/data" --cache "$W/cache" --ckpt "$OUT/runs/$N.ckpt" --role $role \
        --out "$OUT/eval" --no-check >> "$OUT/eval.log" 2>&1 || { echo "FAIL eval $N $role"; fail=$((fail+1)); }
    done
    echo "done $N"
  done
done <<< "$GRID"
$PY -I "$REPO/mncm/compress/rd_c0.py" --eval "$OUT/eval" --role val --out "$OUT" && $PY -I "$REPO/mncm/compress/rd_c0.py" --eval "$OUT/eval" --role test --out "$OUT"
echo "c0 grid failures: $fail"; exit $fail
