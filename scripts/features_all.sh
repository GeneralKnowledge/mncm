#!/usr/bin/env bash
# Cache every Phase 1a feature set, one encoder per process. Usage: features_all.sh DATA CACHE [--with-qwen]
set -uo pipefail
DATA=$1; CACHE=$2; QWEN=${3:-}
PY=${PY:-python}
HERE=$(cd "$(dirname "$0")/.." && pwd)
fail=0
run() { $PY -I "$HERE/mncm/features.py" --data "$DATA" --cache "$CACHE" "$@" || { echo "FAIL $*"; fail=$((fail+1)); }; }
skip() { [ -f "$CACHE/$1.pt" ]; }  # resumable
for spec in "siglip2_image image" "siglip2_text text" "clap_text text" "clap_audio sound" "hubert speech" \
            "beats_iter3 sound" "dinov2_small image" "minilm text"; do
  set -- $spec; skip "$1__$2" || run --encoder "$1" --modality "$2"
done
[ "$QWEN" = "--with-qwen" ] && { skip qwen3_0_6b__text || run --encoder qwen3_0_6b --modality text; }
# corrupted copies for the final test + OOD items only
for spec in "hubert speech noise10" "hubert speech noise0" "siglip2_image image crop60" "siglip2_image image down64" \
            "dinov2_small image crop60" "dinov2_small image down64" "siglip2_text text worddrop15" "clap_text text worddrop15" \
            "minilm text worddrop15"; do
  set -- $spec; skip "$1__$2__$3" || run --encoder "$1" --modality "$2" --corruption "$3"
done
echo "feature failures: $fail"
exit $fail
