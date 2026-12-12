#!/usr/bin/env bash
# Cache pilot features, one encoder per process (load, run, save, unload).
set -uo pipefail
PY=${PY:-python}
fail=0
while read -r enc mod; do
  $PY -I "$(dirname "$0")/../mncm/features.py" --encoder "$enc" --modality "$mod" || { echo "FAIL $enc $mod"; fail=$((fail+1)); }
done <<'LIST'
siglip2_image image
siglip2_text text
clap_text text
clap_audio sound
hubert speech
hubert sound
dinov2_small image
minilm text
qwen3_0_6b text
LIST
echo "failures: $fail"
exit $fail
