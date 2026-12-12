#!/usr/bin/env bash
# Phase 1a full run on a Linux machine with an NVIDIA GPU (written for the GTX 1060, 6 GB). Resumable: rerun to continue.
# Usage: scripts/run_phase1a.sh [WORKDIR] [STEP...]   steps: setup beats data features ladder (default: all)
# Needs: ~15 GB disk in WORKDIR, ~5 GB free RAM, ~3 GB free VRAM, internet (Hugging Face, PyTorch wheels, OneDrive, Zenodo).
set -euo pipefail
W=${1:-$HOME/mncm-run}; shift || true
STEPS=${*:-setup beats data features ladder}
REPO=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$W"
exec > >(tee -a "$W/run.log") 2>&1
echo "=== $(date -u +%FT%TZ) run_phase1a.sh steps: $STEPS  repo: $(git -C "$REPO" rev-parse --short HEAD)"
PY=$W/venv/bin/python
export HF_HOME=$W/hf
BEATS_URL='https://1drv.ms/u/s!AqeByhGUtINrgcpxJUNDxg4eU0r-vA?e=qezPJ5'  # official BEATs_iter3 link (microsoft/unilm beats/README.md)
export BEATS_URL BEATS_CKPT=$W/BEATs_iter3.pt

for step in $STEPS; do case $step in
setup)
  if [ ! -x "$PY" ]; then
    python3 -m venv "$W/venv"
    # PyTorch 2.14 is the last release line with CUDA 12.6 wheels that support Pascal (sm_61)
    "$W/venv/bin/pip" install -q "torch<2.15" "torchaudio<2.15" --index-url https://download.pytorch.org/whl/cu126
    "$W/venv/bin/pip" install -q transformers pyarrow soundfile pillow huggingface_hub numpy
  fi
  $PY - <<'PYEOF'
import torch, transformers
assert torch.cuda.is_available(), "CUDA not available"
x = torch.randn(1024, 1024, device="cuda"); torch.cuda.synchronize()
print("torch", torch.__version__, "transformers", transformers.__version__, torch.cuda.get_device_name(0),
      "sm_%d%d" % torch.cuda.get_device_capability(0), "matmul ok", float((x @ x).abs().sum()) > 0)
PYEOF
  ;;
beats)
  if [ ! -s "$BEATS_CKPT" ]; then
    enc=$($PY -c "import base64,sys;print('u!'+base64.urlsafe_b64encode(sys.argv[1].encode()).decode().rstrip('='))" "$BEATS_URL")
    curl -fL --retry 3 -o "$BEATS_CKPT.part" "https://api.onedrive.com/v1.0/shares/$enc/root/content" \
      || { echo "BEATs download failed. Download BEATs_iter3.pt by hand from the official link and save it as $BEATS_CKPT:"; echo "  $BEATS_URL"; exit 2; }
    mv "$BEATS_CKPT.part" "$BEATS_CKPT"
  fi
  $PY - "$BEATS_CKPT" "$BEATS_URL" "$W/beats_checkpoint.json" <<'PYEOF'
import hashlib, json, os, sys, torch
p, url, out = sys.argv[1:]
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
ck = torch.load(p, map_location="cpu", weights_only=False)
cfg = {k: v for k, v in ck["cfg"].items() if isinstance(v, (int, float, str, bool))}
assert not cfg.get("finetuned_model", False), "this is a fine-tuned checkpoint; need the pre-trained BEATs_iter3"
rec = dict(url=url, file=os.path.basename(p), bytes=os.path.getsize(p), sha256=h, cfg=cfg,
           code="microsoft/unilm 31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd (vendored in third_party/beats)")
json.dump(rec, open(out, "w"), indent=1); print(json.dumps(rec)[:400])
PYEOF
  ;;
data)
  # rebuild the manifest if it predates the Clotho group-id fix (clotho:<official split>/<stem>); Flickr files are reused
  if [ -s "$W/data/manifest.jsonl" ] && ! grep -q '"clotho:evaluation/' "$W/data/manifest.jsonl"; then
    echo "old manifest (Clotho ids without split): rebuilding"; mv "$W/data/manifest.jsonl" "$W/data/manifest.old.jsonl"
    rm -rf "$W/data/sound"; mkdir -p "$W/data/sound"
  fi
  [ -s "$W/data/manifest.jsonl" ] || $PY -I "$REPO/mncm/data.py" --out "$W/data" --mode full
  # cross-check the mirror's split mapping against the official Clotho CSVs (Zenodo record 4783391)
  for s in validation evaluation; do
    curl -fsL --retry 3 -o "$W/data/raw/clotho_captions_$s.csv" "https://zenodo.org/records/4783391/files/clotho_captions_$s.csv" || echo "WARN could not fetch official Clotho $s CSV"
  done
  $PY - "$W/data" <<'PYEOF'
import csv, json, os, sys
d = sys.argv[1]
man = [json.loads(l) for l in open(f"{d}/manifest.jsonl") if '"sound"' in l]
for s in ("validation", "evaluation"):
    p = f"{d}/raw/clotho_captions_{s}.csv"
    if not os.path.exists(p):
        continue
    off = {r["file_name"] for r in csv.DictReader(open(p, newline="", encoding="utf-8"))}
    ours = {r["file_name"] for r in man if r.get("official_split") == s}
    print(f"Clotho {s}: official {len(off)}, ours {len(ours)}, match {ours == off}")
    assert ours == off, f"mirror split '{s}' does not match the official Clotho list"
json.dump(dict(clotho_split_check="passed"), open(f"{d}/clotho_split_check.json", "w"))
PYEOF
  ;;
features)
  PY=$PY "$REPO/scripts/features_all.sh" "$W/data" "$W/cache" --with-qwen
  ;;
ladder)
  $PY -I "$REPO/mncm/ladder.py" --data "$W/data" --cache "$W/cache" --out "$W/out" --epochs "${EPOCHS:-30}" --stages "${STAGES:-1,2,3}"
  echo "=== SUMMARY: $W/out/SUMMARY.md"; head -60 "$W/out/SUMMARY.md" || true
  ;;
*) echo "unknown step $step"; exit 1;;
esac; done
echo "=== $(date -u +%FT%TZ) done: $STEPS"
