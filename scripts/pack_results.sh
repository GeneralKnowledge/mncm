#!/usr/bin/env bash
# Collect the small Phase 1a result files (no features, no media, no checkpoints) into results/phase1a/ and commit them
# on a results branch. Usage: scripts/pack_results.sh [WORKDIR]
set -euo pipefail
W=${1:-$HOME/mncm-run}
REPO=$(cd "$(dirname "$0")/.." && pwd)
D=$REPO/results/phase1a
mkdir -p "$D/eval" "$D/runs" "$D/cache_meta"
cp "$W"/out/SUMMARY.md "$W"/out/summary.json "$W"/out/seed_selection.json "$D/" 2>/dev/null || true
cp "$W"/out/eval/*.json "$D/eval/" 2>/dev/null || true
cp "$W"/out/runs/*.train.json "$D/runs/" 2>/dev/null || true
cp "$W"/cache/*.json "$D/cache_meta/" 2>/dev/null || true
cp "$W"/data/data_report.json "$W"/data/clotho_split_check.json "$W"/beats_checkpoint.json "$D/" 2>/dev/null || true
tail -400 "$W/run.log" > "$D/run_log_tail.txt" 2>/dev/null || true
cd "$REPO"
B=results/phase1a-$(date -u +%Y%m%d-%H%M)
git checkout -q -b "$B"
git add results/phase1a
git -c user.name="mncm runner" -c user.email="runner@localhost" commit -q -m "Phase 1a results ($(hostname), $(date -u +%FT%TZ))"
git push -q origin "$B" && echo "pushed $B" || echo "push failed; results are in $D"
du -sh "$D"
