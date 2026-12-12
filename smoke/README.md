# Smoke test (cloud CPU, 2026-12-12)

Pipeline test only: 120 training groups per dataset split into pseudo train/val/test roles, 20 pseudo-OOD groups, a randomly initialised 2-layer BEATs stand-in (the real checkpoint is fetched on the run machine), 40 training steps per run. **The numbers in SMOKE_SUMMARY.md mean nothing about the hypothesis**; they show that every stage runs: data, 17 feature sets incl. corruptions, 38 training runs (stage 1 + seed repeats), 76 evaluations, summary and gate table. The official validation and evaluation sets were not read.
