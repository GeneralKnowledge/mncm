# MNCM next phase: compression ladder (spec only)

Status: **proposal, not approved, nothing runs.** This phase starts only after the Phase 1a report exists and the user approves it. Phase 1a (docs/spec.md v2.2, its ladder, gates and splits) is unchanged by this document.

Date: 2026-12-12. Source: user proposal of 16:11Z (unified compression architecture, ladder C0-C7).

## 1. Question

Phase 1a asks whether shared concept codes carry meaning across modalities. This phase asks a narrower, measurable question on the same data:

> At equal stored bytes, does any compression technique beat the Phase 1a tokenizer (C0) on both reconstruction and task quality, and by how much?

Each technique is tested alone against C0 first. Only techniques that pass are combined (C7).

## 2. Fixed from Phase 1a (not changed here)

- Frozen encoder features exactly as cached in Phase 1a (same encoders, same revisions, same fp16 store, same 32-token adapters input). No re-extraction.
- Same splits: Flickr Karpathy split by image id; Clotho 2000 dev train / official validation for selection / official evaluation for final numbers only; the 1,839 unused dev clips stay unused. Held-out categories horse, skateboard, surf, rain, door, birds stay held out.
- Same arms: A (pre-aligned) and B (unaligned). Arm Bq only if Phase 1a shows it matters.
- Same evaluation code (`mncm/evaluate.py`) for retrieval, probes, reconstruction, shared-code metrics and robustness. New metrics are additions, not replacements.
- Same seed rule: 3 seeds for configurations that reach comparison; a claim needs the worst seed of the new method to beat the best seed of C0.
- Same honesty rule: report negative results; no tuning on the official evaluation set.

## 3. Byte accounting

### 3.1 Per-item payload (counted in the rate)

Rate is **actual bytes written by an entropy coder** (`constriction` range coder, PyPI 0.5.0, MIT/Apache-2.0/BSL-1.0), not the code-length estimate. Both are reported; the gap between them is reported too.

The payload of one item includes everything a decoder needs that is not in the shared model:

| Field | Counted |
|---|---|
| Code indices at every level | yes |
| Modality id | yes (or 0 bytes if fixed per stream, stated) |
| Number of levels / positions used (adaptive methods) | yes |
| Sparsity masks, zero flags, gating decisions | yes |
| Codebook or region selection indices (if explicit) | yes |
| Per-item scales, offsets, quantised residual values | yes |
| Container header, length prefix, coder flush/terminator | yes, real bytes |
| Group header for joint storage (C1 joint mode) | yes, per group |

Fixed-length codes (C0 at 88 bits) are also stored through the same container, so headers are charged equally.

### 3.2 Shared overhead (reported separately, never hidden)

- Codebooks, rotation matrices, entropy-model parameters (priors, context models, hyperprior networks), decoders, adapters.
- Reported in bytes at the precision actually stored (fp16 unless stated).
- Amortised cost per item shown at N = 1k, 10k, 100k items and at the real dataset size, with the assumption stated in each table ("overhead shared over N items").
- Encoder backbones (SigLIP2, CLAP, DINOv2, HuBERT, BEATs, MiniLM) are excluded from overhead for all methods equally and this is stated, since every method uses them.

### 3.3 Parameters and compute

Kept separate from bytes: trainable parameters, encode and decode FLOPs per item (FlopCounterMode as in Phase 1a), wall-clock per item on the run's hardware.

## 4. Distortion measures

Every method is scored on the same set, on validation for selection and official test/OOD for final numbers:

1. **Reconstruction:** per-level and final feature R² per modality (as Phase 1a), plus cosine distance.
2. **Task:** cross-modal retrieval R@5 (image/speech/sound to text and back), semantic probe accuracy, held-out-category retrieval.
3. **Shared structure:** the Phase 1a shared-code metrics (identity vs category-matched chance, composition, neighbourhood), so compression that destroys cross-modal sharing is visible even if R@5 holds.
4. **Next-concept prediction:** not available until a predictor exists; listed so later phases can add it as a distortion.

## 5. Rate-distortion curves

- Each method gets **at least 5 operating points**, by sweeping its rate knob (β for entropy methods; total budget for fixed-rate methods, e.g. 32, 64, 88, 128, 256 bits).
- **Fixed budget:** at each of 32/64/88/128 bits per item (actual payload), compare distortion against C0 at the nearest point; C0 itself is retrained at each budget so it has a curve, not one point.
- **Fixed quality:** bytes needed to reach (a) 90% and 97% of the continuous B0 R@5, and (b) a reconstruction R² target set from C0 at 88 bits.
- **Summary number:** BD-rate (average byte saving over the overlapping quality range) against C0, separately for reconstruction R² and for R@5, with bootstrap confidence intervals over items and the 3 seeds.
- **Pass rule for a technique:** BD-rate saving with a confidence interval that excludes 0 and is at least 5%, on both the task curve and the reconstruction curve, in arm B. Arm A reported alongside. Shared-code metrics must not fall below C0's by more than their own seed spread; if they do, it is reported as a trade-off, not a pass.

Curves are plotted with payload-only bytes and with payload + amortised overhead at the stated N.

## 6. The ladder

Priority order: **C1, then C2 + C3, then C5.** C4 and C6 after those. C7 last.

### C0: existing tokenizer (reference)

The Phase 1a configuration chosen on validation (expected B4 at 88 bits; whatever Phase 1a selects), retrained at each budget point of section 5. Also the continuous B0 as the quality ceiling.

### C1: shared code + conditional private residuals (priority 1)

Today L3 is per-modality but not conditioned on the shared code. C1 makes the private part a function of the shared part.

- Private quantiser and decoder conditioned on the shared L1/L2 code (FiLM on the residual projection).
- Conditional codebooks: the shared L1 code selects a region of the private codebook. Selection implied by already-transmitted codes costs 0 bits; any explicit selection is counted.
- Compare at equal total bytes: independent per-modality codes (B1-like), shared + unconditional private (C0), shared + conditional private (C1).
- Two uses, reported separately:
  - **Single item:** one modality encoded alone.
  - **Joint group storage:** one shared code per group (image + its captions + speech; clip + its captions) plus per-modality residuals. Rate = bytes per group to reconstruct all its modalities, compared with storing each item separately. This is where sharing should pay if it pays at all.

### C2: product quantisation inside residual levels (priority 2, with C3)

- Split each level's 32-dim code vector into m sub-vectors with their own small codebooks, at equal bits (e.g. 1×1024 vs 2×32 vs 5×4 bits).
- With and without a learned orthogonal rotation before the split (OPQ-style, parameterised by Cayley or Householder; rotation counted in overhead).
- Factorised-L1 variant (idea 7: concepts factorised rather than imposed): L1 as two or three sub-codes, checked with entity and scene probes. Action probes are weak on this data (few action labels in Flickr8k captions, none reliable in Clotho), and this is stated.

### C3: entropy-aware codes (priority 2, with C2)

- Training loss L = L_task + L_recon + β·L_bits, with L_bits = −log₂ p(code) under a learned model; β swept for the curve.
- Entropy models, in order of cost: factorised prior per level; context model conditioned on coarser levels, modality and the shared code; hyperprior (side information coded first, as in HyperVQ, arXiv 2512.07192). Side information counts in the payload.
- Applied to C0 codes and to C2 codes, so "entropy-aware PQ" is C2+C3.

### C4: sparse residuals and zero coding

- A null code per residual level plus a learned gate; masks entropy-coded and counted.
- Reports the fraction of items and positions that use zero, per modality and level.

### C5: temporal prediction (priority 3, **limited by data**)

**The current data cannot test real temporal concepts.** Flickr8k is still images with captions and speech of those captions; Clotho is single clips with captions. Neither has event sequences, event boundaries, or cross-modal time alignment. Results on this data say nothing about predicting what happens next in the world.

What can be tested now:

- **C5a, within-clip predictive coding (audio and speech only).** HuBERT and BEATs tokens are time-ordered pooled windows (about 0.7 s per token for a 22 s clip). Code r_t = z_t − ẑ_t(z_{t−1}, …) with a small causal predictor; compare bytes against coding each token independently. Image tokens are spatial, not temporal, so images are excluded. Text tokens are word order, reported only as a side result.
- Event-boundary preservation cannot be measured on this data (no boundary labels).

What needs new data (separate approval, nothing downloaded now):

- **C5b, event-level and cross-modal temporal coding,** with boundary preservation measured. Candidate: AVE (Audio-Visual Event dataset, arXiv 1803.08842; 4,143 10-second videos, 28 event classes, segment-level labels). Size, licence and source host to be checked and put to the user before any download.

### C6: adaptive precision

- Per-item controller chooses depth (levels used) and positions, trained with a rate-distortion objective using task-aware distortion (retrieval and probe loss, not only reconstruction).
- Controller decisions counted in the payload.
- Note: content that needs exact detail (numbers, names, "telephone number" cases) is nearly absent from this data, so adaptive precision will mostly trade along the semantic axis here.

### C7: combined

- Combine only techniques that passed section 5's rule.
- Leave-one-out ablations of the combination at equal budget.

### Later (after C7, overhead only): model-side compression

Low-rank or shared decoders and codebook compression (idea 8) change overhead, not payload. Reported as overhead bytes against distortion at fixed payload, and only after C7.

## 7. Run plan and compute (estimate, to be replaced by Phase 1a timings)

| Step | Runs (per arm) | Rough GPU time |
|---|---|---|
| C0 curve (5 budgets × 3 seeds) | 15 | 2-3 h |
| C1 (3 variants × 5 points × 3 seeds, single + joint eval) | 45 | 5-7 h |
| C2 (4 splits × ±rotation × 5 points, 1 seed; then 3 seeds for top 2) | ~50 | 5-7 h |
| C3 (3 entropy models × 5 β, 1 seed; then 3 seeds for top) | ~25 | 3-5 h |
| C5a (audio/speech only, 5 points × 3 seeds) | 15 | 1-2 h |

Each stage starts with a quick 1-seed, 2-point check (minutes) before the full curve. Durations are guesses scaled from the pilot's 0.23-0.26 s/step on CPU and must be re-estimated from the Phase 1a GPU logs before asking for approval. Arm A doubles the totals.

## 8. Code changes this will need (not made yet)

- `mncm/coding.py`: container format, `constriction` range coding of indices with each entropy model, byte counting per field.
- `mncm/model.py`: conditional private level (C1), PQ level with optional rotation (C2), gate/null code (C4), causal residual predictor (C5a), depth controller (C6). Existing classes unchanged so Phase 1a stays reproducible.
- `mncm/rd.py`: curve sweeps, fixed-quality search, BD-rate with bootstrap.
- `mncm/evaluate.py`: add joint-group bytes and overhead tables; existing metrics untouched.

## 9. Gates and decisions for the user

1. After the Phase 1a report: approve this phase, or change its priorities.
2. After C1 and C2+C3: which techniques passed; whether to continue to C5a, C4, C6.
3. Before C5b: approve a new dataset (AVE or other), with source, size and licence stated.
4. Before C7: confirm the combination.

No step moves forward automatically.
