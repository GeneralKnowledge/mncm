# MNCM next phase: compression ladder for learned multimodal feature compression (spec only)

Status: **proposal, not approved, nothing runs.** This phase starts only after the Phase 1a report exists and the user approves it. Phase 1a (docs/spec.md v2.2, its ladder, gates and splits) is unchanged by this document.

Version 2, 2026-12-12. v1 came from the user's proposal of 16:11Z (unified compression architecture, ladder C0-C7). v2 applies the user's review of 16:23Z:

| Review point | Change in v2 |
|---|---|
| How C0 reaches every rate (important) | §5.1: exact operating-point grid. Rate changes only by the number of code positions per level (codebook sizes, code dimension and model width fixed), plus a codebook-size check and an entropy-coded C0 reference |
| Interpretable statistical rule (important) | §5.3: per-seed results, mean ± sd, paired hierarchical bootstrap (seeds, then items); pass = BD-rate ≥ 5% with the 95% CI excluding 0; worst-new vs best-C0 reported as an extra robustness flag, not the gate |
| Causal C5a with start-up costs | §6 C5a: closed-loop causal predictor on decoded values; keyframe, predictor state and temporal metadata counted |
| Interaction tests in C7 | §6 C7: best single technique vs full combination vs full minus each component, at equal total bytes |
| What is compressed | §1: cached encoder features, not raw media; described as learned multimodal feature (representation) compression |
| Prior art | §1.1: components are established; HyperVQ is the prior art for C3; no novelty claim before a literature comparison |
| Cross-modal predictive coding | §6 C5c: later item, needs aligned audio-video data and its own approval |

## 1. Question

Phase 1a asks whether shared concept codes carry meaning across modalities. This phase asks a narrower, measurable question on the same data:

> At equal stored bytes, does any compression technique beat the Phase 1a tokenizer (C0) on both reconstruction and task quality, and by how much?

Each technique is tested alone against C0 first. Only techniques that pass are combined (C7).

**What is compressed.** The ladder compresses the cached encoder features (SigLIP2, CLAP, DINOv2, MiniLM, HuBERT, BEATs outputs), not raw images, audio or video. Results are about learned multimodal feature compression, also called representation compression. A positive result does not show a general-purpose media codec, and write-ups must say so.

### 1.1 Prior art and novelty

The components are established: shared/private (conditional) representations, product quantisation with learned rotations (PQ, OPQ), entropy modelling of VQ indices (C3 applies and extends HyperVQ, arXiv 2512.07192, hyperprior entropy modelling for VQ), sparse residual quantisation, predictive coding, and rate-distortion optimised adaptive precision. What may be distinctive is their interaction: conditional cross-modal sharing, joint group storage, predictive residuals and task-aware rate allocation in one system. No novelty claim is made for that combination until a literature comparison has been done; that comparison is a task before any write-up.

## 2. Fixed from Phase 1a (not changed here)

- Frozen encoder features exactly as cached in Phase 1a (same encoders, same revisions, same fp16 store, same 32-token adapters input). No re-extraction.
- Same splits: Flickr Karpathy split by image id; Clotho 2000 dev train / official validation for selection / official evaluation for final numbers only; the 1,839 unused dev clips stay unused. Held-out categories horse, skateboard, surf, rain, door, birds stay held out.
- Same arms: A (pre-aligned) and B (unaligned). Arm Bq only if Phase 1a shows it matters.
- Same evaluation code (`mncm/evaluate.py`) for retrieval, probes, reconstruction, shared-code metrics and robustness. New metrics are additions, not replacements.
- Seeds: 3 (0, 1, 2) for every configuration that reaches comparison. The statistical rule for this phase is §5.3; Phase 1a keeps its own rule.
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

Fixed-length codes (C0) are also stored through the same container, so headers are charged equally.

Two entropy-coded byte counts are reported, because they differ a lot at these sizes: **per-item** (each item its own range-coded stream, so any item can be decoded alone) and **streamed** (all items of a split in one stream, bytes divided by the item count). The range coder writes 32-bit words, so per-item coding of an ~11-byte payload loses about 2-4 bytes to word padding; in the tooling self-test a skewed source with a 6.8-byte ideal payload cost 10.9 bytes per item but 6.8 bytes streamed. Curves use per-item bytes as the primary rate (random access is what a concept store needs); streamed bytes are shown alongside.

Two rate scopes are reported for every method, because Phase 1a's 88 bits cover only the shared levels L1+L2:

- **Shared payload:** bytes for the levels used for retrieval and probes (L1+L2 in C0).
- **Full payload:** bytes for everything needed to reconstruct the features, including the modality-specific L3 and any residuals.

Task curves use the shared payload; reconstruction curves use the full payload. A method that moves information between shared and private parts is shown on both.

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

### 5.1 How C0 reaches every rate (reference curve)

C0's rate is changed in one way only: **the number of code positions per level**. Codebook sizes (K1 = 256, K2 = K3 = 1,024), code dimension (c = 32), model width (d = 256), adapters, losses and training schedule stay as in Phase 1a. Each point is a separately trained model (3 seeds each). Rates are raw index bits; the actual container bytes (§3.1) are what the curves use.

Shared-payload points (task curves; no L3, as in B4 −L3):

| Point | ℓ1 | ℓ2 | Raw bits (L1 + L2) |
|---|---|---|---|
| S1 | 1 | 2 | 8 + 20 = 28 |
| S2 | 1 | 4 | 8 + 40 = 48 |
| S3 | 1 | 8 | 8 + 80 = **88** (Phase 1a) |
| S4 | 1 | 16 | 8 + 160 = 168 |
| S5 | 1 | 32 | 8 + 320 = 328 |

(Position counts must divide the adapter's 32 slots, because each level upsamples back to 32 slots by repetition; 12 and 24 positions from the first draft are not possible without changing the model, so the grid uses 2/4/8/16/32.)

Full-payload points (reconstruction curves; ℓ1 = 1, ℓ2 = 8, L3 varied, per-modality L3 as in Phase 1a):

| Point | ℓ3 | Raw bits (88 + L3) |
|---|---|---|
| F1 | 0 | 88 |
| F2 | 4 | 128 |
| F3 | 8 | 168 |
| F4 | 16 | 248 |
| F5 | 32 | **408** (Phase 1a B4) |

Pooling to ℓ positions uses the same pooling as Phase 1a, so only the position count changes. Two further references, each 1 seed first and 3 seeds if they matter:

- **Codebook-size check:** at ℓ2 = 8, K2 ∈ {256, 1,024, 4,096} (72, 88, 104 bits). If this mechanism gives a better curve than position count at the same bits, the better of the two becomes the C0 reference, chosen on validation and stated before any technique is compared.
- **C0-ec (entropy-coded C0):** the trained C0 codes coded with a factorised prior and no retraining. This shows the free gain from entropy coding. C3 and anything containing entropy coding must beat C0-ec, not just fixed-length C0.

Other methods are compared at these rates. Where their own points fall in between, both curves are interpolated in log rate (piecewise cubic, as for BD-rate); there is no extrapolation beyond the overlapping range.

### 5.2 Curves

- Each method gets **at least 5 operating points**, from its own rate knob (β for entropy methods, positions or sub-codebooks for fixed-rate methods), spanning roughly the C0 range.
- **Fixed budget:** distortion at the C0 grid rates (28 to 328 bits shared; 88 to 408 full).
- **Fixed quality:** bytes needed to reach (a) 90% and 97% of the continuous B0 R@5, and (b) the reconstruction R² of C0 at F3 and F5.
- **Summary number:** BD-rate (average byte saving over the overlapping quality range) against the C0 reference, separately for R@5 and reconstruction R².

Curves are plotted with payload-only bytes and with payload + amortised overhead at the stated N.

### 5.3 Statistics and pass rule

Reported for every method and operating point:

- each seed's result;
- mean and standard deviation over seeds;
- BD-rate against C0 with a 95% interval from a **paired hierarchical bootstrap**: each replicate resamples the 3 seeds of each method with replacement (seeds are independent across methods), then resamples evaluation items with replacement using **the same item draw for both methods** (paired), then recomputes both curves and the BD-rate. 10,000 replicates. Per-item quantities are the retrieval hit at rank 5 and the per-item reconstruction error, so curves can be recomputed from resampled items.

**Pass rule for a technique:** mean BD-rate saving of at least 5% with the 95% interval excluding 0, on both the task curve and the reconstruction curve, in arm B. Arm A reported alongside.

**Extra robustness flag (not the gate):** whether the new method's worst seed beats C0's best seed at each operating point. Reported as "robust across seeds: yes/no".

Shared-code metrics (§4 item 3) must not fall below C0's by more than C0's own seed spread; if they do, the result is reported as a trade-off, not a pass.

Three seeds are too few to describe the full spread of training outcomes; the interval covers item noise well and seed noise only roughly, and reports say this. If a technique's interval straddles the 5% line, one pre-declared extension to 5 seeds for that technique and C0 is allowed, once; the result after that stands.

## 6. The ladder

Priority order: **C1, then C2 + C3, then C5.** C4 and C6 after those. C7 last.

### C0: existing tokenizer (reference)

The Phase 1a configuration chosen on validation (expected B4 at 88 bits; whatever Phase 1a selects), retrained at each operating point of §5.1 (shared points S1-S5, full points F1-F5). Also the continuous B0 as the quality ceiling.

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

- **C5a, within-clip causal predictive coding (audio and speech only).** HuBERT and BEATs cached tokens are time-ordered pooled windows (about 0.7 s per token for a 22 s clip).
  - It works on the cached token sequence through a per-token projection, **not** through the Phase 1a Perceiver adapter, which mixes all time steps and so is not causal.
  - Closed loop, using only decoded past values: ẑ_t = f(z̃_{t−1}, z̃_{t−2}, …), r_t = z_t − ẑ_t, r̃_t = Q(r_t), and the decoder outputs z̃_t = ẑ_t + r̃_t. The encoder runs the same predictor on decoded values, so encoder and decoder never drift apart. f is a small causal network (causal convolution or GRU).
  - Counted in the payload: the first frame (keyframe) coded on its own, any periodic keyframes, sequence length and frame rate if not fixed, and a reset flag if used. The predictor's parameters go in shared overhead. Its running state is rebuilt from decoded values, so it costs no bits, and this is checked by decoding from the bitstream alone.
  - Baseline at equal bytes: the same tokens coded independently with the same quantiser (every frame a keyframe). Bytes are reported per clip and per second.
  - Image tokens are spatial, not temporal, so images are excluded. Text tokens follow word order and are reported only as a side result.
- Event-boundary preservation cannot be measured on this data (no boundary labels).

What needs new data (separate approval, nothing downloaded now):

- **C5b, event-level temporal coding,** with boundary preservation measured. Candidate: AVE (Audio-Visual Event dataset, arXiv 1803.08842; 4,143 10-second videos, 28 event classes, segment-level labels). Size, licence and source host to be checked and put to the user before any download.
- **C5c, cross-modal predictive coding (later, separate approval).** Predict one stream from its own past and the other modality: r_audio,t = z_audio,t − f(z̃_audio,<t, z̃_shared,t), where the shared code comes from the time-aligned video (and the reverse, video from audio). This joins C1 (cross-modal sharing) and C5 (temporal prediction): the audio residual should shrink if the video already predicts the broad event. Flickr8k and Clotho have no aligned audio-video pairs, so this needs data such as AVE and is not part of the current ladder.

### C6: adaptive precision

- Per-item controller chooses depth (levels used) and positions, trained with a rate-distortion objective using task-aware distortion (retrieval and probe loss, not only reconstruction).
- Controller decisions counted in the payload.
- Note: content that needs exact detail (numbers, names, "telephone number" cases) is nearly absent from this data, so adaptive precision will mostly trade along the semantic axis here.

### C7: combined

- Combine only techniques that passed §5.3.
- Compared at equal total bytes (same §3 accounting): the best single technique, the full combination, and the full combination with each component removed in turn.
- The combination passes only if it beats the best single technique under §5.3, not just C0. Containing several passing parts is not enough, because techniques can interfere (an entropy model may already capture most of what sparse zero coding saves).
- Each removed component's contribution is reported as its BD-rate change when removed, so overlaps between components are visible.

### Later (after C7, overhead only): model-side compression

Low-rank or shared decoders and codebook compression (idea 8) change overhead, not payload. Reported as overhead bytes against distortion at fixed payload, and only after C7.

## 7. Run plan and compute (estimate, to be replaced by Phase 1a timings)

| Step | Runs (per arm) | Rough GPU time |
|---|---|---|
| C0 curve (5 shared + 4 extra full points × 3 seeds) + codebook check + C0-ec | ~33 | 3-5 h |
| C1 (3 variants × 5 points × 3 seeds, single + joint eval) | 45 | 5-7 h |
| C2 (4 splits × ±rotation × 5 points, 1 seed; then 3 seeds for top 2) | ~50 | 5-7 h |
| C3 (3 entropy models × 5 β, 1 seed; then 3 seeds for top) | ~25 | 3-5 h |
| C5a (audio/speech only, 5 points × 3 seeds) | 15 | 1-2 h |

Each stage starts with a quick 1-seed, 2-point check (minutes) before the full curve. Durations are guesses scaled from the pilot's 0.23-0.26 s/step on CPU and must be re-estimated from the Phase 1a GPU logs before asking for approval. Arm A doubles the totals.

## 8. Code

Built (2026-12-13), new files only, Phase 1a code untouched; nothing has run on real data:

- `mncm/compress/coding.py`: container (header, varint length), fixed-length packing, factorised range coding (`constriction`), decode round-trip check, streamed bytes.
- `mncm/compress/rd.py`: BD-rate (monotone cubic in log rate), paired hierarchical bootstrap, §5.3 pass rule, worst-vs-best seed flag. `selftest.py` checks both on synthetic data.
- `mncm/compress/train_c0.py` (a C0 grid point = Phase 1a trainer with other position counts), `eval_c0.py` (per-item hits, reconstruction, bytes), `rd_c0.py` (tables and BD-rate), `scripts/run_c0_grid.sh` (refuses to run unless `MNCM_APPROVED=c0-grid`). Smoke-tested end to end on the smoke data.

Still to build when the phase is approved:

- Context and hyperprior entropy models (C3) in `mncm/compress/coding.py`.
- New model classes in `mncm/compress/` (not `mncm/model.py`): conditional private level (C1), PQ level with optional rotation (C2), gate/null code (C4), causal residual predictor (C5a), depth controller (C6). Existing classes unchanged so Phase 1a stays reproducible.
- Fixed-quality search (bytes needed to reach a target) in `mncm/compress/rd.py`.
- Joint-group bytes (C1) in `eval_c0.py`; `mncm/evaluate.py` stays untouched.

## 9. Gates and decisions for the user

1. After the Phase 1a report: approve this phase, or change its priorities.
2. After C1 and C2+C3: which techniques passed; whether to continue to C5a, C4, C6.
3. Before C5b or C5c: approve a new dataset (AVE or other), with source, size and licence stated.
4. Before C7: confirm the combination.
5. Before any write-up: a literature comparison for the combined system (§1.1).

No step moves forward automatically.
