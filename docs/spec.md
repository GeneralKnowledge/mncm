# Multimodal Next-Concept Modeling (MNCM): design and Phase 1 spec

**Version 2.2, 2026-12-12.** v2.1 plus the pre-flight decisions after the pilot (§0.2). v1 is kept as `spec-v1.md`.
Status: **full Phase 1a approved** (2026-12-12, after the pilot report) subject to the v2.2 pre-flight changes: downloads, feature caching, the full ladder and evaluation. No automatic progression to Phase 2.
Kept separate from GeneralKnowledge/1060. Moves to a new `GeneralKnowledge/mncm` repo once this spec is agreed.

### §0.2 Pre-flight changes in v2.2 (after the pilot)

| Item | Decision |
|---|---|
| L1 codebook size | **K1 = 256** by default; 1,024 kept as an ablation (B4K1024) |
| Shared-level payload | 1 × 8 + 8 × 10 = **88 bits** per item. B0-budget now matches 88 bits exactly (8 dims × 11 bits scalar; 8 sub-vectors × 2,048 centroids PQ), with zero per-item overhead and shared tables reported separately |
| Code space | Factorised codes: P_k projects to a 32-dim space that is l2-normalised; nearest neighbour by cosine; EMA codebooks with dead-code restart (the pilot's first VQ collapsed to 4 codes) |
| Continuous warm-up | Every quantised rung (B1–B4 and ablations) trains its **own** objective for the first 10% of steps with quantisation off (B2: reconstruction; B3: + contrastive; B4/B1: + cross-reconstruction). Model selection only among quantised checkpoints |
| Balanced codebook initialisation | During the second half of warm-up, code-space vectors are collected per modality; at the switch every shared codebook is initialised by spherical k-means++ on a reservoir with **the same number of vectors from every modality** (up to 4,096 each); per-modality codebooks from their own modality. Fixes the pilot's first-batch, single-modality initialisation |
| CLAP audio | Deterministic centre crop of 10 s |
| Feature storage | fp16, packed per encoder (N × T × D, T ≤ 32 tokens), kept in memory in fp16 and cast per batch |
| Clotho splits | 2,000 development clips (seed 0) for training; **official validation (1,045) for model selection**; **official evaluation (1,045) for final testing**; remaining 1,839 development clips unused. Mirror names mapped explicitly: train→development, validation→validation, test→evaluation, and checked against the official Zenodo CSVs on the run machine |
| Held-out categories | horse, skateboard, surf, rain, door, birds, with aliases fixed in code (`mncm/categories.py`), e.g. surf = surf/surfs/surfer/surfers/surfing/surfboard/surfboards |
| Arm B sound encoder | **BEATs_iter3, pre-trained** (not the AudioSet fine-tuned checkpoints), from the official Microsoft link; URL, size, SHA-256, checkpoint config and code revision (microsoft/unilm 31c5b904) recorded |
| Seed rule | Three seeds (0, 1, 2) for B0, B1 and the two best shared configurations per arm, chosen on validation only; all seeds reported |
| Gate arithmetic | "Beats" = the shared configuration's worst seed is better than the baseline's best seed |
| Honesty rule | The ladder is pre-registered. If shared codes stay modality-separated, that is the result; no extra tuning toward a desired outcome |

Clotho file names: 4 names are reused across official splits for different recordings (different audio and captions): two shared by validation and evaluation, one by development and validation, one by development and evaluation. Clotho group ids are therefore `clotho:<official split>/<stem>`, and the run checks the manifest against the official validation and evaluation lists (1,045 each).

Known data limitation: the Clotho mirror stores audio at 16 kHz (the official release is 44.1 kHz). BEATs and HuBERT run at 16 kHz anyway; CLAP (48 kHz) sees upsampled 16 kHz audio, which is recorded in the feature metadata.

### §0. Amendments in v2.1 (second review)

| Review point | Change |
|---|---|
| Multi-positive contrastive learning | All items from the same source image or clip are positives for each other, never negatives; hard negatives exclude them too (§4.3) |
| Stricter budget comparison | Exact bit accounting (90 in v2.1, 88 from v2.2) incl. overhead, same candidate pools, retrieval before and after compression, B0 given the same adapters as B4, separate parameter and compute accounting (§4.5) |
| Clotho validation split | Dev 3,839 → 2,000 train / 400 validation / 1,439 unused; official eval 1,045 untouched until final measurements. Same rule for the Flickr8k test split (§4.4) |
| Licences in the manifest | Per-source licences recorded per item in the data manifest (§4.4) |
| Code usage vs semantics | Category-matched chance baseline for code overlap, and reported counter-examples (§4.6) |
| Position embeddings | Shared and modality-independent (§3.1) |

### What changed from v1 (v2)

| Review point | Change in v2 |
|---|---|
| 1. What "sharing an L1 code" means | Three measured levels: code identity, code composition, semantic neighbourhood (§4.6) |
| 2. Data doesn't test modalities equally | Claims per dataset made explicit. **Clotho subset moved into 1a.** Splits by image or clip identity, plus held-out semantic categories (§4.4) |
| 3. Arm B baselines | Baseline ladder B0–B4, starting from **continuous projection, no quantisation**. Sentence encoder is arm B's primary text encoder; Qwen is a second experiment (§4.2, §4.5) |
| 4. Losses can work against each other | Modality adversary is now an ablation, not default. Reconstruction and retrieval reported separately. Hard negatives within a semantic category (§4.3) |
| 5. Pass gates | All primary gates are comparative against B0/B1, with budget-matched continuous baselines and 3 seeds. Corruption robustness added (§4.7) |
| 6. Hierarchy undefined | Defined mathematically, with answers to the slot and codebook questions. Single-L1-code variant is now primary (§3.1) |
| 7. Compute estimates | 500-example pilot first. One encoder loaded at a time. Full metadata cached (§4.8) |
| 9. Decisions | Adopted your recommendations (§7) |

## 1. The question that drives the project

> Can a model learn a compact, shared representation of an event that is sufficient to predict what happens next across multiple modalities?

Phase 1 tests the first half: **can a hierarchical, quantised representation keep shared meaning across modalities at its coarse levels, while finer levels keep enough modality-specific detail to reconstruct the input, and does it do this better than plain learned projections?**

Two claims are kept apart throughout:
- **Alignment preserved** (arm A, pre-aligned encoders). Hierarchical quantisation keeps a shared space that already exists.
- **Concepts learned** (arm B, unaligned encoders, measured against B0/B1). The shared hierarchy adds something that small adapters plus ordinary contrastive learning don't. This is the interesting result.

## 2. Related work (verified 2026-12-12)

| Work | What it does | What it proves for us | What it does not do |
|---|---|---|---|
| **NCM** (Kumbong et al., Stanford + Together AI, [arXiv 2610.14162](https://arxiv.org/pdf/2610.14162)) | Text only. Multiscale residual VQ-VAE (8–32 levels, 4K–8K codebooks); ~100M generator predicts levels in order, all positions of a level in one pass; nested dropout. | Coarse-to-fine parallel generation works for text: 21x faster than DUO on LM1B, 31x faster than diffusion on XSum at similar ROUGE. | No multimodality. Coarse levels are learned, not semantic by construction. Tokenizer trained separately. Reconstruction errors can change entities and numbers. |
| **Emu3** (BAAI, [arXiv 2409.18869](https://arxiv.org/pdf/2409.18869), later in Nature) | Plain next-token prediction over discrete text, image and video tokens. | One objective over discrete multimodal tokens can do understanding and generation. | Flat tokens, no hierarchy, no shared semantic codes. |
| **LatentLM** (Sun et al., Microsoft, [ICML 2026](https://proceedings.mlr.press/v306/sun26c.html)) | Causal transformer over discrete text plus continuous VAE latents (σ-VAE), next-token diffusion. | Continuous latents beat VQ tokens when scaling; argument for continuous fine detail. | No shared concept space. |
| **LongCat-Next** (Meituan, [arXiv 2603.27538](https://arxiv.org/abs/2603.27538), [weights, MIT](https://huggingface.co/meituan-longcat/LongCat-Next)) | Native text/vision/audio model on one AR objective; dNaViT = semantic-aligned encoder + residual VQ. | Semantically aligned residual-VQ visual tokens can reach strong understanding. | Per-modality tokens, no shared coarse codes, no next-concept levels. |
| **CodeBind** (Chen, Li, Han, [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.987/)) | Shared codebook (semantics) + modality-specific codebooks (detail) across 9 modalities, bridged without full pairing. | The shared/specific split works for alignment. **Closest prior art to Phase 1.** | Single level, alignment only; no hierarchy, no generation, no prediction. |

**Where MNCM is new:** a shared *multi-level residual* code across modalities, used for NCM-style parallel coarse-to-fine *prediction*, with time as its own axis. Phase 1 is framed as "does the CodeBind-style split survive being made hierarchical and residual, and does it beat continuous baselines?", not as a new alignment method.

## 3. Architecture

```
 image        text        speech        sound
   │            │            │             │
 frozen encoders (one loaded at a time; features cached)
   │            │            │             │
 adapter A_m: encoder tokens -> S = 32 slots in a common space R^d (d = 256)
   └────────────┴─────┬──────┴─────────────┘
          multiscale residual VQ (§3.1)
   L1 meaning   : ℓ1 = 1 (or 2) positions, codebook C1 (K1 entries), SHARED
   L2 structure : ℓ2 = 8 positions,        codebook C2 (K2 entries), SHARED
   L3 detail    : ℓ3 = 32 positions,       codebook C3^m per modality
                      │
   feature decoder G_m(z^(k)) -> modality m's pooled encoder features
                      │
   Phase 2+: Next-Concept Transformer predicts L1 for all future positions and
   modalities in one pass, then L2, then L3 (NCM schedule)
```

### 3.1 The hierarchy, defined

For an item x of modality m:

- Slots: h = A_m(F_m(x)) ∈ R^{S×d}, where F_m is the frozen encoder and S = 32.
- Residual start: r^(0) = h.
- For each level k = 1, 2, 3:
  - u_k = normalise(P_k(pool_k(r^(k−1)) + pos_k)) ∈ R^{ℓ_k×c}, c = 32 (v2.2). pool_k is fixed area pooling from S to ℓ_k positions (as NCM and VAR downsample), P_k a learned linear map, pos_k the shared position embeddings.
  - e_k[j] = argmax_{c ∈ C_k} ⟨u_k[j], c⟩ over unit-norm codewords (= nearest neighbour on the sphere), with a straight-through estimator.
  - D_k(e_k) = U_k(W_k e_k) ∈ R^{S×d}, where W_k: R^c → R^d is a learned linear map and U_k is fixed upsampling back to S slots.
  - r^(k) = r^(k−1) − D_k(e_k).
- Cumulative reconstruction: **z^(k) = Σ_{i=1..k} D_i(e_i)**, which is also h − r^(k).
- Feature decoder: x̂^(k) = G_m(z^(k)) predicts the pooled encoder features of x.

Answers to your questions:

| Question | Answer in v2 |
|---|---|
| Are L2 codes residuals of L1? | Yes. L2 quantises r^(1) = h − D_1(e_1), and L3 quantises r^(2). Nothing is pooled independently. |
| One codebook per slot, or shared across slots? | One codebook per level, shared by all positions of that level. C1 and C2 are shared across modalities. C3 is one per modality. |
| Are positions interchangeable? | No. Each position carries a learned position embedding before quantisation, so with ℓ1 = 2, position 1 and position 2 can take different roles. **The position embeddings, P_k, W_k, U_k and the C1/C2 codebooks are shared and modality-independent**, so nothing at the shared levels carries a modality tag. Only the adapters A_m, the L3 codebooks and the decoders G_m are per modality (leakage through A_m is what the modality probe measures). Metrics are reported both ordered and as multisets (§4.6). |
| Different numbers of active slots per modality? | None in Phase 1. Every modality uses the same ℓ_k, and short inputs (text) are padded inside the adapter. Variable length waits for the time axis in Phase 2. |
| Single code baseline? | Yes. **ℓ1 = 1 is the primary configuration** because it is easiest to interpret, and ℓ1 = 2 is the variant. |

Sizes (v2.2): K1 = 256 (1,024 as ablation); K2 = 1,024; K3 = 1,024 per modality. Codebooks use EMA updates with dead-code restart, and are initialised from a balanced reservoir at the end of warm-up (§0.2).

Representation budget per item (v2.2): L1+L2 at ℓ1 = 1, K1 = 256, K2 = 1,024 = 8 + 8 × 10 = **88 bits**. This number is used for budget-matched baselines (§4.5). (The K1 = 1,024 ablation carries 90 bits and is reported with that figure.)

**Designed for CPU inference from day one:** codes are small integers, a level is a table lookup plus a small linear map, and the adapters are small. A later Phase 2 predictor can run on the laptop CPU or the iPhone without a large continuous latent model.

## 4. Phase 1 spec

### 4.1 Approach

Frozen pretrained encoders with cached features. Only adapters, the residual VQ, feature decoders and projection heads are trained (~5–30M parameters), on cached tensors. Pixel and waveform decoders are deferred to Phase 3.

### 4.2 Encoders

| Modality | Arm A (pre-aligned) | Arm B (unaligned) |
|---|---|---|
| Image | SigLIP 2 base image tower (`google/siglip2-base-patch16-224`) | DINOv2 (`facebook/dinov2-small`; base if the pilot allows) |
| Text | SigLIP 2 text tower and CLAP text tower, concatenated | **Sentence encoder first** (`sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0); Qwen3-0.6B mean-pooled hidden states as a second experiment |
| Speech | HuBERT base (`facebook/hubert-base-ls960`) | same HuBERT |
| Environmental sound | CLAP audio tower (`laion/clap-htsat-unfused`), deterministic 10 s centre crop | **BEATs_iter3 pre-trained** (official Microsoft checkpoint, not the AudioSet fine-tuned variants) |

Two notes:
- **Speech is unaligned in both arms.** No small, open speech encoder shares a space with SigLIP text, so speech↔text is always a test of whether alignment is learned.
- **Arm B audio must not be AudioSet-label supervised.** A supervised AST would bring label semantics in through the back door.

### 4.3 Losses

Default model (B4 in §4.5):
1. **Reconstruction**, per level: ‖G_m(z^(k)) − f_m‖² for k = 1, 2, 3, with NCM-style nested dropout (training randomly stops at L1 or L2).
2. **Multi-positive contrastive loss** on L1+L2 (z^(2), pooled), cross-modal, temperature learned. Each item carries a **group id** = its source image (Flickr8k) or source clip (Clotho). For an anchor, every other-modality item in the batch with the same group id is a positive (an image has up to 5 caption and 5 recording positives), and the loss is the mean over positives of −log softmax, as in SupCon. Items with the same group id are never negatives, also not within a modality. Batches sample groups, then 1–2 items per modality per group, so positives appear in every batch.
3. **Hard negatives within a category.** Each batch is built so that roughly a quarter of the items share a coarse semantic category with another item (both "dog" images, for example), using noun categories from the captions (§4.4); a hard negative must come from a *different* group. This pushes the model to keep two different dog events apart, not just dogs apart from cats.
4. **Cross-reconstruction**: decode modality m′'s features from modality m's L1+L2 (z^(2)) plus a learned modality query. This is the small version of "predict one modality from another".
5. VQ commitment and codebook losses (standard).

As an ablation only: a modality adversary on L1 (gradient reversal, weight swept 0 / 0.1 / 0.3).

Loss weights are fixed in the pilot and then frozen for all arms and seeds.

### 4.4 Data

| Set | Source (checked 2026-12-12) | Size | Licence | What it genuinely tests |
|---|---|---|---|---|
| Flickr8k images + spoken captions | HF mirror [`deep9539/flickr-audio-image`](https://huggingface.co/datasets/deep9539/flickr-audio-image): 8,091 images (1.12 GB), 40,000 spoken captions (5.29 GB), plus an image↔audio id table. 8,000 images have audio. Utterance `<image>_<n>` reads caption n. | 6.4 GB | Mirror states none. Original spoken captions: CC BY-SA 4.0 ([MIT SLS](https://sls.csail.mit.edu/downloads/flickraudio)). Images: Flickr8k research-use terms (UIUC). | Image↔text: visual–linguistic alignment. Speech↔text: speech–linguistic alignment. |
| Flickr8k written captions (all 5 per image) | `captions.txt` in [`shivangibithel/Flickr8k`](https://huggingface.co/datasets/shivangibithel/Flickr8k) (the image mirror above has only one caption per image) | ~3 MB | Same Flickr8k terms; the mirror's "apache-2.0" label is the uploader's, not authoritative | — |
| Clotho subset | HF mirror [`gijs/clotho`](https://huggingface.co/datasets/gijs/clotho): 3,839 dev + 1,045 eval clips, 5 captions each. Phase 1a uses **~2,000 dev clips for training (~1.4 GB) and the 1,045 eval clips for test (0.76 GB)**, about 15,000 sound–caption pairs. | ~2.2 GB | Audio from Freesound under CC licences; caption licence to confirm on the official Zenodo record before download | Sound↔text: environmental audio–linguistic alignment. |
| (bridging, no extra data) | — | — | — | Image↔sound, never directly paired: does the shared code generalise across indirectly paired modalities? |

Total Phase 1a download: **~8.6 GB** of data and **~3–4 GB** of encoder weights.

**Splits:**
- Flickr8k is split by **image identity**: all 5 captions and 5 recordings of a test image stay in test. The standard 6,000 / 1,000 / 1,000 image split is used, restricted to the 8,000 images with audio.
- Clotho is split by **clip identity**, so all 5 captions of a clip stay together (v2.2): **2,000 development clips for training** (seed 0, list saved), **official validation 1,045 clips for model selection**, **official evaluation 1,045 clips untouched until final measurements**, 1,839 development clips unused.
- Flickr8k follows the same rule: model choice and early stopping use the 1,000-image validation split only; the 1,000 test images are untouched until final measurements.
- The pilot uses training and validation items only.
- **Data manifest**: one row per item with source, group id, split, and licence: Flickr8k images (Flickr8k research terms, UIUC), written captions (Flickr8k terms), spoken captions (CC BY-SA 4.0, Flickr Audio Caption Corpus), Clotho audio (the clip's own Freesound licence), Clotho captions (Tampere University licence, mainly non-commercial with attribution, per the Zenodo record). The mirrors' own licence labels are recorded but not trusted.
- **Held-out semantic categories (fixed in v2.2):** *horse, skateboard, surf* (Flickr8k), *rain, door* (Clotho) and *birds* (both, so one bridging category is held out on both sides), with aliases in `mncm/categories.py`. Every group whose captions mention one is removed from training. The category-OOD test set is those groups from the train and test splits (never trained on); OOD groups in the validation split are not used at all.
- Category labels for hard negatives and the semantic probe come from caption nouns (a fixed list of ~40 nouns), and are never used as a training target in the main losses.

### 4.5 Baseline and ablation ladder

All rungs use the same cached features, adapters, data and seeds.

| Rung | Model | Answers |
|---|---|---|
| **B0** | Frozen features + **the same adapters A_m and pooling as B4** + projection, multi-positive contrastive, **no quantisation**. B0-lin (linear projection only) reported alongside | How far ordinary contrastive learning gets with equal adapter capacity |
| **B0-budget** | B0's vectors compressed to exactly 88 bits per item (below) | Whether the hierarchical structure makes the same bits more useful |
| **B1** | Adapters + **independent per-modality VQs** (same hierarchy, nothing shared) | Does sharing matter? |
| **B2** | Shared L1/L2 VQ, reconstruction only, **no contrastive** | Does sharing alone create alignment? |
| **B3** | Shared VQ + contrastive | |
| **B4** | Shared VQ + contrastive + cross-reconstruction (default) | |
| B4+adv | B4 + modality adversary (swept) | Ablation |
| B4 ℓ1=2 | Two L1 positions | Ablation |
| B4 −L3 / +L3 | With and without the modality-specific level | Does L3 restore detail without hurting shared meaning? |

**Budget accounting (B0-budget vs B4):**
- Per-item storage is exactly 88 bits for both (v2.2), counting everything stored per item: B4 = 1×8 + 8×10 bits of code indices. B0-budget-sq = a learned linear map to 8 dims with 11-bit uniform scalar quantisation per dim, using fixed per-dimension ranges (0.1/99.9 percentiles) from training data, so no per-item scale is stored; B0-budget-pq = 8 sub-vectors of the 128-d embedding × 2,048-entry codebooks (11 bits each), the most like-for-like. Both report 0 bits of per-item overhead.
- Shared tables (codebooks, ranges, PQ codebooks) are model parameters, not per-item storage, and are reported in parameter accounting.
- Identical held-out candidate pools and queries for every rung.
- Retrieval is reported for B0 **before** compression (continuous, also the 8-dim map before quantisation) and **after** (88 bits), and for B4 on z^(1)/z^(2) vectors and on codes only.
- A separate table gives, per rung: trainable parameters, shared-table size, encode FLOPs and CPU latency per item, and retrieval cost per query. A win only counts if it doesn't come from a bigger adapter or decoder.

### 4.6 What "sharing a code" means: three levels

All on held-out pairs, for every modality pair (image–text, speech–text, image–speech, sound–text, image–sound bridging):

| Level | Measure | Notes |
|---|---|---|
| **Code identity** | P(paired items select the same L1 code), per position; also over the L1+L2 tuple. Normalised against the chance rate from each modality's own code frequencies. | Strongest condition, not the only definition of success |
| **Code composition** | Similarity of code multisets: Jaccard and weighted overlap over L1+L2 codes, ordered and unordered; NMI between the modalities' L1 assignments | Catches "same codes, different order" and partial overlap |
| **Semantic neighbourhood** | Cross-modal retrieval R@1/R@5/R@10 and median rank using (a) z^(1) and z^(2) vectors, (b) code-overlap scoring only | Catches "different codes, same meaning" |

**Code usage is not shared semantics.** A code used by two modalities may stand for different things in each, and equivalent items may use different codes. So, in addition:
- **Category-matched chance:** for each held-out paired example, code identity and composition overlap are compared with randomly matched examples from the **same broad category** in the other modality (dog image vs a random dog caption from another group). The headline number is paired overlap minus category-matched overlap, with a bootstrap confidence interval. Overlap that only reflects the category does not count as shared semantics.
- **Counter-examples:** for the most cross-modal codes, report samples where the code is shared across modalities but the underlying events differ (different groups and different categories), with a rate per code.

Plus **codebook diagnostics**: usage perplexity, % of codes used, and per-code frequency distributions by modality (the share of codes used by ≥2 modalities, and how evenly). A "concept card" for each of the top L1 codes lists its nearest images, captions, spoken captions and sound clips, for a human check.

### 4.7 Measurements and acceptance (comparative)

| Measurement | Requirement |
|---|---|
| Cross-modal retrieval | B3/B4 at L1+L2 vs **B0-budget** and **B1**: better than both, and the gap larger than the seed spread. Also reported against unconstrained B0 (not expected to be beaten; the gap is reported) |
| Shared code usage | Share of codes used by multiple modalities, plus per-code frequency distributions; B4 vs B1 (where it is zero by construction) and B2. Reported as usage only; semantic claims rest on the category-matched overlap and retrieval |
| Shared semantics | Paired code overlap minus category-matched chance (§4.6), with confidence intervals, plus counter-example rates |
| Modality leakage | Linear probe for modality on z^(1), z^(2), z^(3), **alongside** a semantic-category probe on the same vectors. Wanted: the semantic probe stays high while the modality probe falls from L3 to L1. No near-chance requirement |
| Reconstruction | Feature reconstruction (cosine, R² vs mean predictor) at each level k = 1, 2, 3 per modality, reported separately from retrieval. L3 must restore detail: z^(3) recon ≫ z^(2), with L1+L2 retrieval no worse than without L3 |
| Quantisation benefit | B4 vs B0-budget at the same 88 bits on retrieval and the semantic probe |
| Generalisation | Everything above on (a) held-out image/clip identities and (b) the held-out categories |
| Fine distinctions | Within-category retrieval (dog image → its own caption among only dog captions) |
| Robustness | Corrupted inputs: speech + noise at 10 and 0 dB SNR; image centre-crop 60% and downscale to 64 px; text with 15% word dropout. Measured: L1 identity and composition agreement between clean and corrupted, and retrieval of the clean partner |
| Stability | B0, B1 and the best two shared configurations repeated with **3 seeds**; mean ± spread reported |

**Phase 2 is justified only if** (gate arithmetic: worst seed better than the baseline's best seed) the shared hierarchy (B3/B4) beats B0-budget and B1 on retrieval and semantic probes in arm B, beyond seed spread, on held-out identities *and* held-out categories, without giving up per-level reconstruction. Arm A alone passing means "alignment preserved", and that is how it would be reported.

### 4.8 Pilot first (500 examples)

Before any full run:
- 500 Flickr8k triples (100 images × 5) and 500 Clotho pairs (100 clips × 5).
- Encoders cached **one at a time**: load, run, write features, unload. Records throughput, peak RAM/VRAM and disk per encoder.
- Each cache file stores metadata: model id + exact HF revision hash, preprocessing (resize, crop, sample rate, max audio length, chunking, padding), feature layer and pooling, dimensions, dtype, library versions, data source revisions and the split file hash.
- Trains B0 and B4 for a few hundred steps to time training and check that losses move.
- Output: a short pilot report with measured numbers and the extrapolated full-1a cost, before anything bigger starts.

**Where it runs:** the pilot can run in a cloud session on CPU (4 cores, 15 GB RAM; Hugging Face is reachable). That means no laptop queue and no laptop Python setup. The laptop needs care: PyTorch is dropping Pascal (no CUDA 12.6 wheels from PyTorch 2.15, [notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)), so the 1060 needs PyTorch ≤ 2.14 with cu126 wheels. The pilot numbers decide whether the full 1a runs in the cloud on CPU or on the 1060.

### 4.9 Phase 1 order (your recommended sequence)

1. **Continuous baselines**: B0 and B0-budget for both arms; retrieval for every pair.
2. **Shared quantisation**: B2 and B3 with L1/L2 only, plus residual reconstruction.
3. **Modality-specific detail**: add L3 (B4 ±L3) and measure whether it restores detail without hurting shared meaning.
4. **Actual audio semantics**: the Clotho rows, which are in the data from step 1 but reported here as their own result.
5. **Ablations and repeats**: shared vs separate (B1), contrastive, cross-reconstruction, adversary, ℓ1 = 1 vs 2; three seeds for the best.
6. **Decide on Phase 2** against the rule in §4.7.

Rough cost until the pilot replaces it: each rung trains in minutes to tens of minutes on cached features. The ladder × 2 arms × ablations × 3 seeds is about 40–60 short runs, so a few hours of compute in total, spread over sittings. Feature caching (~45 h of speech, ~10 h of Clotho audio, 8K images) is the biggest single cost, and the pilot measures it.

## 5. Later phases

| Phase | What | Gate |
|---|---|---|
| 2 | NCM-style 100M generator over concept codes; time windows as an axis; vs plain next-token over the same codes | §4.7 rule passes in arm B |
| 3 | Cross-modal generation with real pixel/audio decoders | Phase 2 beats next-token at equal compute on concept prediction |
| 4 | Conversational model: persistent context, streaming audio/video, speech output | Phase 3 works |
| 5 | Efficient inference: quantisation, CPU-first code lookup, Pascal kernels, concept head + MTP head | reuse the 1060 engine and DFlash thread results |

Compute beyond Phase 1 (unchanged from v1, still estimates): a 100M generator on ~1B positions ≈ 6e17 FLOP is ~3 h on one A100 or ~2–3 days on the 1060. 300M on ~3B positions ≈ 5e18 FLOP is ~1 day on an A100, and not practical on the 1060.

## 6. What this does not duplicate

- **"Prototype an NCM-inspired DFlash draft head"**: text NCM as a draft head in 1060. Phase 5 consumes its result.
- **"Build a modular multimodal assistant prototype"**: a pipeline of specialist models. MNCM asks whether one shared concept space can replace that pipeline. Encoder choices can be shared.

## 7. Decisions

| Decision | Status |
|---|---|
| Project location | Separate `GeneralKnowledge/mncm` repo once this spec is agreed (you create it, I attach it) |
| Phase 1a downloads | Sources, sizes and licences in §4.4; ~8.6 GB data + ~3–4 GB encoder weights. Needs your approval, starting with the 500-example pilot |
| Arm B text encoder | Sentence encoder first (all-MiniLM-L6-v2), then Qwen3-0.6B hidden states as a second experiment |
| Pilot location | Recommend the cloud session on CPU; the full 1a location is decided from the pilot numbers |
