# Phase 1 pilot report (500 examples, cloud CPU)

Date: 2026-12-12. Spec: [`docs/spec.md`](../docs/spec.md) v2.1, §4.8.
Machine: cloud session, 4 CPU cores, 15 GB RAM, no GPU. PyTorch 2.15.0 (CPU), transformers 5.27.1, Python 3.13.
Raw numbers: [`results/`](results/) (per-encoder metadata JSON, training logs, splits, the pilot manifest).

> **Superseded by spec v2.2 (historical record, kept as run).** Two choices in this pilot no longer apply to Phase 1a:
> - **Clotho split.** The pilot's 2,000 train / 400 validation / 1,439 unused carve-out is replaced by 2,000 development clips for training, the **official validation split (1,045)** for model selection, and the **official evaluation split (1,045)** for final testing only; 1,839 development clips are unused ([spec §0.2](../docs/spec.md)).
> - **Arm B environmental sound.** The pilot's HuBERT fallback is replaced by **BEATs_iter3 (pre-trained, not AudioSet fine-tuned)** from the official Microsoft host, with URL, size, SHA-256, config and code revision recorded.
>
> The item counts and cost estimates below use the old split; the rest of the report is unchanged.

**Verdict:** the pipeline works end to end. All 9 encoder runs succeeded, and the cost of the full Phase 1a can now be estimated from measurements (below). The training check found one real problem: **the shared-VQ model (B4) learns far more slowly than the continuous baseline (B0), and its codes stay mostly segregated by modality**. That needs two small changes before the ladder runs (§5). The pilot used training items only, so it gives **no evidence for or against the hypothesis**.

## 1. What was fetched

Only the row groups needed were read from the Hugging Face parquet mirrors, so nothing like the full 8.6 GB was downloaded.

| Item | Count | Source (revision) |
|---|---|---|
| Flickr8k images (train split only) | 100 | `deep9539/flickr-audio-image` @ `eccef427` |
| Written captions | 500 (5 per image) | `shivangibithel/Flickr8k` captions.txt @ `89173bc6` |
| Spoken captions | 500 (5 per image, utterance n = caption n) | `deep9539/flickr-audio-image` |
| Clotho clips (from the 2,000-clip train split) | 100 | `gijs/clotho` @ `93be4f14` |
| Clotho captions | 500 | same |
| Media downloaded | 147 MB | 10 audio, 8 image and 2 Clotho row groups |

Checks:
- The Karpathy split file (`gpantaz/karpathy_split`, 6,000/1,000/1,000 images) gives the image-level split. All 8,000 audio-bearing images have all 5 recordings.
- `captions.txt` matches the Karpathy captions in the same order once CSV quoting is handled (the first parse left quotes on 123 of the first 500 images; fixed in `pilot_data.py`).
- Clotho dev has 3,839 clips. Split (seed 0): 2,000 train / 400 validation / 1,439 unused, saved as `results/clotho_split.json`. The official eval split was not read.
- The Clotho mirror also has the official 1,045-clip **validation** split. It could replace the 400-clip carve-out if you prefer; the spec is unchanged for now.
- Every pilot item has a manifest row with its group, split, source revision and licence (`results/pilot_manifest.jsonl`).

## 2. Encoder caching (one encoder per process, loaded, run, saved, unloaded)

| Encoder | Modality | Items | Speed (4 CPU cores) | Peak RAM | Cache on disk |
|---|---|---|---|---|---|
| SigLIP 2 base image | image | 100 | 5.5 img/s | 1.6 GB | 9.6 MB |
| SigLIP 2 text | text | 1,000 | 48 /s | 1.5 GB | 3.3 MB |
| CLAP text | text | 1,000 | 100 /s | 1.4 GB | 2.3 MB |
| CLAP audio | sound | 100 (0.60 h) | 264x real time | 1.6 GB | 0.2 MB |
| HuBERT base | speech | 500 (0.55 h) | 27x real time | 1.7 GB | 48 MB |
| HuBERT base | sound | 100 (0.60 h) | 27x real time | 1.8 GB | 9.6 MB |
| DINOv2 small | image | 100 | 29 img/s | 1.0 GB | 4.8 MB |
| MiniLM-L6 | text | 1,000 | 650 /s | 0.9 GB | 12 MB |
| Qwen3-0.6B | text | 1,000 | 28 /s | 4.1 GB | 27 MB |

Each cache file records the model id, exact Hub revision, preprocessing, feature layer and pooling, dims, dtype, library versions and measured cost (`results/*__*.json`). Tokens are area-pooled to at most 64 per item and stored as fp16.

Caveats found:
- **CLAP truncates audio to 10 s** (`rand_trunc`), and Clotho clips average 21.7 s. So the arm A sound features see about half of each clip, and the crop is random. For the full run this should be made deterministic: centre crop, or the mean over 10 s windows.
- **BEATs** (spec §4.2, arm B sound) has no official Hugging Face checkpoint, and its official host isn't reachable from this session. The pilot used the spec's fallback, HuBERT, for arm B sound. HuBERT is a speech model, so arm B environmental audio starts with a weak encoder. Options: allow the official BEATs host, or accept HuBERT and say so in the results.

## 3. Training check (300 steps, batch = 32 groups ≈ 120–136 items, seed 0)

| Arm | Model | Trainable params | Time per step | Peak RAM | Contrastive loss, step 1 → 300 | Reconstruction (MSE on standardised features, 1.0 = mean predictor) |
|---|---|---|---|---|---|---|
| A | B0 | 8.3 M | 0.15 s | 1.2 GB | 5.26 → 0.98 | — |
| A | B4 | 10.6 M | 0.23 s | 1.3 GB | 4.97 → 2.79 | 1.03 → 0.86 |
| B | B0 | 8.0 M | 0.19 s | 1.3 GB | 5.49 → 0.93 | — |
| B | B4 | 9.8 M | 0.26 s | 1.4 GB | 5.24 → 2.60 | 1.03 → 0.83 |

Training-set retrieval (the same 200 groups it trained on: a sanity check, **not a result**), R@1 / R@5:

| | image→text | speech→text | sound→text | text→image |
|---|---|---|---|---|
| A B0 | 0.99 / 1.00 | 0.81 / 0.97 | 0.93 / 0.99 | 0.97 / 1.00 |
| A B4 | 0.07 / 0.23 | 0.05 / 0.15 | 0.09 / 0.31 | 0.06 / 0.30 |
| B B0 | 0.99 / 1.00 | 0.85 / 0.99 | 0.97 / 1.00 | 0.98 / 1.00 |
| B B4 | 0.04 / 0.35 | 0.02 / 0.19 | 0.17 / 0.49 | 0.08 / 0.38 |

Code usage after 300 steps (B4):

| Arm | L1 codes used (of 1,024) | Used by ≥2 modalities | L2 codes used | Used by ≥2 modalities | Image–caption same L1 code |
|---|---|---|---|---|---|
| A | 226 | 12 | 326 | 9 | 0% |
| B | 250 | 46 | 351 | 13 | 7.2% |

What this says:
- All losses move. B0 memorises 200 groups quickly, as expected. B4 is learning, but much more slowly. In 300 steps the discrete bottleneck holds back the contrastive objective, and the codes mostly split by modality.
- **The first VQ version collapsed** to 4 codes and the contrastive loss stayed at chance. I fixed this inside the pilot, with the usual remedies: l2-normalised 32-dim factorised codes (as in ViT-VQGAN), codebooks initialised from data, and dead-code restart. That raised usage from 4 to about 250 codes. This changes the §3.1 definition slightly: P_k now projects into a 32-dim normalised code space, and W_k maps back to d.
- With 1,024 L1 codes and only ~1,700 items, each modality can afford its own codes. The full data (≈8,000 training groups, ≈90,000 items) changes that ratio, but the segregation is the exact failure the shared-semantics checks (§4.6) are designed to catch.

## 4. Full Phase 1a cost, extrapolated from the measurements

Item counts for the full 1a: Flickr8k 8,000 images, 40,000 captions, 40,000 recordings (~45 h). Clotho 3,445 clips (2,000 train + 400 val + 1,045 eval, ~20.8 h at the measured 21.7 s average) and 17,225 captions.

| Encoder | Full 1a time (4-core cloud CPU) | Cache size |
|---|---|---|
| SigLIP 2 image | ~25 min | ~0.8 GB |
| DINOv2 small | ~5 min | ~0.4 GB |
| SigLIP 2 text | ~20 min | ~0.2 GB |
| CLAP text | ~10 min | ~0.1 GB |
| MiniLM | ~2 min | ~0.7 GB |
| Qwen3-0.6B (second experiment) | ~35 min | ~1.5 GB |
| HuBERT speech (45 h) | ~1 h 40 min | ~3.8 GB |
| HuBERT sound (20.8 h) | ~47 min | ~0.3 GB |
| CLAP audio | ~5 min | <0.1 GB |
| **Total** | **~4 h** (can run in two or three sittings) | **~7.8 GB** |

- Downloads: ~8.6 GB of media if stored, though ranged reads mean it could be streamed per encoder. Peak RAM 4.1 GB (Qwen); everything else stays under 2 GB.
- **Training, per run:** 8,000 training groups ÷ 32 per batch = 250 steps per epoch. At 0.23–0.26 s per step on CPU, 50 epochs ≈ 50–55 min per B4 run.
- **The ladder:** 40–60 runs × ~50 min ≈ **35–50 h of CPU time**. That's too slow to iterate on in the cloud session. A GPU is the better fit:
  - the 1060 (needs PyTorch ≤ 2.14 with cu126 wheels), or
  - a few hours of rented GPU, or
  - 20 epochs instead of 50 (to be decided once the validation curves show where training saturates).
- RAM: keep cached tokens in fp16 in memory and cast per batch (HuBERT speech tokens alone are ~3.8 GB in fp16). The pilot's float32 loader would need ~8 GB at full scale; fix before the full run.

## 5. Changes recommended before the full run

1. **Make the VQ change official** (factorised normalised codes, data init, dead-code restart; done in `mncm/model.py`) and update spec §3.1.
2. **Default K1 = 256** (with 1,024 as the variant), so codes are scarce enough that sharing is cheaper than segregating.
3. **Continuous warm-up for B2–B4:** train the first ~10% of steps on the continuous z (as in B0), then switch on quantisation. This is a standard fix for slow VQ learning. It applies to every quantised rung alike, so the comparison stays fair.
4. **Deterministic CLAP audio** (centre crop or mean over windows), recorded in metadata.
5. **fp16 in-memory feature store** for the full run.
6. **Held-out categories**, chosen from the caption noun counts (`results/categories.json`): *horse*, *skateboard*, *surf(er/board)* (Flickr8k); *rain*, *door* (Clotho); *bird(s)* in both, so one bridging category is held out on both sides.
7. Decide **BEATs** (allow its host) vs HuBERT for arm B sound.

Not yet implemented and needed for the ladder: hard-negative batch construction (§4.3), B0-budget and B1/B2/B3 evaluation, all §4.6–4.7 metrics on validation and test items, corruption tests, and the modality adversary ablation.

## 6. Reproduce

```bash
python -m venv venv && venv/bin/pip install torch torchaudio transformers pyarrow pandas soundfile pillow huggingface_hub
# pilot_data.py fetches the Karpathy split and captions.txt into /tmp/pilot/raw if missing
venv/bin/python -I mncm/pilot_data.py
PY=venv/bin/python scripts/pilot_features.sh
for arm in A B; do for v in B0 B4; do venv/bin/python -I mncm/train_pilot.py --arm $arm --variant $v --steps 300; done; done
```
