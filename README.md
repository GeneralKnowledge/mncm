# MNCM: Multimodal Next-Concept Modeling

Research prototype. Question: can a model learn a compact, shared, hierarchical representation of an event that is sufficient to predict what happens next across text, images, speech and sound?

- Spec (v2.1): [docs/spec.md](docs/spec.md); v1 for history: [docs/spec-v1.md](docs/spec-v1.md)
- Phase 1 pilot (500 examples, cloud CPU): [pilot/PILOT_REPORT.md](pilot/PILOT_REPORT.md)

Kept separate from the GTX 1060 inference engine until Phase 1 shows a measurable benefit over continuous and non-hierarchical baselines.

## Layout

| Path | What |
|---|---|
| `mncm/pilot_data.py` | Fetch a small subset via ranged parquet reads; splits, manifest with per-item licences |
| `mncm/features.py` | Cache frozen-encoder features, one encoder per process, with full metadata |
| `mncm/model.py` | Shared multiscale residual VQ tokenizer (B1–B4) and continuous baseline B0 |
| `mncm/train_pilot.py` | Short training check with the multi-positive contrastive loss |
| `scripts/pilot_features.sh` | Runs every pilot encoder in sequence |

## Data licences

No media is stored in this repository. Flickr8k images and captions are under the Flickr8k research-use terms; Flickr Audio Caption Corpus recordings are CC BY-SA 4.0; Clotho audio carries per-clip Freesound licences and its captions the Tampere University licence (mainly non-commercial, attribution). See the manifest fields in `pilot/results/pilot_manifest.jsonl`.
