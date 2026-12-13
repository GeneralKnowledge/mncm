# MNCM: Multimodal Next-Concept Modeling

Research prototype. Question: can a model learn a compact, shared, hierarchical representation of an event that is sufficient to predict what happens next across text, images, speech and sound?

- Spec (v2.2): [docs/spec.md](docs/spec.md); v1 for history: [docs/spec-v1.md](docs/spec-v1.md)
- Next phase (proposal, not approved): [docs/compression-ladder.md](docs/compression-ladder.md), compression ladder C0-C7
- Phase 1 pilot (500 examples, cloud CPU): [pilot/PILOT_REPORT.md](pilot/PILOT_REPORT.md)

Kept separate from the GTX 1060 inference engine until Phase 1 shows a measurable benefit over continuous and non-hierarchical baselines.

## Layout

| Path | What |
|---|---|
| `mncm/data.py` | Phase 1a data: ranged parquet reads from the HF mirrors, splits, held-out categories, manifest with per-item licences |
| `mncm/categories.py` | Fixed held-out and semantic category lists with aliases |
| `mncm/features.py` | Frozen-encoder feature cache, one encoder per process, with metadata; corrupted copies for the final sets |
| `mncm/model.py` | Shared multiscale residual VQ tokenizer (B1–B4), continuous baseline B0, balanced codebook initialisation |
| `mncm/store.py` | fp16 in-memory feature store per arm |
| `mncm/train.py` | One ladder rung: multi-positive contrastive loss, hard negatives, warm-up, validation-only model selection |
| `mncm/report.py` | Phase 1a report tables (per-direction retrieval, sharing vs chance, codebook use, probes, reconstruction, robustness, costs) from a results pack |
| `mncm/compress/` | Compression-phase tooling (not approved to run): bitstream coder, BD-rate + paired hierarchical bootstrap, C0 grid trainer/evaluator; `selftest.py` |
| `scripts/run_c0_grid.sh` | C0 reference curve; refuses to run without `MNCM_APPROVED=c0-grid` |
| `mncm/evaluate.py` | Every §4.6–4.7 measurement, 88-bit budget baselines, costs |
| `mncm/ladder.py`, `mncm/summarise.py` | The pre-registered ladder, seed repeats, final evaluation, SUMMARY.md |
| `scripts/run_phase1a.sh` | Full Phase 1a on a GPU machine (setup, BEATs, data, features, ladder); resumable |
| `third_party/beats/` | Vendored BEATs model code (microsoft/unilm, MIT) |
| `mncm/pilot_data.py`, `mncm/train_pilot.py`, `scripts/pilot_features.sh` | The 500-example pilot as run (as run at commit 328b6da; kept for the record) |

## Data licences

No media is stored in this repository. Flickr8k images and captions are under the Flickr8k research-use terms; Flickr Audio Caption Corpus recordings are CC BY-SA 4.0; Clotho audio carries per-clip Freesound licences and its captions the Tampere University licence (mainly non-commercial, attribution). See the manifest fields in `pilot/results/pilot_manifest.jsonl`.
