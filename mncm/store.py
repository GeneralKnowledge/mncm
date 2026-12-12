"""Feature store: cached encoder features for one arm, kept as fp16 in memory (spec v2.2)."""
import json

import torch

ARMS = {
    "A": dict(image=["siglip2_image"], text=["siglip2_text", "clap_text"], speech=["hubert"], sound=["clap_audio"]),
    "B": dict(image=["dinov2_small"], text=["minilm"], speech=["hubert"], sound=["beats_iter3"]),
    "Bq": dict(image=["dinov2_small"], text=["qwen3_0_6b"], speech=["hubert"], sound=["beats_iter3"]),
}


class Store:
    """Per modality: padded fp16 tokens (N x T x D), lengths, standardised fp32 targets, ids and manifest rows."""

    def __init__(self, data, cache, arm, corruption=None, stats=None, only_ids=None):
        man = {}
        for l in open(f"{data}/manifest.jsonl"):
            r = json.loads(l)
            man[r["id"]] = r
        self.man = man
        self.mods = {}
        self.stats = stats or {}
        for mod, encs in ARMS[arm].items():
            cor = (corruption or {}).get(mod)
            if corruption is not None and not cor:
                continue
            parts = []
            for e in encs:
                path = f"{cache}/{e}__{mod}" + (f"__{cor}" if cor else "") + ".pt"
                parts.append(torch.load(path, weights_only=True))
            ids = parts[0]["ids"]
            for p in parts[1:]:
                assert p["ids"] == ids, "encoder id order differs"
            if len(parts) == 1:
                X, L, pooled = parts[0]["X"], parts[0]["L"], parts[0]["pooled"]
            else:  # concatenated pooled-only encoders (arm A text = SigLIP2 text + CLAP text)
                pooled = torch.cat([p["pooled"] for p in parts], 1)
                X, L = pooled.unsqueeze(1).clone(), torch.ones(len(pooled), dtype=torch.long)
            metas = [p["meta"] for p in parts]
            del parts
            if only_ids is not None:
                keep = torch.tensor([i for i, u in enumerate(ids) if u in only_ids], dtype=torch.long)
                ids = [ids[i] for i in keep.tolist()]
                X, L, pooled = X[keep], L[keep], pooled[keep]
            pooled = pooled.float()
            D = X.shape[2]
            if mod not in self.stats:  # standardise targets with TRAINING-split statistics
                tr = torch.tensor([man[u]["split"] == "train" and not man[u]["ood"] for u in ids])
                src = pooled[tr] if tr.any() else pooled
                self.stats[mod] = (src.mean(0), src.std(0).clamp_min(1e-3 * src.std(0).mean()))
            mu, sd = self.stats[mod]
            self.mods[mod] = dict(ids=ids, index={u: i for i, u in enumerate(ids)}, X=X, L=L, target=(pooled - mu) / sd,
                                  dim=D, meta=metas)

    def dims(self):
        return {m: v["dim"] for m, v in self.mods.items()}

    def batch(self, mod, idx, device):
        v = self.mods[mod]
        idx = torch.as_tensor(idx)
        T = int(v["L"][idx].max())
        x = v["X"][idx, :T].to(device).float()
        pad = torch.arange(T)[None, :] >= v["L"][idx][:, None]
        return x, pad.to(device), v["target"][idx].to(device)

    def select(self, role):
        """role: train | val | test | ood. Returns {modality: [row indices]}."""
        out = {}
        for m, v in self.mods.items():
            rows = []
            for i, u in enumerate(v["ids"]):
                r = self.man[u]
                if role == "train":
                    ok = r["split"] == "train" and not r["ood"]
                elif role == "val":
                    ok = r["split"] == "val" and not r["ood"]
                elif role == "test":
                    ok = r["split"] == "test" and not r["ood"]
                else:  # category-OOD: held-out-category groups from the train and test splits (never val, never trained on)
                    ok = r["ood"] and r["split"] in ("train", "test")
                if ok:
                    rows.append(i)
            out[m] = rows
        return out
