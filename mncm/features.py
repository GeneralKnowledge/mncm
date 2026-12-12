"""Cache frozen-encoder features, one encoder at a time (load, run, save, unload).

Each output file  <cache>/<encoder>__<modality>.pt  holds:
  ids: list[str]; tokens: list[fp16 tensor T x D] (T <= MAX_TOKENS); pooled: fp16 tensor N x D; meta: dict
and a sidecar <encoder>__<modality>.json with the metadata and measured cost.
"""
import argparse, gc, io, json, os, platform, resource, sys, time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
import transformers
from huggingface_hub import HfApi
from PIL import Image

MAX_TOKENS = 64

# encoder name -> (hf model id, modality list, arm)
ENCODERS = {
    "siglip2_image": ("google/siglip2-base-patch16-224", ["image"], "A"),
    "siglip2_text": ("google/siglip2-base-patch16-224", ["text"], "A"),
    "clap_text": ("laion/clap-htsat-unfused", ["text"], "A"),
    "clap_audio": ("laion/clap-htsat-unfused", ["sound"], "A"),
    "hubert": ("facebook/hubert-base-ls960", ["speech", "sound"], "A,B"),
    "dinov2_small": ("facebook/dinov2-small", ["image"], "B"),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ["text"], "B"),
    "qwen3_0_6b": ("Qwen/Qwen3-0.6B", ["text"], "B (second experiment)"),
}


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def pool_tokens(x, n=MAX_TOKENS):
    """x: T x D -> at most n tokens by area pooling over time/patches."""
    if x.shape[0] <= n:
        return x
    return F.adaptive_avg_pool1d(x.T.unsqueeze(0), n)[0].T


def load_audio(path, sr):
    wav, r = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(1))
    if r != sr:
        wav = AF.resample(wav, r, sr)
    return wav


def items(data, modality):
    man = [json.loads(l) for l in open(f"{data}/manifest.jsonl")]
    if modality == "text":
        caps = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(f"{data}/captions.jsonl")}
        return [(r["id"], caps[r["id"]]) for r in man if r["modality"] == "text"]
    return [(r["id"], f"{data}/{r['file']}") for r in man if r["modality"] == modality]


@torch.no_grad()
def run(name, modality, data, cache, bs):
    mid = ENCODERS[name][0]
    rev = HfApi().model_info(mid).sha
    todo = items(data, modality)
    t_load = time.time()
    pre = {}
    if name.startswith("siglip2"):
        model = transformers.AutoModel.from_pretrained(mid, revision=rev).eval()
        proc = transformers.AutoProcessor.from_pretrained(mid, revision=rev)
    elif name.startswith("clap"):
        model = transformers.ClapModel.from_pretrained(mid, revision=rev).eval()
        proc = transformers.ClapProcessor.from_pretrained(mid, revision=rev)
    elif name == "hubert":
        model = transformers.HubertModel.from_pretrained(mid, revision=rev).eval()
    elif name == "dinov2_small":
        model = transformers.AutoModel.from_pretrained(mid, revision=rev).eval()
        proc = transformers.AutoImageProcessor.from_pretrained(mid, revision=rev)
    else:
        model = transformers.AutoModel.from_pretrained(mid, revision=rev, torch_dtype=torch.float32).eval()
        proc = transformers.AutoTokenizer.from_pretrained(mid, revision=rev)
    t_load = time.time() - t_load
    nparam = sum(p.numel() for p in model.parameters())
    ids, toks, pooled = [], [], []
    audio_sec = 0.0
    t0 = time.time()
    for i in range(0, len(todo), bs):
        chunk = todo[i:i + bs]
        cid = [c[0] for c in chunk]
        if name == "siglip2_image":
            ims = [Image.open(p).convert("RGB") for _, p in chunk]
            inp = proc(images=ims, return_tensors="pt")
            out = model.vision_model(**inp)
            pre = dict(processor="Siglip2 image processor (default)", layer="vision last_hidden_state + pooler")
            T = out.last_hidden_state
            P = model.get_image_features(**inp)
            P = getattr(P, "pooler_output", P)
            for j in range(len(chunk)):
                toks.append(pool_tokens(T[j])); pooled.append(P[j])
        elif name == "siglip2_text":
            txt = [t.lower() for _, t in chunk]
            inp = proc(text=txt, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            P = model.get_text_features(**inp)
            P = getattr(P, "pooler_output", P)
            pre = dict(processor="lowercase, pad max_length 64 (SigLIP2 convention)", layer="text projection (pooled only)")
            for j in range(len(chunk)):
                toks.append(P[j:j + 1]); pooled.append(P[j])
        elif name == "clap_text":
            inp = proc(text=[t for _, t in chunk], padding=True, return_tensors="pt")
            P = model.get_text_features(**inp)
            P = getattr(P, "pooler_output", P)
            pre = dict(processor="ClapProcessor text, padding", layer="text projection (pooled only)")
            for j in range(len(chunk)):
                toks.append(P[j:j + 1]); pooled.append(P[j])
        elif name == "clap_audio":
            wavs = [load_audio(p, 48000) for _, p in chunk]
            audio_sec += sum(len(w) for w in wavs) / 48000
            inp = proc(audio=[w.numpy() for w in wavs], sampling_rate=48000, return_tensors="pt")
            P = model.get_audio_features(**inp)
            P = getattr(P, "pooler_output", P)
            pre = dict(processor="ClapProcessor audio 48 kHz, default truncation (rand_trunc to 10 s; not deterministic beyond 10 s)",
                       layer="audio projection (pooled only)")
            for j in range(len(chunk)):
                toks.append(P[j:j + 1]); pooled.append(P[j])
        elif name == "hubert":
            for c, p in chunk:  # one at a time: variable length, no padding overhead
                w = load_audio(p, 16000)[: 16000 * 30]
                audio_sec += len(w) / 16000
                H = model(w.unsqueeze(0)).last_hidden_state[0]
                toks.append(pool_tokens(H)); pooled.append(H.mean(0))
            pre = dict(processor="mono, resample to 16 kHz, max 30 s, no padding (batch 1)",
                       layer="last_hidden_state, area-pooled to <=64 tokens; pooled = mean")
        elif name == "dinov2_small":
            ims = [Image.open(p).convert("RGB") for _, p in chunk]
            inp = proc(images=ims, return_tensors="pt")
            H = model(**inp).last_hidden_state
            pre = dict(processor="Dinov2 image processor (resize 256, crop 224)", layer="last_hidden_state; pooled = CLS")
            for j in range(len(chunk)):
                toks.append(pool_tokens(H[j, 1:])); pooled.append(H[j, 0])
        else:  # minilm, qwen: mean-pooled hidden states
            inp = proc([t for _, t in chunk], padding=True, truncation=True, max_length=64, return_tensors="pt")
            H = model(**inp).last_hidden_state
            m = inp["attention_mask"].unsqueeze(-1).float()
            P = (H * m).sum(1) / m.sum(1)
            pre = dict(processor="tokenizer, max 64 tokens", layer="last_hidden_state; pooled = masked mean")
            for j in range(len(chunk)):
                n = int(inp["attention_mask"][j].sum())
                toks.append(pool_tokens(H[j, :n] if proc.padding_side == "right" else H[j, -n:])); pooled.append(P[j])
        ids += cid
    dt = time.time() - t0
    toks = [t.to(torch.float16).contiguous() for t in toks]
    pooled = torch.stack(pooled).to(torch.float16)
    meta = dict(encoder=name, model_id=mid, revision=rev, modality=modality, arm=ENCODERS[name][2],
                n=len(ids), token_dim=int(toks[0].shape[1]), pooled_dim=int(pooled.shape[1]),
                max_tokens=MAX_TOKENS, mean_tokens=float(np.mean([t.shape[0] for t in toks])), dtype="float16",
                preprocessing=pre, params_m=round(nparam / 1e6, 1),
                torch=str(torch.__version__), transformers=transformers.__version__, python=platform.python_version(),
                device="cpu", threads=torch.get_num_threads(),
                cost=dict(load_s=round(t_load, 1), run_s=round(dt, 1), items_per_s=round(len(ids) / dt, 2),
                          audio_hours=round(audio_sec / 3600, 3),
                          x_realtime=round(audio_sec / dt, 1) if audio_sec else None,
                          peak_rss_mb=round(rss_mb())))
    out = f"{cache}/{name}__{modality}.pt"
    torch.save(dict(ids=ids, tokens=toks, pooled=pooled, meta=meta), out)
    meta["cost"]["disk_mb"] = round(os.path.getsize(out) / 2**20, 2)
    json.dump(meta, open(out[:-3] + ".json", "w"), indent=1)
    print(json.dumps(dict(encoder=name, modality=modality, **meta["cost"])), flush=True)
    del model
    gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/pilot/data")
    ap.add_argument("--cache", default="/tmp/pilot/cache")
    ap.add_argument("--encoder", required=True, choices=list(ENCODERS))
    ap.add_argument("--modality", required=True)
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    torch.manual_seed(0)
    run(a.encoder, a.modality, a.data, a.cache, a.bs)
