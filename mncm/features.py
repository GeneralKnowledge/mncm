"""Cache frozen-encoder features, one encoder per process (load, run, save, unload). Spec v2.2 §4.1, §4.8.

Output <cache>/<encoder>__<modality>[__<corruption>].pt :
  ids, X (fp16 N x T x D, zero-padded, T <= MAX_TOKENS), L (lengths), pooled (fp16 N x D), meta
and a .json sidecar with metadata and measured cost.

Corruptions (spec §4.7) are computed only for items whose split is "test" or that are OOD (final measurement sets):
  noise10 / noise0   speech + white noise at 10 / 0 dB SNR (fixed seed per item)
  crop60 / down64    image centre crop to 60% of each side / downscale to 64 px and back up
  worddrop15         text with 15% of words dropped (fixed seed per item)
"""
import argparse, gc, hashlib, json, os, platform, resource, sys, time, zlib

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
import transformers
from huggingface_hub import HfApi
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # repo root, for third_party.beats

MAX_TOKENS = 32
ENCODERS = {
    "siglip2_image": ("google/siglip2-base-patch16-224", "A"),
    "siglip2_text": ("google/siglip2-base-patch16-224", "A"),
    "clap_text": ("laion/clap-htsat-unfused", "A"),
    "clap_audio": ("laion/clap-htsat-unfused", "A"),
    "hubert": ("facebook/hubert-base-ls960", "A,B"),
    "beats_iter3": ("microsoft/unilm beats BEATs_iter3 (pre-trained, not AudioSet fine-tuned)", "B"),
    "dinov2_small": ("facebook/dinov2-small", "B"),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "B"),
    "qwen3_0_6b": ("Qwen/Qwen3-0.6B", "B (second experiment)"),
}


def seed_of(uid):
    return zlib.crc32(uid.encode())


def pool_tokens(x, n=MAX_TOKENS):
    if x.shape[0] <= n:
        return x
    return F.adaptive_avg_pool1d(x.T.unsqueeze(0).float(), n)[0].T


def load_audio(path, sr):
    wav, r = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(1))
    if r != sr:
        wav = AF.resample(wav, r, sr)
    return wav, r


def corrupt_audio(w, kind, uid):
    snr = {"noise10": 10.0, "noise0": 0.0}[kind]
    g = torch.Generator().manual_seed(seed_of(uid))
    n = torch.randn(w.shape, generator=g)
    p_s, p_n = w.pow(2).mean().clamp_min(1e-10), n.pow(2).mean()
    return w + n * torch.sqrt(p_s / (p_n * 10 ** (snr / 10)))


def corrupt_image(im, kind):
    W, H = im.size
    if kind == "crop60":
        w, h = int(W * 0.6), int(H * 0.6)
        return im.crop(((W - w) // 2, (H - h) // 2, (W - w) // 2 + w, (H - h) // 2 + h))
    small = im.copy()
    small.thumbnail((64, 64))
    return small.resize((W, H), Image.BICUBIC)


def corrupt_text(t, uid):
    rnd = np.random.default_rng(seed_of(uid))
    w = t.split()
    keep = [x for x in w if rnd.random() >= 0.15]
    return " ".join(keep or w[:1])


def items(data, modality, corruption):
    man = [json.loads(l) for l in open(f"{data}/manifest.jsonl")]
    sel = [r for r in man if r["modality"] == modality]
    if corruption:
        sel = [r for r in sel if r["split"] == "test" or r["ood"]]
    if modality == "text":
        caps = {}
        for l in open(f"{data}/captions.jsonl"):
            r = json.loads(l)
            caps[r["id"]] = r["text"]
        return [(r["id"], caps[r["id"]]) for r in sel]
    return [(r["id"], f"{data}/{r['file']}") for r in sel]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def run(name, modality, corruption, data, cache, bs, dev, beats_ckpt):
    mid = ENCODERS[name][0]
    todo = items(data, modality, corruption)
    t_load = time.time()
    extra = {}
    if name == "beats_iter3":
        from third_party.beats.BEATs import BEATs, BEATsConfig
        ck = torch.load(beats_ckpt, map_location="cpu", weights_only=False)  # official Microsoft checkpoint
        cfg = BEATsConfig(ck["cfg"])
        assert not getattr(cfg, "finetuned_model", False), "must be the pre-trained (not fine-tuned) checkpoint"
        model = BEATs(cfg)
        model.load_state_dict(ck["model"])
        rev = "sha256:" + sha256(beats_ckpt)
        extra = dict(checkpoint_file=os.path.basename(beats_ckpt), checkpoint_bytes=os.path.getsize(beats_ckpt),
                     checkpoint_cfg={k: v for k, v in ck["cfg"].items() if isinstance(v, (int, float, str, bool))},
                     code="third_party/beats @ microsoft/unilm 31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd",
                     download_url=os.environ.get("BEATS_URL", ""))
    else:
        rev = HfApi().model_info(mid).sha
        if name.startswith("siglip2"):
            model = transformers.AutoModel.from_pretrained(mid, revision=rev)
            proc = transformers.AutoProcessor.from_pretrained(mid, revision=rev)
        elif name.startswith("clap"):
            model = transformers.ClapModel.from_pretrained(mid, revision=rev)
            proc = transformers.ClapProcessor.from_pretrained(mid, revision=rev)
        elif name == "hubert":
            model = transformers.HubertModel.from_pretrained(mid, revision=rev)
        elif name == "dinov2_small":
            model = transformers.AutoModel.from_pretrained(mid, revision=rev)
            proc = transformers.AutoImageProcessor.from_pretrained(mid, revision=rev)
        else:
            model = transformers.AutoModel.from_pretrained(mid, revision=rev, torch_dtype=torch.float32)
            proc = transformers.AutoTokenizer.from_pretrained(mid, revision=rev)
    model = model.eval().to(dev)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_load = time.time() - t_load
    nparam = sum(p.numel() for p in model.parameters())
    ids, toks, pooled, audio_sec, src_rates = [], [], [], 0.0, set()
    pre = {}
    t0 = time.time()

    def get_text(chunk):
        return [corrupt_text(t, u) if corruption else t for u, t in chunk]

    def get_images(chunk):
        ims = [Image.open(p).convert("RGB") for _, p in chunk]
        return [corrupt_image(im, corruption) for im in ims] if corruption else ims

    moved = 0
    for i in range(0, len(todo), bs):
        chunk = todo[i:i + bs]
        ids += [c[0] for c in chunk]
        # move the previous chunk's outputs off the GPU (same fp16 values as converting at the end;
        # keeping them on the GPU ran Qwen3 out of memory on the 6 GB card)
        for k in range(moved, len(toks)):
            toks[k] = toks[k].detach().to("cpu", torch.float16)
            pooled[k] = pooled[k].detach().to("cpu", torch.float16)
        moved = len(toks)
        if name in ("siglip2_image", "dinov2_small"):
            inp = proc(images=get_images(chunk), return_tensors="pt").to(dev)
            if name == "siglip2_image":
                T = model.vision_model(**inp).last_hidden_state
                P = model.get_image_features(**inp)
                P = getattr(P, "pooler_output", P)
                pre = dict(processor="Siglip2 image processor (default)", tokens="vision last_hidden_state", pooled="image projection")
                for j in range(len(chunk)):
                    toks.append(pool_tokens(T[j])); pooled.append(P[j])
            else:
                H = model(**inp).last_hidden_state
                pre = dict(processor="Dinov2 image processor (resize 256, centre crop 224)", tokens="patch tokens", pooled="CLS")
                for j in range(len(chunk)):
                    toks.append(pool_tokens(H[j, 1:])); pooled.append(H[j, 0])
        elif name in ("siglip2_text", "clap_text"):
            txt = get_text(chunk)
            if name == "siglip2_text":
                inp = proc(text=[t.lower() for t in txt], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(dev)
                pre = dict(processor="lowercase, pad to 64 (SigLIP2 convention)", tokens="pooled only", pooled="text projection")
            else:
                inp = proc(text=txt, padding=True, return_tensors="pt").to(dev)
                pre = dict(processor="ClapProcessor text", tokens="pooled only", pooled="text projection")
            P = model.get_text_features(**inp)
            P = getattr(P, "pooler_output", P)
            for j in range(len(chunk)):
                toks.append(P[j:j + 1]); pooled.append(P[j])
        elif name == "clap_audio":
            wavs = []
            for u, p in chunk:
                w, r = load_audio(p, 48000)
                src_rates.add(r)
                L = 48000 * 10
                if len(w) > L:  # deterministic centre crop to 10 s (spec v2.2)
                    s = (len(w) - L) // 2
                    w = w[s:s + L]
                audio_sec += len(w) / 48000
                wavs.append(w.numpy())
            inp = proc(audio=wavs, sampling_rate=48000, return_tensors="pt").to(dev)
            P = model.get_audio_features(**inp)
            P = getattr(P, "pooler_output", P)
            pre = dict(processor="mono, resample to 48 kHz, deterministic centre crop to 10 s, ClapProcessor (shorter clips padded)",
                       tokens="pooled only", pooled="audio projection")
            for j in range(len(chunk)):
                toks.append(P[j:j + 1]); pooled.append(P[j])
        elif name in ("hubert", "beats_iter3"):
            for u, p in chunk:
                w, r = load_audio(p, 16000)
                src_rates.add(r)
                w = w[: 16000 * 30]
                if corruption:
                    w = corrupt_audio(w, corruption, u)
                audio_sec += len(w) / 16000
                if name == "hubert":
                    H = model(w.unsqueeze(0).to(dev)).last_hidden_state[0]
                else:
                    H = model.extract_features(w.unsqueeze(0).to(dev), padding_mask=torch.zeros(1, len(w), dtype=torch.bool, device=dev))[0][0]
                toks.append(pool_tokens(H)); pooled.append(H.mean(0))
            pre = dict(processor="mono, resample to 16 kHz, max 30 s, batch 1 (no padding)", tokens="last layer, area-pooled",
                       pooled="mean over frames")
        else:  # minilm, qwen
            inp = proc(get_text(chunk), padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
            H = model(**inp).last_hidden_state
            m = inp["attention_mask"].unsqueeze(-1).float()
            P = (H * m).sum(1) / m.sum(1)
            pre = dict(processor="tokenizer, max 64 tokens", tokens="last_hidden_state (unpadded), area-pooled", pooled="masked mean")
            for j in range(len(chunk)):
                n = int(inp["attention_mask"][j].sum())
                h = H[j, :n] if proc.padding_side == "right" else H[j, H.shape[1] - n:]
                toks.append(pool_tokens(h)); pooled.append(P[j])
    dt = time.time() - t0
    toks = [t.detach().to("cpu", torch.float16) for t in toks]
    pooled = torch.stack([p.detach().to("cpu", torch.float16) for p in pooled])  # last chunk may still be on the GPU
    L = torch.tensor([t.shape[0] for t in toks])
    X = torch.zeros(len(toks), int(L.max()), toks[0].shape[1], dtype=torch.float16)  # packed, zero-padded
    for i, t in enumerate(toks):
        X[i, : t.shape[0]] = t
    meta = dict(encoder=name, model=mid, revision=rev, modality=modality, corruption=corruption or None,
                arm=ENCODERS[name][1], n=len(ids), token_dim=int(toks[0].shape[1]), pooled_dim=int(pooled.shape[1]),
                max_tokens=MAX_TOKENS, mean_tokens=round(float(L.float().mean()), 2), dtype="float16",
                preprocessing=pre, source_sample_rates=sorted(src_rates), params_m=round(nparam / 1e6, 1),
                torch=str(torch.__version__), transformers=transformers.__version__, python=platform.python_version(),
                device=dev, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else None, threads=torch.get_num_threads(),
                cost=dict(load_s=round(t_load, 1), run_s=round(dt, 1), items_per_s=round(len(ids) / max(dt, 1e-9), 2),
                          audio_hours=round(audio_sec / 3600, 3), x_realtime=round(audio_sec / dt, 1) if audio_sec else None,
                          peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                          peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else None),
                **extra)
    out = f"{cache}/{name}__{modality}" + (f"__{corruption}" if corruption else "") + ".pt"
    torch.save(dict(ids=ids, X=X, L=L, pooled=pooled, meta=meta), out)
    meta["cost"]["disk_mb"] = round(os.path.getsize(out) / 2**20, 2)
    json.dump(meta, open(out[:-3] + ".json", "w"), indent=1)
    print(json.dumps(dict(encoder=name, modality=modality, corruption=corruption, **meta["cost"])), flush=True)
    del model
    gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--encoder", required=True, choices=list(ENCODERS))
    ap.add_argument("--modality", required=True)
    ap.add_argument("--corruption", default="")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--beats_ckpt", default=os.environ.get("BEATS_CKPT", ""))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    torch.manual_seed(0)
    run(a.encoder, a.modality, a.corruption, a.data, a.cache, a.bs, a.device, a.beats_ckpt)
