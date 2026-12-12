"""Pilot training check: do B0 and B4 losses move, how fast is a step, how much memory.

Pilot data are training items only, so retrieval printed here is a TRAINING-SET sanity check, not a result.
"""
import argparse, collections, json, os, random, resource, sys, time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mncm.model import MNCMTokenizer  # noqa: E402

ARMS = {
    "A": dict(image=["siglip2_image"], text=["siglip2_text", "clap_text"], speech=["hubert"], sound=["clap_audio"]),
    "B": dict(image=["dinov2_small"], text=["minilm"], speech=["hubert"], sound=["hubert"]),
    "Bq": dict(image=["dinov2_small"], text=["qwen3_0_6b"], speech=["hubert"], sound=["hubert"]),
}


def load(cache, data, arm):
    man = {json.loads(l)["id"]: json.loads(l) for l in open(f"{data}/manifest.jsonl")}
    items, dims = [], {}
    for mod, encs in ARMS[arm].items():
        parts = [torch.load(f"{cache}/{e}__{mod}.pt") for e in encs]
        for p in parts[1:]:
            assert p["ids"] == parts[0]["ids"]
        if len(parts) == 1:
            toks, pooled = parts[0]["tokens"], parts[0]["pooled"]
        else:  # concatenate pooled-only encoders (arm A text = SigLIP2 text + CLAP text)
            pooled = torch.cat([p["pooled"] for p in parts], 1)
            toks = [pooled[i:i + 1] for i in range(len(pooled))]
        dims[mod] = toks[0].shape[1]
        pooled = pooled.float()
        mu, sd = pooled.mean(0), pooled.std(0) + 1e-4  # train-set target standardisation
        for i, uid in enumerate(parts[0]["ids"]):
            items.append(dict(id=uid, mod=mod, group=man[uid]["group"], tok=toks[i].float(),
                              target=(pooled[i] - mu) / sd))
    return items, dims


def batches(items, groups_per_batch, per_mod, rng):
    by_g = collections.defaultdict(lambda: collections.defaultdict(list))
    for it in items:
        by_g[it["group"]][it["mod"]].append(it)
    gs = list(by_g)
    while True:
        rng.shuffle(gs)
        for i in range(0, len(gs) - groups_per_batch + 1, groups_per_batch):
            b = []
            for g in gs[i:i + groups_per_batch]:
                for mod, its in by_g[g].items():
                    b += rng.sample(its, min(per_mod, len(its)))
            yield b


def collate(its):
    T = max(it["tok"].shape[0] for it in its)
    D = its[0]["tok"].shape[1]
    x = torch.zeros(len(its), T, D)
    pad = torch.ones(len(its), T, dtype=torch.bool)
    for i, it in enumerate(its):
        n = it["tok"].shape[0]
        x[i, :n] = it["tok"]
        pad[i, :n] = False
    return x, pad, torch.stack([it["target"] for it in its])


def multi_positive_loss(emb, groups, mods, scale):
    """SupCon-style, cross-modal positives = same group, other modality. Same-group items are never negatives."""
    g = torch.tensor(groups)
    m = torch.tensor(mods)
    same_g = g[:, None] == g[None, :]
    diff_m = m[:, None] != m[None, :]
    pos = same_g & diff_m
    valid = diff_m & ~(same_g & ~diff_m)  # cross-modal candidates only; drop same-group same-modality
    logits = (emb @ emb.T) * scale
    logits = logits.masked_fill(~valid, -1e9)
    logp = logits - torch.logsumexp(logits, 1, keepdim=True)
    has = pos.any(1)
    loss = -(logp * pos).sum(1)[has] / pos.sum(1)[has]
    return loss.mean()


def run_model(model, batch):
    by_mod = collections.defaultdict(list)
    for i, it in enumerate(batch):
        by_mod[it["mod"]].append(i)
    out = [None] * len(batch)
    commit, recon = 0.0, 0.0
    for mod, ix in by_mod.items():
        x, pad, tgt = collate([batch[i] for i in ix])
        o = model(x, pad, mod)
        if model.variant != "B0":
            commit = commit + o["commit"]
            for k, z in enumerate(o["z"]):  # per-level cumulative reconstruction (nested)
                recon = recon + F.mse_loss(model.decode(z, mod), tgt) / 3
        for j, i in enumerate(ix):
            out[i] = {k: (v[j] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == len(ix) else None)
                      for k, v in o.items() if k in ("emb", "h")}
            if model.variant != "B0":
                out[i]["z2"] = o["z"][1][j]
                out[i]["codes"] = [c[j] for c in o["codes"]]
    return out, commit / len(by_mod), recon / len(by_mod)  # mean per modality


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/pilot/cache")
    ap.add_argument("--data", default="/tmp/pilot/data")
    ap.add_argument("--arm", default="A", choices=list(ARMS))
    ap.add_argument("--variant", default="B4")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--groups", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/tmp/pilot/train")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    items, dims = load(a.cache, a.data, a.arm)
    gid = {g: i for i, g in enumerate(sorted({it["group"] for it in items}))}
    mid = {m: i for i, m in enumerate(sorted(dims))}
    model = MNCMTokenizer(dims, a.variant)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    it = batches(items, a.groups, 2, rng)
    log, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        batch = next(it)
        out, commit, recon = run_model(model, batch)
        emb = torch.stack([o["emb"] for o in out])
        con = multi_positive_loss(emb, [gid[b["group"]] for b in batch], [mid[b["mod"]] for b in batch],
                                  model.logit_scale.exp().clamp(max=100))
        loss = con
        xrec = torch.tensor(0.0)
        if a.variant != "B0":
            loss = loss + recon + 0.25 * commit
            if a.variant == "B4":  # cross-reconstruction from another modality's L1+L2
                pairs = [(i, j) for i in range(len(batch)) for j in range(len(batch))
                         if batch[i]["group"] == batch[j]["group"] and batch[i]["mod"] != batch[j]["mod"]]
                pairs = rng.sample(pairs, min(64, len(pairs)))
                xs = []
                for i, j in pairs:
                    mj = batch[j]["mod"]
                    pred = model.decode((out[i]["z2"] + model.xq[mj]).unsqueeze(0), mj)[0]
                    xs.append(F.mse_loss(pred, batch[j]["target"]))
                xrec = torch.stack(xs).mean()
                loss = loss + 0.5 * xrec
            if a.variant == "B2":
                loss = loss - con  # reconstruction only
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == 1:
            rec = dict(step=step, loss=round(loss.item(), 4), contrastive=round(con.item(), 4),
                       recon=round(float(recon), 4), xrecon=round(xrec.item(), 4), commit=round(float(commit), 4),
                       batch=len(batch), s_per_step=round((time.time() - t0) / step, 3))
            log.append(rec)
            print(json.dumps(rec), flush=True)
    train_s = time.time() - t0
    # training-set sanity check: image->text and sound->text retrieval R@1/R@5 (any of the group's captions)
    model.eval()
    with torch.no_grad():
        embs, codes = {}, {}
        for mod in dims:
            its = [x for x in items if x["mod"] == mod]
            for k in range(0, len(its), 128):
                ch = its[k:k + 128]
                x, pad, _ = collate(ch)
                o = model(x, pad, mod)
                for j, c in enumerate(ch):
                    embs[c["id"]] = o["emb"][j]
                    if a.variant != "B0":
                        codes[c["id"]] = [cc[j].tolist() for cc in o["codes"][:2]]
    res = {}
    for q, c in (("image", "text"), ("speech", "text"), ("sound", "text"), ("text", "image")):
        Q = [x for x in items if x["mod"] == q and (q != "text" or not x["group"].startswith("clotho"))]
        C = [x for x in items if x["mod"] == c and (c != "text" or (not x["group"].startswith("clotho")) == (q != "sound"))]
        if not Q or not C:
            continue
        S = torch.stack([embs[x["id"]] for x in Q]) @ torch.stack([embs[x["id"]] for x in C]).T
        rank = S.argsort(1, descending=True)
        hit = torch.tensor([[C[r]["group"] == Q[i]["group"] for r in rank[i, :5].tolist()] for i in range(len(Q))])
        res[f"{q}->{c}"] = dict(R1=round(hit[:, 0].float().mean().item(), 3), R5=round(hit.any(1).float().mean().item(), 3),
                                n_query=len(Q), n_cand=len(C))
    usage = {}
    if a.variant != "B0":
        for lvl in (0, 1):
            per = collections.defaultdict(set)
            for x in items:
                for cidx in codes[x["id"]][lvl]:
                    per[cidx].add(x["mod"])
            usage[f"L{lvl+1}"] = dict(codes_used=len(per), multi_modality=sum(1 for v in per.values() if len(v) > 1))
        same = [codes[x["id"]][0] == codes[y["id"]][0] for x in items if x["mod"] == "image"
                for y in items if y["mod"] == "text" and y["group"] == x["group"]]
        usage["image_text_same_L1_code_rate"] = round(sum(same) / max(1, len(same)), 3)
    summary = dict(arm=a.arm, variant=a.variant, seed=a.seed, steps=a.steps, params_m=round(nparam / 1e6, 2),
                   train_s=round(train_s, 1), s_per_step=round(train_s / a.steps, 3),
                   peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                   first=log[0], last=log[-1], train_set_retrieval=res, code_usage=usage, dims=dims,
                   note="pilot = training items only; retrieval here is a training-set sanity check")
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(summary=summary, log=log), open(f"{a.out}/{a.arm}_{a.variant}_s{a.seed}.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
