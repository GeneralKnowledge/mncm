"""Train one rung of the Phase 1a ladder (spec v2.2 §4.3, §4.5). Model selection on the validation split only.

Rungs: B0, B0lin, B1, B2, B3, B4; ablations via flags (--adv, --ell1, --levels, --k1).
Warm-up: the first --warmup fraction of steps run with quantisation off and the rung's own losses; vectors are
collected for the balanced codebook initialisation, then quantisation is switched on.
"""
import argparse, collections, json, math, os, random, resource, sys, time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MNCMTokenizer  # noqa: E402
from store import Store  # noqa: E402


class LinProj(nn.Module):
    """B0lin: one linear map per modality on the pooled encoder features."""

    def __init__(self, dims, emb=128):
        super().__init__()
        self.variant = "B0lin"
        self.mods = sorted(dims)
        self.proj = nn.ModuleDict({m: nn.Sequential(nn.LayerNorm(dims[m]), nn.Linear(dims[m], emb)) for m in dims})
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.quantise = False

    def forward(self, x, pad, modality, collect=False):
        m = (~pad).unsqueeze(-1).float()
        h = (x * m).sum(1) / m.sum(1)
        return dict(h=h.unsqueeze(1), emb=F.normalize(self.proj[modality](h), dim=-1))


def build(rung, dims, a):
    if rung == "B0lin":
        return LinProj(dims)
    return MNCMTokenizer(dims, "B0" if rung.startswith("B0") else rung[:2], ell=(a.ell1, 8, 32), K=(a.k1, 1024, 1024),
                         levels=a.levels)


class Sampler:
    """Batches of groups. Half the groups are random; the other half share a semantic category with a group already
    in the batch (hard negatives must come from a different group). 2 items per modality per group (1 image/sound)."""

    def __init__(self, store, rows, groups_per_batch, rng, hard_frac=0.5):
        self.store, self.rng, self.G, self.hard = store, rng, groups_per_batch, hard_frac
        self.by_group = collections.defaultdict(lambda: collections.defaultdict(list))
        for m, ix in rows.items():
            for i in ix:
                g = store.man[store.mods[m]["ids"][i]]["group"]
                self.by_group[g][m].append(i)
        self.groups = sorted(self.by_group)
        self.by_cat = collections.defaultdict(list)
        for g in self.groups:
            u = next(iter(self.by_group[g].items()))
            r = store.man[store.mods[u[0]]["ids"][u[1][0]]]
            for c in r["categories"]:
                self.by_cat[c].append(g)
        self.cats = {g: store.man[store.mods[next(iter(self.by_group[g]))]["ids"][next(iter(self.by_group[g].values()))[0]]]["categories"]
                     for g in self.groups}

    def __iter__(self):
        while True:
            chosen = self.rng.sample(self.groups, int(self.G * (1 - self.hard)))
            seen = set(chosen)
            tries = 0
            while len(chosen) < self.G and tries < 10 * self.G:
                tries += 1
                cs = self.cats[self.rng.choice(chosen)]
                if not cs:
                    continue
                g = self.rng.choice(self.by_cat[self.rng.choice(cs)])
                if g not in seen:
                    chosen.append(g); seen.add(g)
            while len(chosen) < self.G:
                g = self.rng.choice(self.groups)
                if g not in seen:
                    chosen.append(g); seen.add(g)
            batch = collections.defaultdict(list)  # modality -> [(row, group)]
            for g in chosen:
                for m, ix in self.by_group[g].items():
                    for i in self.rng.sample(ix, min(2 if m in ("text", "speech") else 1, len(ix))):
                        batch[m].append((i, g))
            yield batch


def multi_positive(emb, groups, mods, scale):
    """SupCon-style: positives = same group, other modality. Same-group items are never negatives; candidates are
    cross-modal only."""
    g = torch.as_tensor(groups, device=emb.device)
    m = torch.as_tensor(mods, device=emb.device)
    same_g = g[:, None] == g[None, :]
    diff_m = m[:, None] != m[None, :]
    pos = same_g & diff_m
    logits = (emb @ emb.T) * scale
    logits = logits.masked_fill(~diff_m, -1e9)
    logp = logits - torch.logsumexp(logits, 1, keepdim=True)
    has = pos.any(1)
    return (-(logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()


def step_losses(model, store, batch, rung, a, gid, mid, dev, collect, rng):
    embs, grp, mods = [], [], []
    recon, commit, adv = 0.0, 0.0, 0.0
    z2, tgt_by = {}, {}
    nm = 0
    for m, lst in batch.items():
        idx = [i for i, _ in lst]
        x, pad, tgt = store.batch(m, idx, dev)
        o = model(x, pad, m, collect=collect)
        embs.append(o["emb"]); grp += [gid[g] for _, g in lst]; mods += [mid[m]] * len(lst)
        if "z" in o:
            nm += 1
            commit = commit + o["commit"]
            recon = recon + sum(F.mse_loss(model.decode(z, m), tgt) for z in o["z"]) / len(o["z"])
            if a.adv > 0:
                logits = model.adversary(o["z"][0], a.adv)
                adv = adv + F.cross_entropy(logits, torch.full((len(lst),), model.mods.index(m), device=dev))
            for j, (_, g) in enumerate(lst):
                z2[(m, g, j)] = o["z"][1][j]
                tgt_by.setdefault((m, g), []).append(tgt[j])
    emb = torch.cat(embs)
    out = {}
    con = multi_positive(emb, grp, mods, model.logit_scale.exp().clamp(max=100))
    if rung in ("B0", "B0lin"):
        out["contrastive"] = con
        return con, out
    recon, commit = recon / nm, commit / nm
    loss = recon + (0.25 * commit if model.quantise else 0)
    out.update(recon=recon, commit=commit)
    if rung != "B2":
        loss = loss + con
        out["contrastive"] = con
    else:
        out["contrastive_monitor"] = con.detach()
    if rung in ("B4", "B1"):  # cross-reconstruction from another modality's L1+L2 (B1 gets the same losses as B4)
        keys = list(z2)
        pairs = [(k, (m2, k[1])) for k in keys for m2 in model.mods if m2 != k[0] and (m2, k[1]) in tgt_by]
        pairs = rng.sample(pairs, min(128, len(pairs)))
        if pairs:
            by_target = collections.defaultdict(list)  # batch the decodes per target modality (dims differ)
            for k, t in pairs:
                by_target[t[0]].append((k, t))
            xs = []
            for m2, lst in by_target.items():
                pred = model.decode(torch.stack([z2[k] for k, _ in lst]) + model.xq[m2], m2)
                tgt = torch.stack([torch.stack(tgt_by[t]).mean(0) for _, t in lst])
                xs.append(F.mse_loss(pred, tgt, reduction="none").mean(1))
            x = torch.cat(xs).mean()
            loss = loss + 0.5 * x
            out["xrecon"] = x
    if a.adv > 0:
        adv = adv / nm
        loss = loss + adv
        out["adversary"] = adv
    return loss, out


@torch.no_grad()
def embed(model, store, rows, dev, bs=256):
    """Returns per modality: emb (N x 128), z1/z2/z3 pooled (N x d), codes [L1 (N x l1), L2 (N x 8)], h pooled."""
    model.eval()
    out = {}
    for m, ix in rows.items():
        acc = collections.defaultdict(list)
        for k in range(0, len(ix), bs):
            x, pad, _ = store.batch(m, ix[k:k + bs], dev)
            o = model(x, pad, m)
            acc["emb"].append(o["emb"].cpu())
            acc["h"].append(o["h"].mean(1).cpu())
            if "z" in o:
                for lvl, z in enumerate(o["z"]):
                    acc[f"z{lvl + 1}"].append(z.mean(1).cpu())
                    acc[f"emb{lvl + 1}"].append(F.normalize(model.head(z.mean(1)), dim=-1).cpu())
                    acc[f"rec{lvl + 1}"].append(model.decode(z, m).cpu())
                if model.quantise:
                    for lvl, c in enumerate(o["codes"]):
                        acc[f"codes{lvl + 1}"].append(c.cpu())
        out[m] = {k: torch.cat(v) for k, v in acc.items()}
        out[m]["rows"] = ix
    model.train()
    return out


def quick_val(model, store, rows, dev):
    """Model-selection metric: mean R@5 over image->text, speech->text, sound->text on the validation split."""
    E = embed(model, store, rows, dev)
    rs = []
    for q, c in (("image", "text"), ("speech", "text"), ("sound", "text")):
        if q not in E or "text" not in E:
            continue
        qd = [store.man[store.mods[q]["ids"][i]] for i in E[q]["rows"]]
        cd = [store.man[store.mods[c]["ids"][i]] for i in E[c]["rows"]]
        ds = qd[0]["dataset"]
        ck = [j for j, r in enumerate(cd) if r["dataset"] == ds]
        S = E[q]["emb"] @ E[c]["emb"][ck].T
        top = S.topk(min(5, len(ck)), dim=1).indices
        cg = [cd[ck[j]]["group"] for j in range(len(ck))]
        rs.append(sum(any(cg[t] == qd[i]["group"] for t in top[i].tolist()) for i in range(len(qd))) / len(qd))
    return sum(rs) / len(rs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="B")
    ap.add_argument("--rung", default="B4", choices=["B0", "B0lin", "B1", "B2", "B3", "B4"])
    ap.add_argument("--name", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=30)
    ap.add_argument("--groups", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--k1", type=int, default=256)
    ap.add_argument("--ell1", type=int, default=1)
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--adv", type=float, default=0.0)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    name = a.name or f"{a.arm}_{a.rung}_s{a.seed}"
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = a.device
    store = Store(a.data, a.cache, a.arm)
    tr, va = store.select("train"), store.select("val")
    model = build(a.rung, store.dims(), a).to(dev)
    gid = {g: i for i, g in enumerate(sorted({store.man[store.mods[m]["ids"][i]]["group"] for m in tr for i in tr[m]}))}
    mid = {m: i for i, m in enumerate(sorted(store.mods))}
    sampler = Sampler(store, tr, a.groups, rng)
    steps_per_epoch = max(1, len(sampler.groups) // a.groups)
    steps = a.max_steps or int(a.epochs * steps_per_epoch)
    warm = int(a.warmup * steps) if a.rung not in ("B0", "B0lin") else 0
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log, best, best_state, init_info = [], -1.0, None, None
    t0 = time.time()
    it = iter(sampler)
    for step in range(1, steps + 1):
        if step == warm + 1 and warm > 0:
            init_info = model.init_codebooks(seed=a.seed)
            model.quantise = True
            best, best_state = -1.0, None  # select only among quantised checkpoints
        if warm == 0 and a.rung not in ("B0", "B0lin") and step == 1:
            model.quantise = True
        collect = (a.rung not in ("B0", "B0lin")) and (warm * 0.5 < step <= warm)
        loss, parts = step_losses(model, store, next(it), a.rung, a, gid, mid, dev, collect, rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == steps:
            v = quick_val(model, store, va, dev)
            rec = dict(step=step, loss=round(loss.item(), 4), **{k: round(float(x), 4) for k, x in parts.items()},
                       val_R5=round(v, 4), quantise=model.quantise, s_per_step=round((time.time() - t0) / step, 4))
            log.append(rec)
            print(json.dumps(rec), flush=True)
            if v > best and (model.quantise or a.rung in ("B0", "B0lin")):
                best = v
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    os.makedirs(a.out, exist_ok=True)
    info = dict(name=name, arm=a.arm, rung=a.rung, seed=a.seed, args=vars(a), steps=steps, warmup_steps=warm,
                steps_per_epoch=steps_per_epoch, n_train_groups=len(sampler.groups), best_val_R5=best,
                params_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 3), train_s=round(time.time() - t0, 1),
                peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else None,
                codebook_init=init_info, bits_per_item=(model.bits_per_item() if hasattr(model, "bits_per_item") and a.rung not in ("B0",) else None),
                log=log)
    torch.save(dict(state=best_state, info=info, dims=store.dims()), f"{a.out}/{name}.ckpt")
    json.dump(info, open(f"{a.out}/{name}.train.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "log"}))


if __name__ == "__main__":
    main()
