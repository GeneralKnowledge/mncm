"""Evaluate a trained rung (spec v2.2 §4.6, §4.7).

--role val    : model selection numbers (validation split)
--role final  : test (in-distribution) + category-OOD + corruption robustness. Run once, after the ladder is fixed.

B0 checkpoints also produce the budget-matched baselines (88 bits): B0-budget-sq (learned 8-dim linear map,
11-bit uniform scalar quantisation, fixed per-dimension ranges from training data) and B0-budget-pq (8 x 16-dim
product quantisation, 2,048 centroids = 11 bits each). Nothing per item is stored besides the 88 bits.
"""
import argparse, collections, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import kmeans  # noqa: E402
from store import Store  # noqa: E402
from train import build, embed, multi_positive  # noqa: E402

PAIRS = [("image", "text"), ("text", "image"), ("speech", "text"), ("text", "speech"), ("image", "speech"),
         ("speech", "image"), ("sound", "text"), ("text", "sound")]
CORRUPTIONS = {"speech": ["noise10", "noise0"], "image": ["crop60", "down64"], "text": ["worddrop15"]}
BITS = 88


def rows_info(store, E):
    return {m: [store.man[store.mods[m]["ids"][i]] for i in E[m]["rows"]] for m in E}


def candidates(info, q, c):
    """Candidates of modality c from the same dataset as the queries (Flickr8k vs Clotho)."""
    ds = {r["dataset"] for r in info[q]}
    return [j for j, r in enumerate(info[c]) if r["dataset"] in ds]


def retrieval(Sfun, info, q, c, ks=(1, 5, 10)):
    ck = candidates(info, q, c)
    cds = {info[c][j]["dataset"] for j in ck}
    qk = [i for i, r in enumerate(info[q]) if r["dataset"] in cds]  # only queries whose dataset has this modality
    if not ck or not qk:
        return None
    S = Sfun(q, c, ck)[qk]  # Nq x Nc
    cg = np.array([info[c][j]["group"] for j in ck])
    qg = np.array([info[q][i]["group"] for i in qk])
    order = torch.argsort(S, dim=1, descending=True).numpy()
    hit = cg[order] == qg[:, None]
    first = hit.argmax(1)
    res = {f"R@{k}": round(float(hit[:, :k].any(1).mean()), 4) for k in ks}
    res.update(median_rank=float(np.median(first + 1)), n_query=len(qg), n_cand=len(ck))
    return res


def code_overlap(c1a, c2a, c1b, c2b, jaccard=False):
    """All-pairs scores between code sets a (Na) and b (Nb): L1 identity (any position), L2 ordered match fraction."""
    l1 = (c1a[:, None, :, None] == c1b[None, :, None, :]).any(-1).any(-1).float()
    l2o = (c2a[:, None, :] == c2b[None, :, :]).float().mean(-1)
    return l1, l2o, None


def overlap_aligned(a1, a2, b1, b2):
    """Element-wise (row i of a vs row i of b): L1 any-shared, L2 ordered match fraction, set Jaccard over L1+L2."""
    l1 = (a1[:, :, None] == b1[:, None, :]).any(-1).any(-1).float()
    l2o = (a2 == b2).float().mean(-1)
    K1 = int(max(a1.max(), b1.max())) + 1
    ta, tb = torch.cat([a1, a2 + K1], 1).tolist(), torch.cat([b1, b2 + K1], 1).tolist()
    jac = torch.tensor([len(set(x) & set(y)) / max(1, len(set(x) | set(y))) for x, y in zip(ta, tb)])
    return l1, l2o, jac


def nmi(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n == 0:
        return None
    ca, cb = collections.Counter(a), collections.Counter(b)
    cab = collections.Counter(zip(a, b))
    mi = sum(v / n * math.log((v / n) / ((ca[x] / n) * (cb[y] / n))) for (x, y), v in cab.items())
    ha = -sum(v / n * math.log(v / n) for v in ca.values())
    hb = -sum(v / n * math.log(v / n) for v in cb.values())
    return round(mi / max(1e-12, math.sqrt(ha * hb)), 4) if ha > 0 and hb > 0 else 0.0


def bootstrap(x, n=1000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return dict(mean=round(float(x.mean()), 4), ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)])


def shared_code_metrics(E, info, seed=0):
    """§4.6 three levels + category-matched chance + counter-examples + codebook diagnostics."""
    rng = random.Random(seed)
    out = {}
    for q, c in [("image", "text"), ("speech", "text"), ("image", "speech"), ("sound", "text")]:
        if q not in E or c not in E or "codes1" not in E[q]:
            continue
        ck = candidates(info, q, c)
        cg = collections.defaultdict(list)
        for j in ck:
            cg[info[c][j]["group"]].append(j)
        by_prim = collections.defaultdict(list)
        for j in ck:
            by_prim[info[c][j]["primary"]].append(j)
        pairs, ctrl = [], []
        for i, r in enumerate(info[q]):
            for j in cg.get(r["group"], []):
                pairs.append((i, j))
                alt = [k for k in by_prim.get(r["primary"], []) if info[c][k]["group"] != r["group"]] if r["primary"] != "other" else []
                ctrl.append((i, rng.choice(alt)) if alt else None)
        if not pairs:
            continue
        A1, A2, B1, B2 = E[q]["codes1"], E[q]["codes2"], E[c]["codes1"], E[c]["codes2"]
        qi = torch.tensor([p[0] for p in pairs]); cj = torch.tensor([p[1] for p in pairs])
        same_pos = (A1[qi] == B1[cj]).float()  # per L1 position
        tup = ((A1[qi] == B1[cj]).all(1) & (A2[qi] == B2[cj]).all(1)).float()
        # chance of identical L1 (position 0) from the two modalities' own code marginals
        K = int(max(A1.max(), B1.max())) + 1
        pa = torch.bincount(A1[:, 0], minlength=K).float(); pa /= pa.sum()
        pb = torch.bincount(B1[:, 0], minlength=K).float(); pb /= pb.sum()
        chance = float((pa * pb).sum())
        l1, l2o, jac = overlap_aligned(A1[qi], A2[qi], B1[cj], B2[cj])
        paired = dict(l1=l1.numpy(), l2o=l2o.numpy(), jac=jac.numpy())
        diffs = collections.defaultdict(list)
        ks = [k for k, ctl in enumerate(ctrl) if ctl is not None]
        if ks:
            ci_ = torch.tensor([ctrl[k][0] for k in ks]); cj_ = torch.tensor([ctrl[k][1] for k in ks])
            cl1, cl2o, cjac = overlap_aligned(A1[ci_], A2[ci_], B1[cj_], B2[cj_])
            kk = np.array(ks)
            diffs["l1"] = list(paired["l1"][kk] - cl1.numpy())
            diffs["l2o"] = list(paired["l2o"][kk] - cl2o.numpy())
            diffs["jac"] = list(paired["jac"][kk] - cjac.numpy())
        out[f"{q}-{c}"] = dict(
            n_pairs=len(pairs),
            identity=dict(L1_same_per_position=[round(float(x), 4) for x in same_pos.mean(0)], L1_L2_tuple_same=round(float(tup.mean()), 4),
                          L1_chance_from_marginals=round(chance, 4), L1_ratio_over_chance=round(float(same_pos[:, 0].mean()) / max(chance, 1e-9), 2)),
            composition=dict(L1_any_shared=round(float(l1.mean()), 4), L2_ordered_match=round(float(l2o.mean()), 4),
                             jaccard_L1L2=round(float(jac.mean()), 4), NMI_L1=nmi(A1[qi, 0].tolist(), B1[cj, 0].tolist())),
            category_matched=dict(n=len(diffs["l1"]), **{f"{k}_paired_minus_category_matched": bootstrap(v, seed=seed) for k, v in diffs.items()}))
    # codebook diagnostics + counter-examples
    diag = {}
    for lvl in (1, 2):
        key = f"codes{lvl}"
        if not all(key in E[m] for m in E):
            continue
        use = collections.defaultdict(collections.Counter)
        for m in E:
            for row in E[m][key].tolist():
                for code in row:
                    use[code][m] += 1
        tot = collections.Counter()
        for code, cnt in use.items():
            tot.update(cnt)
        freq = torch.tensor([sum(v.values()) for v in use.values()], dtype=torch.float)
        p = freq / freq.sum()
        multi = [code for code, cnt in use.items() if sum(1 for m in cnt if cnt[m] >= 3) >= 2]
        even = []
        for code in multi:
            share = np.array([use[code][m] / tot[m] for m in E if tot[m]])
            share = share / share.sum()
            even.append(float(-(share * np.log(share + 1e-12)).sum() / math.log(len(share))))
        diag[f"L{lvl}"] = dict(codes_used=len(use), perplexity=round(float(torch.exp(-(p * p.log()).sum())), 1),
                               used_by_2plus_modalities=len(multi), share_multi=round(len(multi) / max(1, len(use)), 4),
                               mean_modality_evenness_of_multi_codes=round(float(np.mean(even)), 4) if even else None,
                               per_modality_codes_used={m: sum(1 for cnt in use.values() if cnt[m] > 0) for m in E})
    # counter-examples on L1 position 0: cross-modal co-occurrence with different group AND no shared category
    if all("codes1" in E[m] for m in E):
        by_code = collections.defaultdict(list)
        for m in E:
            for i, row in enumerate(E[m]["codes1"][:, 0].tolist()):
                by_code[row].append((m, i))
        top = sorted(by_code, key=lambda k: -len({m for m, _ in by_code[k]}) * len(by_code[k]))[:10]
        ce = []
        for code in top:
            mem = by_code[code]
            mods = sorted({m for m, _ in mem})
            if len(mods) < 2:
                continue
            tot_pairs, bad, ex = 0, 0, []
            for _ in range(300):
                (m1, i1), (m2, i2) = rng.sample(mem, 2)
                if m1 == m2:
                    continue
                r1, r2 = info[m1][i1], info[m2][i2]
                tot_pairs += 1
                if r1["group"] != r2["group"] and not set(r1["categories"]) & set(r2["categories"]):
                    bad += 1
                    if len(ex) < 3:
                        ex.append([r1["id"], r2["id"]])
            ce.append(dict(code=code, modalities=mods, members=len(mem), cross_modal_pairs_sampled=tot_pairs,
                           unrelated_rate=round(bad / max(1, tot_pairs), 4), examples=ex))
        diag["counter_examples_L1"] = ce
    out["codebook"] = diag
    return out


def probe(Xtr, ytr, Xte, yte, steps=300, seed=0):
    """Multinomial logistic regression (L2), standardised inputs. Returns accuracy and macro-F1."""
    torch.manual_seed(seed)
    if len(ytr) > 20000:  # bounded cost: fixed random subsample of the training items
        sel = torch.randperm(len(ytr), generator=torch.Generator().manual_seed(seed))[:20000]
        Xtr, ytr = Xtr[sel], [ytr[i] for i in sel.tolist()]
    classes = sorted(set(ytr))
    if len(classes) < 2:
        return None
    ci = {c: i for i, c in enumerate(classes)}
    keep = [i for i, y in enumerate(yte) if y in ci]
    Xte, yte = Xte[keep], [yte[i] for i in keep]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    yt = torch.tensor([ci[y] for y in ytr])
    W = torch.zeros(Xtr.shape[1], len(classes), requires_grad=True)
    b = torch.zeros(len(classes), requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Xtr @ W + b, yt) + 1e-3 * W.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    pred = (Xte @ W + b).argmax(1).tolist()
    y = [ci[v] for v in yte]
    acc = float(np.mean([p == t for p, t in zip(pred, y)])) if y else None
    f1s = []
    for k in range(len(classes)):
        tp = sum(p == k and t == k for p, t in zip(pred, y)); fp = sum(p == k and t != k for p, t in zip(pred, y))
        fn = sum(p != k and t == k for p, t in zip(pred, y))
        if tp + fn:
            f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    return dict(acc=round(acc, 4) if acc is not None else None, macro_f1=round(float(np.mean(f1s)), 4) if f1s else None,
                n_classes=len(classes), chance_majority=round(max(collections.Counter(yte).values()) / max(1, len(yte)), 4) if yte else None)


def probes(Etr, info_tr, E, info, reps):
    res = {}
    for rep in reps:
        if not all(rep in Etr[m] for m in Etr) or len({Etr[m][rep].shape[1] for m in Etr}) > 1:
            continue  # missing, or per-modality spaces of different width (B0lin's raw pooled features)
        Xtr = torch.cat([Etr[m][rep] for m in Etr]); Xte = torch.cat([E[m][rep] for m in E])
        mod_tr = [m for m in Etr for _ in range(len(Etr[m][rep]))]; mod_te = [m for m in E for _ in range(len(E[m][rep]))]
        sem_tr = [r["primary"] for m in Etr for r in info_tr[m]]; sem_te = [r["primary"] for m in E for r in info[m]]
        mtr = [i for i, s in enumerate(sem_tr) if s != "other"]; mte = [i for i, s in enumerate(sem_te) if s != "other"]
        res[rep] = dict(modality=probe(Xtr, mod_tr, Xte, mod_te),
                        semantic=probe(Xtr[mtr], [sem_tr[i] for i in mtr], Xte[mte], [sem_te[i] for i in mte]))
    return res


def reconstruction(E, store):
    res = {}
    for m, v in E.items():
        tgt = store.mods[m]["target"][torch.as_tensor(v["rows"])]
        lv = {}
        for k in (1, 2, 3):
            if f"rec{k}" in v:
                p = v[f"rec{k}"]
                r2 = 1 - ((p - tgt) ** 2).sum() / ((tgt - tgt.mean(0)) ** 2).sum()
                lv[f"L1..L{k}"] = dict(R2=round(float(r2), 4), cosine=round(float(F.cosine_similarity(p, tgt, dim=1).mean()), 4))
        if lv:
            res[m] = lv
    return res


def within_category(E, info, key="emb"):
    """image->text and sound->text where candidates are only captions of the query's primary category."""
    res = {}
    for q in ("image", "sound"):
        if q not in E or "text" not in E:
            continue
        hits, n = 0, 0
        ck = candidates(info, q, "text")
        by_p = collections.defaultdict(list)
        for j in ck:
            by_p[info["text"][j]["primary"]].append(j)
        for i, r in enumerate(info[q]):
            cs = by_p.get(r["primary"], [])
            if r["primary"] == "other" or len({info["text"][j]["group"] for j in cs}) < 5:
                continue
            S = E[q][key][i] @ E["text"][key][cs].T
            hits += info["text"][cs[int(S.argmax())]]["group"] == r["group"]
            n += 1
        res[f"{q}->text"] = dict(R1=round(hits / max(1, n), 4), n_query=n)
    return res


def budget_baselines(Etr, info_tr, E, info, seed=0):
    """B0-budget at exactly 88 bits per item (§4.5)."""
    torch.manual_seed(seed)
    out = {}
    # (a) learned 8-dim linear map, trained with the multi-positive loss on frozen B0 embeddings
    mods = sorted(Etr)
    mid = {m: i for i, m in enumerate(mods)}
    X = torch.cat([Etr[m]["emb"] for m in mods])
    groups = [r["group"] for m in mods for r in info_tr[m]]
    gi = {g: i for i, g in enumerate(sorted(set(groups)))}
    G = torch.tensor([gi[g] for g in groups]); M = torch.tensor([mid[m] for m in mods for _ in range(len(Etr[m]["emb"]))])
    lin = torch.nn.Linear(X.shape[1], 8)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
    rng = np.random.default_rng(seed)
    for _ in range(600):
        idx = torch.as_tensor(rng.choice(len(X), min(1024, len(X)), replace=False))
        loss = multi_positive(F.normalize(lin(X[idx]), dim=-1), G[idx].tolist(), M[idx].tolist(), 1 / 0.07)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Ztr = lin(X)
        lo, hi = torch.quantile(Ztr, 0.001, dim=0), torch.quantile(Ztr, 0.999, dim=0)

        def sq(Z):
            q = torch.round((Z.clamp(lo, hi) - lo) / (hi - lo) * (2 ** 11 - 1))
            return q / (2 ** 11 - 1) * (hi - lo) + lo

        sqE = {m: dict(emb=F.normalize(sq(lin(E[m]["emb"])), dim=-1)) for m in E}
        sqE_cont = {m: dict(emb=F.normalize(lin(E[m]["emb"]), dim=-1)) for m in E}
    # (b) product quantisation of the 128-d embedding: 8 sub-vectors x 2,048 centroids (11 bits)
    sub = X.shape[1] // 8
    cbs = [kmeans(X[:, k * sub:(k + 1) * sub], 2048, iters=10, seed=seed) for k in range(8)]

    def pq(Z):
        parts = []
        for k in range(8):
            zk = F.normalize(Z[:, k * sub:(k + 1) * sub], dim=-1)
            parts.append(cbs[k][(zk @ cbs[k].T).argmax(1)] * Z[:, k * sub:(k + 1) * sub].norm(dim=1, keepdim=True).mean())
        return F.normalize(torch.cat(parts, 1), dim=-1)

    pqE = {m: dict(emb=pq(E[m]["emb"])) for m in E}
    with torch.no_grad():
        sq_tr = {m: dict(emb=F.normalize(sq(lin(Etr[m]["emb"])), dim=-1)) for m in Etr}
    pq_tr = {m: dict(emb=pq(Etr[m]["emb"])) for m in Etr}
    out["probes"] = {"B0-budget-sq-88bit": probes(sq_tr, info_tr, sqE, info, ["emb"])["emb"],
                     "B0-budget-pq-88bit": probes(pq_tr, info_tr, pqE, info, ["emb"])["emb"]}
    for name, EE in (("B0-budget-sq-88bit", sqE), ("B0-budget-sq-continuous-8d", sqE_cont), ("B0-budget-pq-88bit", pqE)):
        out[name] = {f"{q}->{c}": retrieval(lambda q, c, ck, EE=EE: EE[q]["emb"] @ EE[c]["emb"][ck].T, info, q, c)
                     for q, c in PAIRS if q in EE and c in EE}
    out["accounting"] = dict(bits_per_item=BITS, sq=dict(dims=8, bits_per_dim=11, per_item_overhead_bits=0,
                                                         shared_tables="linear map 128x8 + per-dim ranges (fp32)"),
                             pq=dict(subvectors=8, centroids=2048, bits_per_sub=11, per_item_overhead_bits=0,
                                     shared_tables=f"8 x 2048 x {sub} fp32 codebooks + one global norm"))
    return out


def costs(model, store, dev):
    """Per-item encode FLOPs and CPU latency (batch 1), shared-table sizes, retrieval cost per candidate."""
    model = model.to("cpu").eval()
    res = {}
    for m in store.mods:
        x, pad, _ = store.batch(m, [0], "cpu")
        req = [p.requires_grad for p in model.parameters()]
        for p in model.parameters():
            p.requires_grad_(False)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x, pad, m)
        for p, r in zip(model.parameters(), req):
            p.requires_grad_(r)
        t = time.time()
        with torch.no_grad():
            for _ in range(20):
                model(x, pad, m)
        res[m] = dict(encode_mflops=round(fc.get_total_flops() / 1e6, 2), cpu_ms=round((time.time() - t) / 20 * 1000, 2))
    tables = 0
    for name, buf in model.named_buffers():
        if name.endswith("codebook"):
            tables += buf.numel() * 4
    model.to(dev)
    return dict(per_modality=res, trainable_params=sum(p.numel() for p in model.parameters()), codebook_bytes=tables)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--role", choices=["val", "final"], default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, weights_only=False)
    info0 = ck["info"]
    args = argparse.Namespace(**info0["args"])
    store = Store(a.data, a.cache, info0["arm"])
    model = build(info0["rung"], store.dims(), args)
    if info0["rung"] not in ("B0", "B0lin"):
        model.quantise = True
    model.load_state_dict(ck["state"])
    model.to(a.device)
    Etr = embed(model, store, store.select("train"), a.device)
    info_tr = rows_info(store, Etr)
    roles = ["val"] if a.role == "val" else ["test", "ood"]
    result = dict(name=info0["name"], arm=info0["arm"], rung=info0["rung"], seed=info0["seed"], role=a.role,
                  best_val_R5=info0["best_val_R5"], bits_per_item=info0.get("bits_per_item"))
    for role in roles:
        E = embed(model, store, store.select(role), a.device)
        info = rows_info(store, E)
        r = {}
        keys = ["emb"] + [k for k in ("emb1", "emb2") if k in next(iter(E.values()))]
        r["retrieval"] = {k: {f"{q}->{c}": retrieval(lambda q, c, ck, k=k: E[q][k] @ E[c][k][ck].T, info, q, c)
                              for q, c in PAIRS if q in E and c in E} for k in keys}
        if "codes1" in next(iter(E.values())):
            def code_score(q, c, ck):
                out = []
                for s0 in range(0, len(E[q]["codes1"]), 256):  # chunked to bound memory
                    sl = slice(s0, s0 + 256)
                    l1, l2o, _ = code_overlap(E[q]["codes1"][sl], E[q]["codes2"][sl], E[c]["codes1"][ck], E[c]["codes2"][ck], jaccard=False)
                    # codes alone decide the score; exact ties are broken by a fixed random (uninformative) order
                    g = torch.Generator().manual_seed(0)
                    out.append(l1 * 8 + l2o * 8 + 1e-3 * torch.rand(l1.shape, generator=g))
                return torch.cat(out)
            r["retrieval"]["codes_only"] = {f"{q}->{c}": retrieval(code_score, info, q, c) for q, c in PAIRS if q in E and c in E}
            r["shared_codes"] = shared_code_metrics(E, info)
            # B1 has a separate codebook per modality: equal indices across modalities mean nothing there
            r["shared_codes"]["codes_comparable_across_modalities"] = info0["rung"] != "B1"
        # bridging: image <-> sound (never directly paired): category precision@10 vs base rate
        if "image" in E and "sound" in E:
            S = E["image"]["emb"] @ E["sound"]["emb"].T
            top = S.topk(min(10, S.shape[1]), dim=1).indices
            prec = [np.mean([bool(set(info["image"][i]["categories"]) & set(info["sound"][j]["categories"])) for j in top[i].tolist()])
                    for i in range(len(info["image"]))]
            base = np.mean([np.mean([bool(set(ri["categories"]) & set(rj["categories"])) for rj in info["sound"]]) for ri in info["image"]])
            r["bridging_image_sound"] = dict(category_precision_at_10=round(float(np.mean(prec)), 4), base_rate=round(float(base), 4))
        r["probes"] = probes(Etr, info_tr, E, info, ["emb", "h", "z1", "z2", "z3"])
        r["reconstruction"] = reconstruction(E, store)
        r["within_category"] = within_category(E, info)
        if info0["rung"] == "B0":
            r["budget"] = budget_baselines(Etr, info_tr, E, info)
        if role == "test" or role == "ood":
            rob = {}
            for mod, kinds in CORRUPTIONS.items():
                for kind in kinds:
                    try:
                        cs = Store(a.data, a.cache, info0["arm"], corruption={mod: kind}, stats=store.stats)
                    except FileNotFoundError:
                        continue
                    sel = cs.select(role)
                    if not sel.get(mod):
                        continue
                    Ec = embed(model, cs, {mod: sel[mod]}, a.device)[mod]
                    ids_c = [cs.mods[mod]["ids"][i] for i in sel[mod]]
                    pos = {store.mods[mod]["ids"][i]: k for k, i in enumerate(E[mod]["rows"])}
                    kk = [pos[u] for u in ids_c if u in pos]
                    ci = [n for n, u in enumerate(ids_c) if u in pos]
                    rr = dict(n=len(kk))
                    if "codes1" in Ec:
                        rr["L1_same_as_clean"] = round(float((Ec["codes1"][ci] == E[mod]["codes1"][kk]).all(1).float().mean()), 4)
                        _, l2o, jac = overlap_aligned(Ec["codes1"][ci], Ec["codes2"][ci], E[mod]["codes1"][kk], E[mod]["codes2"][kk])
                        rr.update(L2_ordered_match=round(float(l2o.mean()), 4), jaccard_L1L2=round(float(jac.mean()), 4))
                    # retrieval of the clean partner modality from corrupted queries
                    partner = "text" if mod != "text" else ("image" if "image" in E else None)
                    if partner:
                        infoc = dict(info)
                        infoc[mod] = [info[mod][k] for k in kk]
                        Ecq = {mod: Ec["emb"][ci]}
                        rr["retrieval_vs_clean_partner"] = retrieval(lambda q, c, ck: Ecq[q] @ E[c]["emb"][ck].T, infoc, mod, partner)
                    rob[f"{mod}:{kind}"] = rr
            r["robustness"] = rob
        result[role] = r
    result["costs"] = costs(model, store, a.device)
    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/{info0['name']}.{a.role}.json"
    json.dump(result, open(path, "w"), indent=1, default=float)
    print(path)


if __name__ == "__main__":
    main()
