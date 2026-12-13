"""Per-item evaluation of one tokenizer checkpoint for rate-distortion curves (docs/compression-ladder.md §4-5).

For the given split it saves, per item: retrieval hit@5 on the shared embedding (L1+L2, emb2) for the four key
directions, reconstruction quality at L1+L2 and at the full depth, and real container bytes for the shared payload
(L1+L2) and the full payload (all levels), both fixed-length (C0) and with a factorised entropy model fitted on the
training split's codes (C0-ec). Works on Phase 1a checkpoints (ell from the defaults) and C0-grid checkpoints
(<name>.c0.json next to the checkpoint).

  python -I mncm/compress/eval_c0.py --data D --cache C --ckpt X.ckpt --role val|test --out DIR
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import coding  # noqa: E402
from evaluate import rows_info, candidates  # noqa: E402
from model import MNCMTokenizer  # noqa: E402
from store import Store  # noqa: E402
from train import embed  # noqa: E402

KEY = [("image", "text"), ("text", "image"), ("speech", "text"), ("sound", "text")]


def hits_at5(E, info, q, c, key):
    ck = candidates(info, q, c)
    cds = {info[c][j]["dataset"] for j in ck}
    qk = [i for i, r in enumerate(info[q]) if r["dataset"] in cds]
    if not ck or not qk:
        return [], np.zeros(0)
    S = (E[q][key][qk] @ E[c][key][ck].T)
    top = S.topk(min(5, len(ck)), dim=1).indices.numpy()
    cg = np.array([info[c][j]["group"] for j in ck])
    qg = np.array([info[q][i]["group"] for i in qk])
    return [info[q][i]["id"] for i in qk], (cg[top] == qg[:, None]).any(1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--role", choices=["val", "test"], default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-check", action="store_true", help="skip decode round-trip checks (faster)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, weights_only=False)
    info0 = ck["info"]
    args = info0["args"]
    side = a.ckpt[:-5] + ".c0.json"
    g = json.load(open(side)) if os.path.exists(side) else dict(ell2=8, ell3=32 if args.get("levels", 3) == 3 else 0, k2=1024)
    store = Store(a.data, a.cache, info0["arm"])
    model = MNCMTokenizer(store.dims(), info0["rung"][:2], ell=(args["ell1"], g["ell2"], g["ell3"] or 32),
                          K=(args["k1"], g["k2"], 1024), levels=3 if g["ell3"] else 2)
    model.quantise = True
    model.load_state_dict(ck["state"])
    model.to(a.device)
    nlev = len(model.levels)
    K = [args["k1"], g["k2"], 1024][:nlev]
    bits = coding.fixed_bits(K)

    Etr = embed(model, store, store.select("train"), a.device)
    E = embed(model, store, store.select(a.role), a.device)
    info = rows_info(store, E)
    # entropy models fitted on training codes: shared levels pooled over modalities, L3 per modality
    shared = coding.Factorised([torch.cat([Etr[m][f"codes{k + 1}"] for m in Etr]).numpy() for k in range(2)], K[:2])
    per_mod = {m: coding.Factorised([Etr[m][f"codes{k + 1}"].numpy() for k in range(nlev)], K) for m in Etr}

    res = dict(name=info0["name"], arm=info0["arm"], rung=info0["rung"], seed=info0["seed"], role=a.role, grid=g,
               raw_bits=dict(shared=args["ell1"] * bits[0] + g["ell2"] * bits[1],
                             full=args["ell1"] * bits[0] + g["ell2"] * bits[1] + (g["ell3"] * bits[2] if nlev == 3 else 0)))
    arrays = {}
    for q, c in KEY:
        if q in E and c in E:
            ids, h = hits_at5(E, info, q, c, "emb2")
            arrays[f"hit5/{q}->{c}"] = h
            arrays[f"ids/{q}->{c}"] = np.array(ids)
    for m in E:
        tgt = store.mods[m]["target"][torch.as_tensor(E[m]["rows"])]
        var = ((tgt - tgt.mean(0)) ** 2).sum(1).mean()
        for tag, k in (("shared", 2), ("full", nlev)):
            err = ((E[m][f"rec{k}"] - tgt) ** 2).sum(1)
            arrays[f"recq_{tag}/{m}"] = (1 - err / var).numpy().astype(np.float32)  # mean over items = R²
        cs = [E[m][f"codes{k + 1}"].numpy() for k in range(nlev)]
        n = len(E[m]["rows"])
        for tag, L in (("shared", 2), ("full", nlev)):
            fixed, ent = np.zeros(n), np.zeros(n)
            em = shared
            if tag == "full" and nlev == 3:  # shared levels with the pooled model, L3 with the modality's own
                em = coding.Factorised.__new__(coding.Factorised)
                em.K, em.p = K, shared.p + [per_mod[m].p[2]]
            for i in range(n):
                sym = [cs[k][i] for k in range(L)]
                fixed[i] = len(coding.item_bytes(m, sym, bits=bits[:L], check=not a.no_check)[0])
                ent[i] = len(coding.item_bytes(m, sym, model=em, check=not a.no_check)[0])
            arrays[f"bytes_fixed_{tag}/{m}"] = fixed
            arrays[f"bytes_ec_{tag}/{m}"] = ent
            res.setdefault("streamed_ec_bytes", {})[f"{tag}/{m}"] = coding.stream_bytes([[cs[k][i] for k in range(L)] for i in range(n)], em)
        arrays[f"ids/{m}"] = np.array([info[m][i]["id"] for i in range(n)])
    # shared overhead (bytes at fp16 for parameters needed to decode; entropy tables at 16 bits)
    dec_params = sum(p.numel() for n_, p in model.named_parameters() if n_.startswith(("levels", "dec", "head")))
    cb = sum(b.numel() for n_, b in model.named_buffers() if n_.endswith(".codebook"))
    res["overhead_bytes"] = dict(decoder_and_codebooks_fp16=int((dec_params + cb) * 2), codebooks_fp16=int(cb * 2),
                                 entropy_tables=shared.overhead_bytes() + (sum(1024 * coding.PROB_BITS // 8 for _ in per_mod) if nlev == 3 else 0))
    res["summary"] = {k: float(np.mean(v)) for k, v in arrays.items() if not k.startswith("ids/") and len(v)}
    os.makedirs(a.out, exist_ok=True)
    base = f"{a.out}/{info0['name']}.{a.role}.c0"
    np.savez_compressed(base + ".npz", **arrays)
    json.dump(res, open(base + ".json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "summary"}))
    print(json.dumps(res["summary"], indent=0)[:2000])


if __name__ == "__main__":
    main()
