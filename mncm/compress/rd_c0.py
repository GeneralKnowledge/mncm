"""Summarise C0-grid evaluations into rate-distortion tables (docs/compression-ladder.md §5).

Reads <eval>/*.<role>.c0.{json,npz}; groups runs by grid point (name without _s<seed>); builds two curves:
  task:  quality = hit@5 on the shared embedding, items = all queries of the four key directions; rate = shared payload
  recon: quality = per-item reconstruction quality at full depth (mean = R²), items = all items; rate = full payload
for two codings of the same codes: C0 (fixed-length container) and C0-ec (factorised entropy model, per-item random
access container; streamed bytes reported alongside). BD-rate C0-ec vs C0 with the paired hierarchical bootstrap.

  python -I mncm/compress/rd_c0.py --eval DIR --role val|test --out DIR [--boot 10000]
"""
import argparse, collections, glob, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import rd  # noqa: E402

DIRS = ["image->text", "text->image", "speech->text", "sound->text"]
MODS = ["image", "text", "speech", "sound"]


def load(ev, role):
    pts = collections.defaultdict(dict)
    for p in sorted(glob.glob(f"{ev}/*.{role}.c0.json")):
        j = json.load(open(p))
        z = np.load(p[:-5] + ".npz")
        point = re.sub(r"_s\d+$", "", j["name"])
        pts[point][j["seed"]] = (j, z)
    return pts


def build(pts, curve, coding):
    out, rows = [], []
    for point, seeds in sorted(pts.items()):
        ss = sorted(seeds)
        q, rate, raw, streamed = [], [], [], []
        for s in ss:
            j, z = seeds[s]
            if curve == "task":
                q.append(np.concatenate([z[f"hit5/{d}"] for d in DIRS if f"hit5/{d}" in z]))
                tag = "shared"
            else:
                q.append(np.concatenate([z[f"recq_full/{m}"] for m in MODS if f"recq_full/{m}" in z]))
                tag = "full"
            b = np.concatenate([z[f"bytes_{coding}_{tag}/{m}"] for m in MODS if f"bytes_{coding}_{tag}/{m}" in z])
            rate.append(b.mean())
            raw.append(j["raw_bits"][tag])
            st = [j["streamed_ec_bytes"][f"{tag}/{m}"] * len(z[f"ids/{m}"]) for m in MODS if f"{tag}/{m}" in j["streamed_ec_bytes"]]
            streamed.append(sum(st) / sum(len(z[f"ids/{m}"]) for m in MODS if f"ids/{m}" in z))
        L = min(len(x) for x in q)
        assert all(len(x) == L for x in q), f"{point}: seeds scored on different item sets"
        Q = np.stack(q)
        out.append(dict(name=point, rate=float(np.mean(rate)), q=Q))
        rows.append(dict(point=point, seeds=ss, raw_bits=raw[0], bytes=float(np.mean(rate)), streamed_ec_bytes=float(np.mean(streamed)),
                         quality_per_seed=[round(float(x), 4) for x in Q.mean(1)], quality_mean=float(Q.mean(1).mean()),
                         quality_sd=float(Q.mean(1).std(ddof=1)) if len(ss) > 1 else 0.0))
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--role", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--points-task", default="S1,S2,S3,S4,S5")
    ap.add_argument("--points-recon", default="S3,F2,F3,F4,F5")
    a = ap.parse_args()
    pts = load(a.eval, a.role)
    res, L = {}, [f"# C0 reference curve ({a.role})", "",
                  "Quality: task = hit@5 on the shared embedding over image→text, text→image, speech→text, sound→text queries "
                  "(mean = R@5); recon = per-item reconstruction quality at full depth (mean = R²). Bytes are real container "
                  "bytes per item (1-byte header + length varint + payload). C0 = fixed-length indices; C0-ec = factorised "
                  "entropy model fitted on training codes, each item coded on its own (random access); streamed = all items in "
                  "one range-coded stream. Shared model overhead is in each eval JSON (overhead_bytes).", ""]
    for curve, names in (("task", a.points_task.split(",")), ("recon", a.points_recon.split(","))):
        sel = {p: v for p, v in pts.items() if p.split("C0-", 1)[-1] in names}
        if len(sel) < 2:
            L += [f"{curve}: fewer than 2 grid points found, skipped", ""]
            continue
        c_fix, rows = build(sel, curve, "fixed")
        c_ec, rows_ec = build(sel, curve, "ec")
        L += [f"## {curve}", "", "| Point | seeds | raw bits | C0 bytes | C0-ec bytes | streamed ec bytes | quality mean ± sd | per seed |",
              "|---|---|---|---|---|---|---|---|"]
        for r, e in zip(rows, rows_ec):
            L.append(f"| {r['point']} | {len(r['seeds'])} | {r['raw_bits']} | {r['bytes']:.2f} | {e['bytes']:.2f} | {e['streamed_ec_bytes']:.2f} | "
                     f"{r['quality_mean']:.4f} ± {r['quality_sd']:.4f} | {r['quality_per_seed']} |")
        bd = rd.bootstrap_bd(c_fix, c_ec, B=a.boot)
        L += ["", f"BD-rate C0-ec vs C0: {bd['bd_rate']:.1f}% (95% CI {bd['ci95']}), passes §5.3 rule: {rd.passes(bd)}"
              if bd["bd_rate"] is not None else "BD-rate: no overlapping quality range", ""]
        res[curve] = dict(points=rows, points_ec=rows_ec, bd_ec_vs_fixed=bd)
    os.makedirs(a.out, exist_ok=True)
    open(f"{a.out}/RD_C0_{a.role}.md", "w").write("\n".join(L) + "\n")
    json.dump(res, open(f"{a.out}/rd_c0_{a.role}.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
