"""Summarise the Phase 1a ladder into SUMMARY.md + summary.json (spec v2.2 §4.7 gate).

Gate rule used here (pre-registered): a shared configuration "beats" a baseline on a metric when its WORST seed is
better than the baseline's BEST seed (non-overlapping seed ranges, 3 seeds each).
"""
import argparse, collections, glob, json

import numpy as np

KEY_PAIRS = ["image->text", "text->image", "speech->text", "sound->text"]


def load(out):
    ev = collections.defaultdict(dict)
    for p in glob.glob(f"{out}/eval/*.json"):
        r = json.load(open(p))
        ev[r["name"]][r["role"]] = r
    return ev


def cfg(name):
    arm, rest = name.split("_", 1)
    c, seed = rest.rsplit("_s", 1)
    return arm, c, int(seed)


def r5(res, pair, rep="emb"):
    x = res.get("retrieval", {}).get(rep, {}).get(pair)
    return x["R@5"] if x else None


def mean_r5(res, rep="emb", pairs=KEY_PAIRS):
    v = [r5(res, p, rep) for p in pairs]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def budget_mean(res, kind):
    b = res.get("budget", {}).get(kind, {})
    v = [b[p]["R@5"] for p in KEY_PAIRS if b.get(p)]
    return float(np.mean(v)) if v else None


def sem_probe(res, rep):
    p = res.get("probes", {}).get(rep, {}).get("semantic")
    return p["acc"] if p else None


def fmt(v):
    if not v:
        return "—"
    v = [x for x in v if x is not None]
    if not v:
        return "—"
    return f"{np.mean(v):.3f}" + (f" [{min(v):.3f}–{max(v):.3f}]" if len(v) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev = load(a.out)
    by = collections.defaultdict(lambda: collections.defaultdict(list))  # arm -> config -> [(seed, evals)]
    for name, roles in ev.items():
        arm, c, seed = cfg(name)
        by[arm][c].append((seed, roles))
    lines = ["# Phase 1a summary", "",
             "Numbers are mean [min–max over seeds]. Retrieval = mean R@5 over image→text, text→image, speech→text, sound→text "
             "(any caption of the item's group counts). Val = model-selection split; Test = official test (in-distribution); "
             "OOD = held-out categories.", ""]
    summary = {}
    for arm in sorted(by):
        lines += [f"## Arm {arm}", "", "| Config | seeds | Val | Test | OOD | Test, codes only | Semantic probe on z2 (test) | Modality probe on z1 (test) |",
                  "|---|---|---|---|---|---|---|---|"]
        rows = {}
        for c in sorted(by[arm]):
            runs = by[arm][c]
            val = [mean_r5(r["val"]["val"]) for _, r in runs if "val" in r]
            te = [mean_r5(r["final"]["test"]) for _, r in runs if "final" in r]
            oo = [mean_r5(r["final"]["ood"]) for _, r in runs if "final" in r]
            co = [mean_r5(r["final"]["test"], "codes_only") for _, r in runs if "final" in r]
            sp = [sem_probe(r["final"]["test"], "z2" if c != "B0" and c != "B0lin" else "emb") for _, r in runs if "final" in r]
            mp = [(r["final"]["test"].get("probes", {}).get("z1", {}).get("modality") or {}).get("acc") for _, r in runs if "final" in r]
            rows[c] = dict(seeds=len(runs), val=val, test=te, ood=oo, codes_only=co, sem=sp)
            lines.append(f"| {c} | {len(runs)} | {fmt(val)} | {fmt(te)} | {fmt(oo)} | {fmt(co)} | {fmt(sp)} | {fmt(mp)} |")
            if c == "B0":
                for kind in ("B0-budget-sq-88bit", "B0-budget-pq-88bit", "B0-budget-sq-continuous-8d"):
                    bt = [budget_mean(r["final"]["test"], kind) for _, r in runs if "final" in r]
                    bo = [budget_mean(r["final"]["ood"], kind) for _, r in runs if "final" in r]
                    bv = [budget_mean(r["val"]["val"], kind) for _, r in runs if "val" in r]
                    bs = [((r["final"]["test"].get("budget", {}).get("probes", {}).get(kind) or {}).get("semantic") or {}).get("acc")
                          for _, r in runs if "final" in r]
                    rows[kind] = dict(seeds=len(runs), val=bv, test=bt, ood=bo, sem=bs)
                    lines.append(f"| {kind} | {len(runs)} | {fmt(bv)} | {fmt(bt)} | {fmt(bo)} | — | {fmt(bs)} | — |")
        lines.append("")
        # shared-code detail for seed-0 shared configs
        lines += ["Shared-code metrics (test, seed 0): image–text and sound–text pairs", "",
                  "| Config | L1 same (img–txt) | ×chance | paired − category-matched, L1 (img–txt) | Jaccard L1+L2 | L1 codes used | used by ≥2 modalities | sound–text L1 same | paired − cat-matched (snd–txt) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(by[arm]):
            r0 = dict(by[arm][c]).get(0, {})
            sc = r0.get("final", {}).get("test", {}).get("shared_codes")
            if not sc:
                continue
            if sc.get("codes_comparable_across_modalities") is False:
                lines.append(f"| {c} | n/a (separate codebooks) | | | | {sc.get('codebook', {}).get('L1', {}).get('codes_used', '—')} | 0 by construction | n/a | |")
                continue
            it, st, cb = sc.get("image-text", {}), sc.get("sound-text", {}), sc.get("codebook", {}).get("L1", {})
            cm = (it.get("category_matched", {}).get("l1_paired_minus_category_matched") or {})
            cms = (st.get("category_matched", {}).get("l1_paired_minus_category_matched") or {})
            lines.append(f"| {c} | {it.get('identity', {}).get('L1_same_per_position', ['—'])[0]} | {it.get('identity', {}).get('L1_ratio_over_chance', '—')} | "
                         f"{cm.get('mean', '—')} {cm.get('ci95', '')} | {it.get('composition', {}).get('jaccard_L1L2', '—')} | {cb.get('codes_used', '—')} | "
                         f"{cb.get('used_by_2plus_modalities', '—')} | {st.get('identity', {}).get('L1_same_per_position', ['—'])[0]} | {cms.get('mean', '—')} {cms.get('ci95', '')} |")
        lines.append("")
        # gate
        shared = [c for c in rows if c in ("B2", "B3", "B4") or c.startswith("B4")]
        seeded = [c for c in shared if rows[c]["seeds"] >= 3]
        gate = {}
        for c in seeded:
            g = {}
            for base in ("B0-budget-sq-88bit", "B0-budget-pq-88bit", "B1"):
                if base not in rows or rows[base]["seeds"] < 3:
                    continue
                for metric in ("test", "ood", "sem"):
                    x, y = [v for v in rows[c][metric] if v is not None], [v for v in rows[base][metric] if v is not None]
                    g[f"{metric} vs {base}"] = bool(x and y and min(x) > max(y))
            gate[c] = g
        summary[arm] = dict(rows=rows, gate=gate)
        if gate:
            lines += ["Gate (worst seed of the shared config better than best seed of the baseline):", ""]
            for c, g in gate.items():
                lines.append(f"- **{c}**: " + ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in g.items()))
            lines.append("")
    if "B" in summary:
        passed = [c for c, g in summary["B"]["gate"].items() if g and all(g.values())]
        lines += ["## Phase 2 rule (arm B)", "",
                  f"Configurations passing every comparison: {', '.join(passed) if passed else 'none'}. "
                  "The rule also requires per-level reconstruction to hold; see the reconstruction section of each eval file.", ""]
    open(f"{a.out}/SUMMARY.md", "w").write("\n".join(lines))
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
