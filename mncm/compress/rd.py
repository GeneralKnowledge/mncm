"""Rate-distortion summaries for the compression phase (docs/compression-ladder.md §5): BD-rate and the paired
hierarchical bootstrap. Quality is "higher is better" (R@5, R²); rate is bytes per item.

A curve is a list of operating points. Each point: dict(rate=bytes per item (float) or per-item bytes array,
q=array (seeds x items) of per-item quality contributions). The point's quality is the mean over seeds of the mean
over items (R@5 = mean hit; R² = 1 - mean(per-item squared error) / variance, passed in as per-item 1 - err/var).
"""
import numpy as np


def _pchip(x, y, xi):
    """Monotone cubic (Fritsch-Carlson) interpolation; x increasing."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.zeros_like(y)
    for k in range(1, len(x) - 1):
        if d[k - 1] * d[k] > 0:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    m[0], m[-1] = d[0], d[-1]
    i = np.clip(np.searchsorted(x, xi) - 1, 0, len(x) - 2)
    t = (xi - x[i]) / h[i]
    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
    return h00 * y[i] + h10 * h[i] * m[i] + h01 * y[i + 1] + h11 * h[i] * m[i + 1]


def bd_rate(r_ref, q_ref, r_new, q_new, n=200):
    """Average rate difference (new vs ref, in %) over the overlapping quality range; negative = new saves bytes.
    Log rate is interpolated as a monotone function of quality (points sorted by quality; non-monotone points are
    dropped by keeping the running best, i.e. the lower convex hull in rate)."""
    def hull(r, q):
        o = np.argsort(r)
        r, q = np.asarray(r, float)[o], np.asarray(q, float)[o]
        keep, best = [], -np.inf
        for i in range(len(r)):
            if q[i] > best:
                keep.append(i)
                best = q[i]
        return np.log(r[keep]), q[keep]
    lr1, q1 = hull(r_ref, q_ref)
    lr2, q2 = hull(r_new, q_new)
    lo, hi = max(q1.min(), q2.min()), min(q1.max(), q2.max())
    if len(q1) < 2 or len(q2) < 2 or hi <= lo:
        return None
    qs = np.linspace(lo, hi, n)
    d = np.trapezoid(_pchip(q2, lr2, qs) - _pchip(q1, lr1, qs), qs) / (hi - lo)
    return float((np.exp(d) - 1) * 100)


def curve(points, seed_idx=None, item_idx=None):
    r, q = [], []
    for p in points:
        Q = np.asarray(p["q"], float)
        si = np.arange(Q.shape[0]) if seed_idx is None else seed_idx[: Q.shape[0]] % Q.shape[0]
        ii = np.arange(Q.shape[1]) if item_idx is None else item_idx
        q.append(Q[np.ix_(si, ii)].mean())
        rate = np.asarray(p["rate"], float)
        r.append(rate.mean() if rate.ndim == 0 or item_idx is None else rate[ii].mean())
    return np.array(r), np.array(q)


def bootstrap_bd(ref, new, B=10000, seed=0, n_seeds=None):
    """Paired hierarchical bootstrap: resample seeds of each method independently, then one shared draw of items."""
    rng = np.random.default_rng(seed)
    n_items = np.asarray(ref[0]["q"]).shape[1]
    assert all(np.asarray(p["q"]).shape[1] == n_items for p in ref + new), "methods must be scored on the same items"
    s_ref = n_seeds or np.asarray(ref[0]["q"]).shape[0]
    s_new = n_seeds or np.asarray(new[0]["q"]).shape[0]
    point = bd_rate(*curve(ref), *curve(new))
    out = []
    for _ in range(B):
        ii = rng.integers(0, n_items, n_items)
        v = bd_rate(*curve(ref, rng.integers(0, s_ref, s_ref), ii), *curve(new, rng.integers(0, s_new, s_new), ii))
        if v is not None:
            out.append(v)
    out = np.array(out)
    lo, hi = (np.percentile(out, [2.5, 97.5]) if len(out) else (None, None))
    return dict(bd_rate=point, ci95=[float(lo), float(hi)] if len(out) else None, n_boot=len(out))


def per_seed(points):
    """Per-seed quality at each point (for the 'every seed' table)."""
    return [np.asarray(p["q"], float).mean(1).tolist() for p in points]


def passes(res, min_saving=5.0):
    """§5.3: saving >= 5% (BD-rate <= -5) and the 95% interval excludes 0 (upper bound < 0)."""
    return bool(res["bd_rate"] is not None and res["ci95"] and res["bd_rate"] <= -min_saving and res["ci95"][1] < 0)


def worst_beats_best(ref, new):
    """Extra robustness flag: at each point of new, its worst seed beats ref's best seed at the same rate
    (ref interpolated in log rate)."""
    rr, _ = curve(ref)
    ref_best = np.array([np.asarray(p["q"], float).mean(1).max() for p in ref])
    o = np.argsort(rr)
    flags = []
    for p in new:
        r = float(np.asarray(p["rate"], float).mean())
        if r < rr.min() or r > rr.max():
            flags.append(None)
            continue
        b = np.interp(np.log(r), np.log(rr[o]), ref_best[o])
        flags.append(bool(np.asarray(p["q"], float).mean(1).min() > b))
    return flags
