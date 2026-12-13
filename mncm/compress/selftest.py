"""Self-test for the compression tooling (no data needed): python -I mncm/compress/selftest.py"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import coding, rd  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    # fixed-length C0 at 88 bits: 1 x 8 bits + 8 x 10 bits -> 11 payload bytes + 1 header + 1 length byte
    sym = [rng.integers(0, 256, 1), rng.integers(0, 1024, 8)]
    blob, d = coding.item_bytes("image", sym, bits=[8, 10])
    assert d["payload"] == 11 and len(blob) == 13, (d, len(blob))
    # factorised model on skewed codes beats fixed length on average (ideal bits), and round-trips
    tr = [rng.zipf(1.5, 5000) % 256, rng.zipf(1.3, 40000) % 1024]
    m = coding.Factorised(tr, [256, 1024])
    te = [[rng.zipf(1.5, 1) % 256, rng.zipf(1.3, 8) % 1024] for _ in range(200)]
    real = [len(coding.item_bytes("text", s, model=m)[0]) for s in te]
    ideal = np.mean([m.ideal_bits(s) for s in te]) / 8
    streamed = coding.stream_bytes(te, m)
    print(f"fixed 13 B/item; factorised ideal payload {ideal:.2f} B, per-item real {np.mean(real):.2f} B, streamed {streamed:.2f} B; "
          f"table overhead {m.overhead_bytes()} B")
    assert streamed < 13
    # BD-rate: new curve uses exactly half the bytes at every quality -> -50%
    r = np.array([28, 48, 88, 168, 328.0])
    q = 1 - np.exp(-r / 80)
    assert abs(rd.bd_rate(r, q, r / 2, q) + 50) < 1e-6
    # bootstrap on synthetic per-item hits: 3 seeds x 400 items
    def pts(scale, shift):
        return [dict(rate=x * scale, q=(rng.random((3, 400)) < (1 - np.exp(-x / 80)) + shift).astype(float)) for x in r]
    ref, new = pts(1.0, 0.0), pts(0.8, 0.0)
    res = rd.bootstrap_bd(ref, new, B=500)
    print("bootstrap, true saving 20%:", res, "pass:", rd.passes(res))
    same = rd.bootstrap_bd(ref, pts(1.0, 0.0), B=500)
    print("bootstrap, no true saving:", same, "pass:", rd.passes(same))
    print("worst-beats-best flags:", rd.worst_beats_best(ref, new))
    print("selftest OK")


if __name__ == "__main__":
    main()
