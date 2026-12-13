"""Train one C0 operating point (docs/compression-ladder.md §5.1): the Phase 1a trainer with a different number of
code positions (ell2, ell3) or L2 codebook size. Phase 1a code is imported unchanged; only build() is swapped.

  python -I mncm/compress/train_c0.py --ell2 4 --ell3 0 [--k2 1024] <all mncm/train.py arguments>

ell2/ell3 must divide 32 (the adapter's slot count; fixed upsampling). ell3 = 0 means no L3 (levels = 2).
Writes <name>.ckpt/.train.json as train.py does, plus <name>.c0.json with the grid parameters.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import train  # noqa: E402
from model import MNCMTokenizer  # noqa: E402


def grid_args(argv):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--ell2", type=int, default=8)
    ap.add_argument("--ell3", type=int, default=32)
    ap.add_argument("--k2", type=int, default=1024)
    return ap.parse_known_args(argv)


def main():
    g, rest = grid_args(sys.argv[1:])
    for v in (g.ell2, g.ell3):
        assert v == 0 or 32 % v == 0, "ell2/ell3 must divide 32"
    assert g.ell2 > 0

    def build(rung, dims, a):
        assert rung in ("B2", "B3", "B4"), "C0 grid points are shared-code rungs"
        return MNCMTokenizer(dims, rung[:2], ell=(a.ell1, g.ell2, g.ell3 or 32), K=(a.k1, g.k2, 1024),
                             levels=3 if g.ell3 else 2)

    train.build = build
    sys.argv = [sys.argv[0]] + rest
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--out")
    ap.add_argument("--name", default="")
    ap.add_argument("--arm", default="B")
    ap.add_argument("--rung", default="B4")
    ap.add_argument("--seed", type=int, default=0)
    a, _ = ap.parse_known_args(rest)
    train.main()
    name = a.name or f"{a.arm}_{a.rung}_s{a.seed}"
    json.dump(dict(ell2=g.ell2, ell3=g.ell3, k2=g.k2), open(os.path.join(a.out, f"{name}.c0.json"), "w"))


if __name__ == "__main__":
    main()
