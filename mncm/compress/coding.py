"""Bitstream accounting for the compression phase (docs/compression-ladder.md §3). Spec-only phase: this module is
tooling; nothing here is run by Phase 1a.

Every item becomes a real byte string: a 1-byte header (modality id, number of levels, flags), a varint payload length,
and the payload. The payload is either fixed-length bit-packed indices or a range-coded stream (constriction, uint32
words). Every encode is decoded again and checked. Shared tables (entropy-model frequencies) are counted separately as
overhead bytes.
"""
import math

import numpy as np

try:
    import constriction
except ImportError:  # only needed for entropy-coded payloads
    constriction = None

MODALITIES = ("image", "text", "speech", "sound")
PROB_BITS = 16  # entropy-model tables are stored as 16-bit frequencies (overhead)


def varint(n):
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def read_varint(buf, i):
    n = s = 0
    while True:
        b = buf[i]
        n |= (b & 0x7F) << s
        i += 1
        s += 7
        if not b & 0x80:
            return n, i


def header(modality, nlevels, flags=0):
    assert 0 <= nlevels < 8 and 0 <= flags < 8
    return bytes([(MODALITIES.index(modality) << 6) | (nlevels << 3) | flags])


# ---------- fixed-length payload
def pack_fixed(symbols, bits):
    """symbols: list of int arrays (one per level); bits: list of bits per symbol per level."""
    acc, n, out = 0, 0, bytearray()
    for s, b in zip(symbols, bits):
        for v in np.asarray(s).ravel().tolist():
            assert 0 <= v < (1 << b)
            acc = (acc << b) | v
            n += b
            while n >= 8:
                n -= 8
                out.append((acc >> n) & 0xFF)
    if n:
        out.append((acc << (8 - n)) & 0xFF)
    return bytes(out)


def unpack_fixed(buf, counts, bits):
    acc = int.from_bytes(buf, "big")
    total = len(buf) * 8
    pos, res = total, []
    for c, b in zip(counts, bits):
        vals = []
        for _ in range(c):
            pos -= b
            vals.append((acc >> pos) & ((1 << b) - 1))
        res.append(np.array(vals))
    return res


# ---------- factorised entropy model (one categorical per level, shared over positions)
class Factorised:
    def __init__(self, train_symbols, K, smoothing=0.5):
        """train_symbols: list (per level) of int arrays from the training split; K: codebook size per level."""
        self.K = list(K)
        self.p = []
        for s, k in zip(train_symbols, self.K):
            c = np.bincount(np.asarray(s).ravel(), minlength=k).astype(np.float64) + smoothing
            q = np.maximum(np.round(c / c.sum() * (1 << PROB_BITS)), 1)  # what is stored: 16-bit frequencies
            self.p.append(q / q.sum())

    def overhead_bytes(self):
        return sum(k * PROB_BITS // 8 for k in self.K)

    def ideal_bits(self, symbols):
        return float(sum(-np.log2(p[np.asarray(s).ravel()]).sum() for s, p in zip(symbols, self.p)))

    def _models(self):
        return [constriction.stream.model.Categorical(p.astype(np.float64), perfect=False) for p in self.p]

    def encode(self, symbols):
        enc = constriction.stream.queue.RangeEncoder()
        for s, m in zip(symbols, self._models()):
            enc.encode(np.asarray(s).ravel().astype(np.int32), m)
        return enc.get_compressed().astype("<u4").tobytes()

    def decode(self, buf, counts):
        dec = constriction.stream.queue.RangeDecoder(np.frombuffer(buf, dtype="<u4").copy())
        return [np.asarray(dec.decode(m, c)) for m, c in zip(self._models(), counts)]


def item_bytes(modality, symbols, bits=None, model=None, check=True):
    """Real container bytes for one item. Give bits (fixed-length) or model (Factorised). Returns (bytes, detail)."""
    counts = [int(np.asarray(s).size) for s in symbols]
    if model is None:
        payload, flags = pack_fixed(symbols, bits), 0
        if check:
            back = unpack_fixed(payload, counts, bits)
    else:
        payload, flags = model.encode(symbols), 1
        if check:
            back = model.decode(payload, counts)
    if check:
        assert all(np.array_equal(np.asarray(a).ravel(), np.asarray(b).ravel()) for a, b in zip(symbols, back)), "round trip failed"
    blob = header(modality, len(symbols), flags) + varint(len(payload)) + payload
    detail = dict(header=1, length_prefix=len(varint(len(payload))), payload=len(payload),
                  ideal_payload_bits=(sum(c * b for c, b in zip(counts, bits)) if model is None else model.ideal_bits(symbols)))
    return blob, detail


def stream_bytes(items, model):
    """All items of a split in one range-coded stream (no random access): total bytes / item count, plus one header."""
    enc = constriction.stream.queue.RangeEncoder()
    ms = model._models()
    for symbols in items:
        for s, m in zip(symbols, ms):
            enc.encode(np.asarray(s).ravel().astype(np.int32), m)
    n = enc.get_compressed().size * 4
    return (n + 1 + len(varint(n))) / max(1, len(items))


def fixed_bits(K):
    return [int(math.ceil(math.log2(k))) for k in K]
