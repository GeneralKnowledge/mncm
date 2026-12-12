"""Shared multiscale residual VQ tokenizer (spec v2.2 §3.1) and the continuous baseline B0.

Shared and modality-independent: position embeddings, P_k, W_k, the C1/C2 codebooks, the contrastive head.
Per modality: adapters A_m, L3 codebooks, feature decoders G_m, cross-reconstruction queries.

Codes are factorised: P_k pools the residual to l_k positions and projects to a c-dim space, which is
l2-normalised and quantised by nearest neighbour (EMA codebook, dead-code restart); W_k maps back to d.
During warm-up quantisation is off (the normalised vectors pass straight through) and vectors are collected
into a balanced per-modality reservoir; at the end of warm-up every codebook is initialised by k-means on
that reservoir (shared codebooks: equal numbers of vectors from every modality).
"""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


class Adapter(nn.Module):
    """Encoder tokens (T x D_m) -> S slots in R^d (perceiver-style)."""

    def __init__(self, d_in, d=256, S=32, heads=4):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.queries = nn.Parameter(torch.randn(S, d) * 0.02)
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.post = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, pad):
        h = self.enc(self.inp(x), src_key_padding_mask=pad)
        q = self.queries.unsqueeze(0).expand(x.shape[0], -1, -1)
        s, _ = self.cross(q, h, h, key_padding_mask=pad)
        return self.norm(self.post(s + q))


def kmeans(x, K, iters=20, seed=0):
    """Spherical k-means++ init + Lloyd on normalised vectors x (N x c)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = F.normalize(x.float().cpu(), dim=-1)
    N = x.shape[0]
    if N < K:
        extra = x[torch.randint(0, N, (K - N,), generator=g)] + 0.01 * torch.randn(K - N, x.shape[1], generator=g)
        x = torch.cat([x, F.normalize(extra, dim=-1)])
        N = K
    c = [x[torch.randint(0, N, (1,), generator=g)].squeeze(0)]
    d = 1 - x @ c[0]
    for _ in range(K - 1):
        p = d.clamp_min(1e-12)
        i = torch.multinomial(p / p.sum(), 1, generator=g)
        c.append(x[i].squeeze(0))
        d = torch.minimum(d, 1 - x @ c[-1])
    C = torch.stack(c)
    for _ in range(iters):
        a = (x @ C.T).argmax(1)
        S = torch.zeros_like(C).index_add_(0, a, x)
        cnt = torch.bincount(a, minlength=K)
        C = torch.where(cnt[:, None] > 0, F.normalize(S, dim=-1), C)
    return C


class EMAQuantizer(nn.Module):
    def __init__(self, K, c, decay=0.99):
        super().__init__()
        self.K, self.decay = K, decay
        self.register_buffer("codebook", F.normalize(torch.randn(K, c), dim=-1))
        self.register_buffer("ema_sum", self.codebook.clone())
        self.register_buffer("usage", torch.full((K,), 0.01))

    @torch.no_grad()
    def init_from(self, C):
        C = C.to(self.codebook)
        self.codebook.copy_(C); self.ema_sum.copy_(C); self.usage.fill_(0.01)

    def forward(self, u, quantise=True):  # u: N x c, l2-normalised
        if not quantise:
            return u, None, u.new_zeros(())
        idx = (u @ self.codebook.T).argmax(1)  # nearest on the sphere
        q = self.codebook[idx]
        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(idx, self.K).type_as(u)
                cnt = onehot.sum(0)
                self.ema_sum.mul_(self.decay).add_(onehot.T @ u.detach(), alpha=1 - self.decay)
                self.codebook.copy_(F.normalize(self.ema_sum, dim=-1))
                self.usage.mul_(0.99).add_(cnt, alpha=0.01)
                dead = self.usage < 1e-3
                if dead.any():
                    r = u.detach()[torch.randint(0, u.shape[0], (int(dead.sum()),), device=u.device)]
                    self.codebook[dead] = r; self.ema_sum[dead] = r; self.usage[dead] = 0.01
        commit = F.mse_loss(u, q.detach())
        return u + (q - u).detach(), idx, commit


class Level(nn.Module):
    def __init__(self, ell, S, d, K, modalities, shared=True, c=32):
        super().__init__()
        self.ell, self.S, self.K = ell, S, K
        self.pos = nn.Parameter(torch.randn(ell, d) * 0.02)  # shared, modality-independent
        self.P = nn.Linear(d, c)
        self.W = nn.Linear(c, d)
        self.shared = shared
        if shared:
            self.q = EMAQuantizer(K, c)
        else:
            self.qm = nn.ModuleDict({m: EMAQuantizer(K, c) for m in modalities})
        self.reservoir = {m: [] for m in modalities}  # warm-up samples (not saved)

    def quantiser(self, m):
        return self.q if self.shared else self.qm[m]

    def forward(self, r, modality, quantise, collect):
        u = F.adaptive_avg_pool1d(r.transpose(1, 2), self.ell).transpose(1, 2)
        u = F.normalize(self.P(u + self.pos), dim=-1)
        B = u.shape[0]
        flat = u.reshape(B * self.ell, -1)
        if collect:
            self.reservoir[modality].append(flat.detach().cpu())
        e, idx, commit = self.quantiser(modality)(flat, quantise)
        e = e.reshape(B, self.ell, -1)
        D = self.W(e).repeat_interleave(self.S // self.ell, dim=1)  # fixed upsampling U_k
        return D, (idx.reshape(B, self.ell) if idx is not None else None), commit

    @torch.no_grad()
    def init_codebooks(self, per_modality=4096, seed=0):
        rnd = random.Random(seed)
        pools = {}
        for m, chunks in self.reservoir.items():
            if chunks:
                v = torch.cat(chunks)
                idx = list(range(len(v)))
                rnd.shuffle(idx)
                pools[m] = v[idx[:per_modality]]
        if self.shared:  # balanced: the same number of vectors from every modality
            n = min(len(v) for v in pools.values())
            self.q.init_from(kmeans(torch.cat([v[:n] for v in pools.values()]), self.K, seed=seed))
            info = dict(shared=True, per_modality=n, modalities=sorted(pools))
        else:
            for m, v in pools.items():
                self.qm[m].init_from(kmeans(v, self.K, seed=seed))
            info = dict(shared=False, per_modality={m: len(v) for m, v in pools.items()})
        self.reservoir = {m: [] for m in self.reservoir}
        return info


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class MNCMTokenizer(nn.Module):
    """variant: B0 (continuous), B1 (separate per-modality VQs), B2/B3/B4 (shared L1/L2; they differ in losses)."""

    def __init__(self, dims, variant="B4", d=256, S=32, ell=(1, 8, 32), K=(256, 1024, 1024), emb=128, levels=3, c=32):
        super().__init__()
        self.variant, self.S, self.d, self.ell, self.K = variant, S, d, tuple(ell), tuple(K)
        mods = sorted(dims)
        self.mods = mods
        self.adapters = nn.ModuleDict({m: Adapter(dims[m], d, S) for m in mods})
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, emb))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.quantise = False
        if variant != "B0":
            shared = variant != "B1"
            lv = [Level(ell[0], S, d, K[0], mods, shared, c), Level(ell[1], S, d, K[1], mods, shared, c)]
            if levels == 3:
                lv.append(Level(ell[2], S, d, K[2], mods, False, c))
            self.levels = nn.ModuleList(lv)
            self.dec = nn.ModuleDict({m: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, dims[m]))
                                      for m in mods})
            self.xq = nn.ParameterDict({m: nn.Parameter(torch.zeros(d)) for m in mods})
            self.adv = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, len(mods)))

    def bits_per_item(self):
        """Raw code payload of the shared levels L1+L2 (spec v2.2: 1 x 8 + 8 x 10 = 88 bits at K1=256)."""
        return self.ell[0] * math.ceil(math.log2(self.K[0])) + self.ell[1] * math.ceil(math.log2(self.K[1]))

    def forward(self, x, pad, modality, collect=False):
        h = self.adapters[modality](x, pad)
        if self.variant == "B0":
            return dict(h=h, emb=F.normalize(self.head(h.mean(1)), dim=-1))
        r, z, zs, idxs, commit = h, torch.zeros_like(h), [], [], h.new_zeros(())
        for lv in self.levels:
            D, idx, c = lv(r, modality, self.quantise, collect)
            r = r - D
            z = z + D
            zs.append(z)
            idxs.append(idx)
            commit = commit + c
        return dict(h=h, z=zs, codes=idxs, commit=commit, emb=F.normalize(self.head(zs[1].mean(1)), dim=-1))

    def decode(self, z, modality):
        return self.dec[modality](z.mean(1))

    def adversary(self, z1, lam):
        return self.adv(GradReverse.apply(z1.mean(1), lam))

    def init_codebooks(self, seed=0):
        return [lv.init_codebooks(seed=seed) for lv in self.levels]
