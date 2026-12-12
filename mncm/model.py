"""Shared multiscale residual VQ tokenizer (spec §3.1) and the B0 continuous baseline.

Shared and modality-independent: position embeddings, P_k, W_k, the C1/C2 codebooks, the contrastive head.
Per modality: adapters A_m, L3 codebooks, feature decoders G_m, cross-reconstruction queries.
"""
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

    def forward(self, x, pad):  # x: B x T x D_m, pad: B x T (True = padding)
        h = self.enc(self.inp(x), src_key_padding_mask=pad)
        q = self.queries.unsqueeze(0).expand(x.shape[0], -1, -1)
        s, _ = self.cross(q, h, h, key_padding_mask=pad)
        return self.norm(self.post(s + q))


class EMAQuantizer(nn.Module):
    """EMA VQ on l2-normalised low-dimensional vectors (factorised codes, as in ViT-VQGAN), data-initialised."""

    def __init__(self, K, d, decay=0.99, eps=1e-5):
        super().__init__()
        self.K, self.decay, self.eps = K, decay, eps
        self.register_buffer("codebook", torch.randn(K, d) * 0.1)
        self.register_buffer("ema_count", torch.ones(K))
        self.register_buffer("ema_sum", self.codebook.clone())
        self.register_buffer("usage", torch.zeros(K))
        self.register_buffer("initted", torch.tensor(False))

    def forward(self, u):  # u: N x d (already l2-normalised)
        if self.training and not bool(self.initted):
            with torch.no_grad():
                r = u.detach()[torch.randint(0, u.shape[0], (self.K,))]
                r = F.normalize(r + 0.01 * torch.randn_like(r), dim=-1)
                self.codebook.copy_(r); self.ema_sum.copy_(r); self.usage.fill_(0.01); self.initted.fill_(True)
        d2 = (u.pow(2).sum(1, keepdim=True) - 2 * u @ self.codebook.T + self.codebook.pow(2).sum(1))
        idx = d2.argmin(1)
        q = self.codebook[idx]
        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(idx, self.K).type_as(u)
                cnt = onehot.sum(0)
                self.ema_count.mul_(self.decay).add_(cnt, alpha=1 - self.decay)
                self.ema_sum.mul_(self.decay).add_(onehot.T @ u.detach(), alpha=1 - self.decay)
                n = self.ema_count.sum()
                c = (self.ema_count + self.eps) / (n + self.K * self.eps) * n
                self.codebook.copy_(F.normalize(self.ema_sum / c.unsqueeze(1), dim=-1))
                self.usage.mul_(0.99).add_(cnt, alpha=0.01)
                dead = self.usage < 1e-3
                if dead.any():  # restart dead codes from random current inputs
                    r = u.detach()[torch.randint(0, u.shape[0], (int(dead.sum()),))]
                    self.codebook[dead] = r; self.ema_sum[dead] = r; self.ema_count[dead] = 1; self.usage[dead] = 0.01
        commit = F.mse_loss(u, q.detach())
        return u + (q - u).detach(), idx, commit


class Level(nn.Module):
    def __init__(self, ell, S, d, K, modalities, shared=True, c=32):
        super().__init__()
        self.ell, self.S = ell, S
        self.pos = nn.Parameter(torch.randn(ell, d) * 0.02)  # shared, modality-independent
        self.P = nn.Linear(d, c)  # P_k: pool then project to the c-dim code space
        self.W = nn.Linear(c, d)  # W_k
        self.shared = shared
        if shared:
            self.q = EMAQuantizer(K, c)
        else:
            self.qm = nn.ModuleDict({m: EMAQuantizer(K, c) for m in modalities})

    def forward(self, r, modality):  # r: B x S x d (one modality per call)
        u = F.adaptive_avg_pool1d(r.transpose(1, 2), self.ell).transpose(1, 2)
        u = F.normalize(self.P(u + self.pos), dim=-1)
        B = u.shape[0]
        qz = self.q if self.shared else self.qm[modality]
        e, idx, commit = qz(u.reshape(B * self.ell, -1))
        e = e.reshape(B, self.ell, -1)
        D = self.W(e).repeat_interleave(self.S // self.ell, dim=1)  # fixed upsampling U_k
        return D, idx.reshape(B, self.ell), commit


class MNCMTokenizer(nn.Module):
    """variant: 'B0' (no quantisation), 'B1' (separate VQs), 'B2'/'B3'/'B4' (shared L1/L2)."""

    def __init__(self, dims, variant="B4", d=256, S=32, ell=(1, 8, 32), K=(1024, 1024, 1024), emb=128):
        super().__init__()
        self.variant, self.S, self.d = variant, S, d
        mods = list(dims)
        self.adapters = nn.ModuleDict({m: Adapter(dims[m], d, S) for m in mods})
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, emb))  # shared contrastive head
        self.logit_scale = nn.Parameter(torch.tensor(2.66))
        if variant != "B0":
            shared = variant != "B1"
            self.levels = nn.ModuleList([Level(ell[0], S, d, K[0], mods, shared),
                                         Level(ell[1], S, d, K[1], mods, shared),
                                         Level(ell[2], S, d, K[2], mods, shared=False)])
            self.dec = nn.ModuleDict({m: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(),
                                                       nn.Linear(2 * d, dims[m])) for m in mods})
            self.xq = nn.ParameterDict({m: nn.Parameter(torch.zeros(d)) for m in mods})

    def forward(self, x, pad, modality):
        h = self.adapters[modality](x, pad)
        if self.variant == "B0":
            return dict(h=h, emb=F.normalize(self.head(h.mean(1)), dim=-1))
        r, z, zs, idxs, commit = h, torch.zeros_like(h), [], [], 0.0
        for lv in self.levels:
            D, idx, c = lv(r, modality)
            r = r - D
            z = z + D
            zs.append(z)
            idxs.append(idx)
            commit = commit + c
        return dict(h=h, z=zs, codes=idxs, commit=commit, emb=F.normalize(self.head(zs[1].mean(1)), dim=-1))

    def decode(self, z, modality):  # z: B x S x d -> pooled features of `modality`
        return self.dec[modality](z.mean(1))
