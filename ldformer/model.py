"""The LDFormer model."""

from __future__ import annotations

import torch
from torch import nn


# -------------------------
# Model
# -------------------------
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden * 2)
        self.w2 = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.w1(x).chunk(2, dim=-1)
        x = torch.nn.functional.silu(a) * b
        x = self.dropout(x)
        return self.w2(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_hidden: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_hidden, dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        h = self.ln1(x).transpose(0, 1)  # (T,B,D)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        attn_out = attn_out.transpose(0, 1)  # (B,T,D)
        x = x + self.drop1(attn_out)

        h = self.ln2(x)
        x = x + self.drop2(self.mlp(h))
        return x


class WithinBlockAttentionTokenizer(nn.Module):
    """
    Memory-safe within-block attention:
      SNP dosages -> shared SNP embedding -> masked attention pooling -> one block token.
    """
    def __init__(self, n_max: int, d_model: int, token_dim: int, dropout: float):
        super().__init__()
        self.n_max = int(n_max)
        self.snp_proj = nn.Linear(1, token_dim)
        self.snp_pos = nn.Parameter(torch.zeros(1, 1, n_max, token_dim))
        self.score = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, 1),
        )
        self.up_proj = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        nn.init.normal_(self.snp_pos, std=0.02)

    def forward(self, x, mask):
        # x,mask: (B,P,N)
        if mask.dtype != x.dtype:
            mask = mask.to(dtype=x.dtype)
        obs = (mask > 0).to(dtype=x.dtype)  # (B,P,N)
        B, P, N = x.shape
        if N != self.n_max:
            raise ValueError(f"WithinBlockAttentionTokenizer expected n_max={self.n_max}, got {N}")

        h = self.snp_proj(x.unsqueeze(-1)) + self.snp_pos[:, :, :N, :]  # (B,P,N,T)
        s = self.score(h).squeeze(-1)  # (B,P,N)
        neg_inf = torch.finfo(s.dtype).min
        s = s.masked_fill(obs <= 0, neg_inf)
        w = torch.softmax(s, dim=-1)
        w = w * obs
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        pooled = (w.unsqueeze(-1) * h).sum(dim=2)  # (B,P,T)
        tok = self.up_proj(pooled)  # (B,P,D)
        return tok


class MeanBlockTokenizer(nn.Module):
    """
    Ablation partner for WithinBlockAttentionTokenizer.

    Identical except that the learned softmax weighting is
    replaced by a uniform average over observed SNPs, so the
    only thing removed is the learned within-block weighting.
    Same embedding, same positional term, same up-projection,
    same parameter shapes apart from the dropped score head.
    """
    def __init__(self, n_max: int, d_model: int, token_dim: int,
                 dropout: float):
        super().__init__()
        self.n_max = int(n_max)
        self.snp_proj = nn.Linear(1, token_dim)
        self.snp_pos = nn.Parameter(
            torch.zeros(1, 1, n_max, token_dim))
        self.up_proj = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        nn.init.normal_(self.snp_pos, std=0.02)

    def forward(self, x, mask):
        if mask.dtype != x.dtype:
            mask = mask.to(dtype=x.dtype)
        obs = (mask > 0).to(dtype=x.dtype)
        B, P, N = x.shape
        if N != self.n_max:
            raise ValueError(
                f"MeanBlockTokenizer expected n_max={self.n_max}, "
                f"got {N}")
        h = self.snp_proj(x.unsqueeze(-1)) + self.snp_pos[:, :, :N, :]
        w = obs / obs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        pooled = (w.unsqueeze(-1) * h).sum(dim=2)
        return self.up_proj(pooled)


class MLPOnlyBlock(nn.Module):
    """
    TransformerBlock with self-attention removed.

    Tokens are transformed independently, so no information
    crosses LD blocks. Depth, width and the SwiGLU MLP are
    unchanged, which keeps capacity roughly comparable; only
    the cross-token pathway is gone.
    """
    def __init__(self, d_model: int, mlp_hidden: int,
                 dropout: float):
        super().__init__()
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_hidden, dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop2(self.mlp(self.ln2(x)))


class LDFormer(nn.Module):
    def __init__(
        self,
        n_patches: int,
        n_max: int,
        num_outputs: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        n_registers: int = 4,
        proj_dropout: float = 0.1,
        tr_dropout: float = 0.1,
        mlp_hidden: int = 1024,
        tokenizer_mode: str = "linear",  # linear|hierarchical|mean
        token_dim: int = 64,             # internal dim for hierarchical tokenizer
        cov_dim: int = 0,
        cov_hidden: int = 64,
        no_cross_block: bool = False,
        arch: str = "vit",               # vit|mlp
    ):
        super().__init__()
        self.arch = str(arch)
        self.no_cross_block = bool(no_cross_block)
        self.n_patches = int(n_patches)
        self.tokenizer_mode = str(tokenizer_mode)
        if self.tokenizer_mode == "linear":
            self.proj = nn.Sequential(
                nn.Dropout(proj_dropout),
                nn.Linear(n_max, d_model),
                nn.GELU(),
            )
            self.hier_tok = None
        elif self.tokenizer_mode in ("hierarchical", "mean"):
            self.proj = None
            cls_ = (WithinBlockAttentionTokenizer
                    if self.tokenizer_mode == "hierarchical"
                    else MeanBlockTokenizer)
            self.hier_tok = cls_(
                n_max=n_max,
                d_model=d_model,
                token_dim=int(token_dim),
                dropout=proj_dropout,
            )
        else:
            raise ValueError(f"Unknown tokenizer_mode={self.tokenizer_mode}. Use linear|hierarchical.")

        # Block identity + simple block stats conditioning (FiLM-style).
        self.block_embed = nn.Parameter(torch.zeros(1, n_patches, d_model))
        self.block_film = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2 * d_model),
        )

        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.registers = nn.Parameter(torch.zeros(1, n_registers, d_model)) if n_registers > 0 else None
        seq_len = 1 + n_patches + n_registers
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))

        if self.no_cross_block:
            self.blocks = nn.ModuleList([
                MLPOnlyBlock(d_model, mlp_hidden, tr_dropout)
                for _ in range(n_layers)
            ])
        else:
            self.blocks = nn.ModuleList([
                TransformerBlock(d_model, n_heads, mlp_hidden, tr_dropout) for _ in range(n_layers)
            ])

        # Plain MLP over the flattened dosage matrix, as a
        # conventional-neural-network baseline on identical input.
        self.mlp_net = None
        if self.arch == "mlp":
            flat = int(n_patches) * int(n_max)
            self.mlp_net = nn.Sequential(
                nn.Dropout(proj_dropout),
                nn.Linear(flat, int(token_dim)),
                nn.GELU(),
                nn.Dropout(proj_dropout),
                nn.Linear(int(token_dim), d_model),
                nn.GELU(),
            )

        if cov_dim > 0:
            self.cov_mlp = nn.Sequential(
                nn.Linear(cov_dim, cov_hidden),
                nn.GELU(),
                nn.Linear(cov_hidden, d_model),
            )
            head_in = d_model * 2
        else:
            self.cov_mlp = None
            head_in = d_model

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, num_outputs),
        )

        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.block_embed, std=0.02)
        if self.registers is not None:
            nn.init.normal_(self.registers, std=0.02)

    def forward(self, x, mask, cov=None):
        if mask.dtype != x.dtype:
            mask = mask.to(dtype=x.dtype)

        denom = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        x_norm = x / denom  # normalize per patch by observed SNP count

        if self.arch == "mlp":
            feat = self.mlp_net(x_norm.flatten(1))
            if self.cov_mlp is not None:
                feat = torch.cat([feat, self.cov_mlp(cov)], dim=-1)
            out = self.head(feat)
            return out.squeeze(-1) if out.shape[-1] == 1 else out

        if self.tokenizer_mode == "linear":
            tok = self.proj(x_norm)  # (B,P,D)
        else:
            tok = self.hier_tok(x_norm, mask)

        # Block-conditioned tokenizer refinement:
        #   token += block embedding + FiLM(observed_ratio, block_mean_dosage)
        obs_ratio = (mask > 0).to(dtype=x.dtype).mean(dim=-1, keepdim=True)  # (B,P,1)
        block_mean = x_norm.mean(dim=-1, keepdim=True)  # (B,P,1)
        block_stats = torch.cat([obs_ratio, block_mean], dim=-1)  # (B,P,2)
        gb = self.block_film(block_stats)  # (B,P,2D)
        gamma, beta = gb.chunk(2, dim=-1)
        tok = tok * (1.0 + gamma) + beta
        tok = tok + self.block_embed

        B = x.shape[0]
        cls = self.cls.expand(B, 1, -1)

        if self.registers is not None:
            reg = self.registers.expand(B, -1, -1)
            seq = torch.cat([cls, tok, reg], dim=1)
        else:
            seq = torch.cat([cls, tok], dim=1)

        seq = seq + self.pos
        for blk in self.blocks:
            seq = blk(seq)

        if self.no_cross_block:
            # Without self-attention the CLS token never sees the
            # genotype, so read out the mean of the block tokens
            # instead. Omitting this would silently evaluate a
            # covariate-only model.
            cls_out = seq[:, 1:1 + self.n_patches, :].mean(dim=1)
        else:
            cls_out = seq[:, 0, :]
        if self.cov_mlp is not None:
            cov_emb = self.cov_mlp(cov)
            feat = torch.cat([cls_out, cov_emb], dim=-1)
        else:
            feat = cls_out

        out = self.head(feat)
        if out.shape[-1] == 1:
            return out.squeeze(-1)
        return out

