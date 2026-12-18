"""Pawn: a tiny encoder-only chess transformer (PyTorch).

64 square tokens -> pre-norm blocks (QK-norm attention + Geometric Attention
Bias, SwiGLU MLP) -> from/to bilinear policy head (4096 logits) + value head.
"""

import json
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from pawn.board import N_CASTLE, N_EP, N_PIECE


@dataclass
class Config:
    dim: int = 96
    layers: int = 8
    heads: int = 4
    mlp_mult: float = 2.0
    gab: bool = True
    gab_pool: int = 4  # channels per square after average pooling
    gab_hidden: int = 32
    gab_templates: int = 16
    policy_dim: int = 32
    value_dim: int = 8


class GAB(nn.Module):
    """Board-conditioned attention bias: per-layer mixing weights over a shared template bank."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.compress = nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden)
        self.norm1 = nn.LayerNorm(cfg.gab_hidden)
        self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates)
        self.norm2 = nn.LayerNorm(cfg.gab_templates)

    def forward(self, x, templates):
        B = x.shape[0]
        c = self.cfg
        z = x.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
        z = self.norm1(F.gelu(self.compress(z)))
        z = self.norm2(F.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
        return templates(z).reshape(B, c.heads, 64, 64).to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.h = h
        self.n1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = nn.RMSNorm(d // h)
        self.kn = nn.RMSNorm(d // h)
        self.proj = nn.Linear(d, d, bias=False)
        self.gab = GAB(cfg) if cfg.gab else None
        self.n2 = nn.RMSNorm(d)
        hid = int(cfg.mlp_mult * d)
        self.up = nn.Linear(d, 2 * hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)

    def forward(self, x, templates):
        B, T, D = x.shape
        y = self.n1(x)
        qkv = self.qkv(y).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = self.qn(qkv[0]), self.kn(qkv[1]), qkv[2]
        bias = self.gab(y, templates) if self.gab is not None else None
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=(D // self.h) ** -0.5)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        g, u = self.up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class Pawn(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.piece = nn.Embedding(N_PIECE, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.castle = nn.Embedding(N_CASTLE, d)
        self.ep = nn.Embedding(N_EP, d)
        if cfg.gab:
            self.templates = nn.Linear(cfg.gab_templates, 64 * 64)
            nn.init.normal_(self.templates.weight, std=0.02)
            nn.init.zeros_(self.templates.bias)
        else:
            self.templates = None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.norm = nn.RMSNorm(d)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)
        self.v1 = nn.Linear(d, cfg.value_dim)
        self.v2 = nn.Linear(64 * cfg.value_dim, 64)
        self.v3 = nn.Linear(64, 1)

    def forward(self, boards, aux):
        """boards: (B,64) int, aux: (B,2) int -> policy logits (B,4096), value logit (B,)"""
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        x = x.to(self.blocks[0].qkv.weight.dtype)
        for b in self.blocks:
            x = b(x, self.templates)
        # Policy logits grow past 100; bfloat16 can't resolve them, so the heads must run in float32.
        x = self.norm(x.to(self.pq.weight.dtype))
        pol = self.pq(x) @ self.pk(x).transpose(1, 2) * self.cfg.policy_dim**-0.5
        B = x.shape[0]
        v = F.gelu(self.v2(F.gelu(self.v1(x)).reshape(B, -1)))
        return pol.reshape(B, -1), self.v3(v).squeeze(-1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def save(m: Pawn, path: str):
    save_file(m.state_dict(), path + ".safetensors")
    with open(path + ".json", "w") as f:
        json.dump(asdict(m.cfg), f)


def load(path: str, device: str | torch.device = "cpu") -> Pawn:
    with open(path + ".json") as f:
        m = Pawn(Config(**json.load(f)))
    m.load_state_dict(load_file(path + ".safetensors", device=str(device)))
    m.to(device)
    m.eval()
    return m
