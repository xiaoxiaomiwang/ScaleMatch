from __future__ import annotations

import math

import torch
import torch.nn as nn


class LearnableQueryProjector(nn.Module):
    """
    用可学习 queries + cross-attention 将可变长序列压缩成固定 token 数。
    并在注意力分数中加入时间衰减项：score - delta_t / tau + window_bias
    """

    def __init__(self, num_queries: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.num_queries = num_queries
        self.d_model = d_model
        self.queries = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        self.out_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta_t: torch.Tensor,
        tau: float,
        window_bias: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x:[B,L,D], mask:[B,L], delta_t:[B,L]
        B, L, D = x.shape
        q = self.queries

        scores = torch.einsum("qd,bld->bql", q, x) / math.sqrt(D)
        decay = delta_t.unsqueeze(1) / max(float(tau), 1e-6)
        scores = scores - decay + float(window_bias)

        valid = mask > 0.5
        scores = scores.masked_fill(~valid.unsqueeze(1), -1e9)

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        tokens = torch.einsum("bql,bld->bqd", attn, x)
        tokens = self.out_norm(tokens)

        token_mask = torch.ones((B, self.num_queries), dtype=mask.dtype, device=mask.device)
        return tokens, token_mask


class AttentionPoolingProjector(nn.Module):
    def __init__(self, num_tokens: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.num_tokens = num_tokens
        self.scorer = nn.Linear(d_model, num_tokens)
        self.out_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        delta_t: torch.Tensor,
        tau: float,
        window_bias: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x:[B,L,D]
        scores = self.scorer(x).transpose(1, 2)  # [B,Q,L]
        scores = scores - delta_t.unsqueeze(1) / max(float(tau), 1e-6) + float(window_bias)

        valid = mask > 0.5
        scores = scores.masked_fill(~valid.unsqueeze(1), -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        tokens = torch.einsum("bql,bld->bqd", attn, x)
        tokens = self.out_norm(tokens)

        token_mask = torch.ones((x.size(0), self.num_tokens), dtype=mask.dtype, device=mask.device)
        return tokens, token_mask


def build_projector(projector_type: str, num_tokens: int, d_model: int, dropout: float = 0.1) -> nn.Module:
    if projector_type == "attn_pool":
        return AttentionPoolingProjector(num_tokens=num_tokens, d_model=d_model, dropout=dropout)
    return LearnableQueryProjector(num_queries=num_tokens, d_model=d_model, dropout=dropout)
