from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn


class MultiFieldEmbedding(nn.Module):
    def __init__(self, cardinalities: Dict[str, int], emb_dim: int, out_dim: int):
        super().__init__()
        self.field_order: List[str] = list(cardinalities.keys())
        self.emb_layers = nn.ModuleDict(
            {
                name: nn.Embedding(num_embeddings=max(2, size), embedding_dim=emb_dim, padding_idx=0)
                for name, size in cardinalities.items()
            }
        )
        in_dim = len(self.field_order) * emb_dim
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, C]
        """
        embs = []
        for i, name in enumerate(self.field_order):
            embs.append(self.emb_layers[name](x[:, :, i]))
        h = torch.cat(embs, dim=-1)
        h = self.proj(h)
        return self.norm(h)


class DenseProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ContinuousTimeEncoder(nn.Module):
    """
    phi(log(1 + delta_t)) 的可学习编码。
    """

    def __init__(self, out_dim: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        # delta_t: [B, L]
        x = torch.log1p(torch.clamp(delta_t, min=0.0)).unsqueeze(-1)
        return self.net(x)


class WindowEmbedding(nn.Module):
    def __init__(self, num_windows: int, d_model: int):
        super().__init__()
        self.emb = nn.Embedding(num_windows, d_model)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.emb(positions)
