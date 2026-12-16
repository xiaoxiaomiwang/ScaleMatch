from __future__ import annotations

import torch
import torch.nn as nn

from .embeddings import DenseProjector, MultiFieldEmbedding


class MesoEncoder(nn.Module):
    def __init__(
        self,
        dense_dim: int,
        cat_cardinalities: dict,
        d_model: int,
        emb_dim: int,
        encoder_type: str = "transformer",
        num_layers: int = 2,
        nhead: int = 4,
        ff_dim: int = 512,
        dropout: float = 0.1,
        max_len: int = 16,
    ):
        super().__init__()
        self.encoder_type = encoder_type

        self.dense_proj = DenseProjector(dense_dim, d_model, dropout=dropout)
        self.cat_proj = MultiFieldEmbedding(cat_cardinalities, emb_dim=emb_dim, out_dim=d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)

        if encoder_type == "gru":
            self.encoder = nn.GRU(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=False,
            )
        else:
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

        self.norm = nn.LayerNorm(d_model)

    def forward(self, dense: torch.Tensor, cat: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = dense.shape
        
        # 处理空序列情况 (T=0)
        if T == 0:
            out_dim = self.dense_proj.net[-1].normalized_shape[0]
            out = torch.zeros(B, 0, out_dim, device=dense.device)
            pooled = torch.zeros(B, out_dim, device=dense.device)
            return out, pooled
        
        pos = torch.arange(T, device=dense.device).unsqueeze(0).expand(B, T)

        h = self.dense_proj(dense) + self.cat_proj(cat) + self.pos_emb(pos)
        h = self.dropout(h)

        valid = mask > 0.5
        
        # 检查是否有样本的所有位置都被 mask 掉
        valid_count = valid.sum(dim=1)
        if valid_count.min() == 0:
            valid = valid | (valid_count == 0).unsqueeze(1)

        if self.encoder_type == "gru":
            lengths = valid.sum(dim=1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
            packed_out, _ = self.encoder(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=T)
        else:
            key_padding_mask = ~valid
            out = self.encoder(h, src_key_padding_mask=key_padding_mask)

        out = self.norm(out)
        denom = valid.sum(dim=1, keepdim=True).clamp(min=1)
        pooled = (out * valid.unsqueeze(-1)).sum(dim=1) / denom
        return out, pooled
