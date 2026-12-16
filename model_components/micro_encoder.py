from __future__ import annotations

import torch
import torch.nn as nn

from .embeddings import ContinuousTimeEncoder, DenseProjector, MultiFieldEmbedding


class _TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(channels)

    def _chomp(self, x: torch.Tensor, p: int) -> torch.Tensor:
        return x[:, :, :-p] if p > 0 else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        p = self.conv1.padding[0]
        out = self.conv1(x)
        out = self._chomp(out, p)
        out = self.act(out)
        out = self.dropout(out)

        out = self.conv2(out)
        p2 = self.conv2.padding[0]
        out = self._chomp(out, p2)
        out = self.act(out)
        out = self.dropout(out)

        out = out + x
        out = out.transpose(1, 2)
        out = self.norm(out)
        out = out.transpose(1, 2)
        return out


class MicroEncoder(nn.Module):
    def __init__(
        self,
        trx_dense_dim: int,
        time_feat_dim: int,
        trx_cat_cardinalities: dict,
        geo_cat_cardinalities: dict,
        d_model: int,
        cat_emb_dim: int,
        modality_emb_dim: int,
        time_mlp_hidden: int,
        encoder_type: str = "transformer",
        num_layers: int = 2,
        nhead: int = 4,
        ff_dim: int = 512,
        tcn_kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder_type = encoder_type

        self.trx_dense_proj = DenseProjector(trx_dense_dim, d_model, dropout=dropout)
        self.time_feat_proj = DenseProjector(time_feat_dim, d_model, dropout=dropout)
        self.delta_time_proj = ContinuousTimeEncoder(d_model, hidden_dim=time_mlp_hidden, dropout=dropout)
        self.trx_cat_proj = MultiFieldEmbedding(trx_cat_cardinalities, emb_dim=cat_emb_dim, out_dim=d_model)
        self.geo_cat_proj = MultiFieldEmbedding(geo_cat_cardinalities, emb_dim=cat_emb_dim, out_dim=d_model)

        self.modality_emb = nn.Embedding(3, modality_emb_dim, padding_idx=0)
        self.modality_proj = nn.Linear(modality_emb_dim, d_model)
        self.dropout = nn.Dropout(dropout)

        if encoder_type == "gru":
            self.encoder = nn.GRU(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
        elif encoder_type == "tcn":
            self.encoder = nn.ModuleList(
                [
                    _TCNBlock(
                        channels=d_model,
                        kernel_size=tcn_kernel_size,
                        dilation=2**i,
                        dropout=dropout,
                    )
                    for i in range(num_layers)
                ]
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

    def forward(
        self,
        trx_dense: torch.Tensor,
        trx_cat: torch.Tensor,
        geo_cat: torch.Tensor,
        time_feat: torch.Tensor,
        modality: torch.Tensor,
        mask: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = trx_dense.shape
        
        # 处理空序列情况 (L=0)
        if L == 0:
            out_dim = self.trx_dense_proj.net[-1].normalized_shape[0]
            out = torch.zeros(B, 0, out_dim, device=trx_dense.device)
            pooled = torch.zeros(B, out_dim, device=trx_dense.device)
            return out, pooled
        
        valid = mask > 0.5
        modality_id = modality.long().clamp(min=0, max=2)
        
        # 检查是否有样本的所有位置都被 mask 掉
        valid_count = valid.sum(dim=1)
        if valid_count.min() == 0:
            valid = valid | (valid_count == 0).unsqueeze(1)

        h = (
            self.trx_dense_proj(trx_dense)
            + self.trx_cat_proj(trx_cat)
            + self.geo_cat_proj(geo_cat)
            + self.time_feat_proj(time_feat)
            + self.delta_time_proj(delta_t)
            + self.modality_proj(self.modality_emb(modality_id))
        )
        h = self.dropout(h)

        if self.encoder_type == "gru":
            lengths = valid.sum(dim=1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
            packed_out, _ = self.encoder(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=L)
        elif self.encoder_type == "tcn":
            out = h.transpose(1, 2)
            for block in self.encoder:
                out = block(out)
            out = out.transpose(1, 2)
        else:
            key_padding_mask = ~valid
            out = self.encoder(h, src_key_padding_mask=key_padding_mask)

        out = self.norm(out)
        out = out * valid.unsqueeze(-1)

        denom = valid.sum(dim=1, keepdim=True).clamp(min=1)
        pooled = out.sum(dim=1) / denom
        return out, pooled
