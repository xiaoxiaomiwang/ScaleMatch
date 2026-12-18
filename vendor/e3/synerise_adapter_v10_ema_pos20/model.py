from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.heads import MultiLabelHead
from models.token_projector import build_projector


class QuantizedSemanticEncoder(nn.Module):
    """Embeds each of the 16 product/query PQ code positions categorically."""

    def __init__(
        self,
        code_length: int,
        semantic_sources: int,
        embedding_dim: int,
        d_model: int,
    ):
        super().__init__()
        self.code_length = int(code_length)
        self.semantic_sources = int(semantic_sources)
        self.code_embeddings = nn.ModuleList(
            [nn.Embedding(257, embedding_dim, padding_idx=0) for _ in range(code_length)]
        )
        self.source_embedding = nn.Embedding(max(1, semantic_sources), embedding_dim)
        self.proj = nn.Sequential(
            nn.Linear(embedding_dim, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )

    def forward(self, codes: torch.Tensor, source_mask: torch.Tensor) -> torch.Tensor:
        # codes: [B,L,S,P] or [B,L,P]; raw code 0 is valid, so reserve embedding 0 for missing.
        if codes.ndim == 3:
            codes = codes.unsqueeze(2)
            source_mask = source_mask.unsqueeze(2)
        embedded = []
        for pos, layer in enumerate(self.code_embeddings):
            code_idx = (codes[..., pos].long() + 1).clamp(min=1, max=256)
            embedded.append(layer(code_idx))
        h = torch.stack(embedded, dim=-2).mean(dim=-2)
        source_ids = torch.arange(h.size(2), device=h.device)
        h = h + self.source_embedding(source_ids).view(1, 1, h.size(2), -1)
        mask = source_mask.unsqueeze(-1).to(h.dtype)
        h = (h * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1.0)
        return self.proj(h)


class SyneriseMesoEncoder(nn.Module):
    def __init__(
        self,
        dense_dim: int,
        category_cardinality: int,
        price_cardinality: int,
        code_length: int,
        d_model: int,
        cat_emb_dim: int,
        semantic_emb_dim: int,
        num_layers: int,
        nhead: int,
        ff_dim: int,
        max_len: int,
        dropout: float,
    ):
        super().__init__()
        self.dense_proj = nn.Sequential(
            nn.Linear(dense_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        self.category_emb = nn.Embedding(category_cardinality, cat_emb_dim, padding_idx=0)
        self.price_emb = nn.Embedding(price_cardinality, cat_emb_dim, padding_idx=0)
        self.cat_proj = nn.Linear(cat_emb_dim * 2, d_model)
        self.semantic = QuantizedSemanticEncoder(
            code_length=code_length,
            semantic_sources=2,
            embedding_dim=semantic_emb_dim,
            d_model=d_model,
        )
        self.position = nn.Embedding(max_len, d_model)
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
        dense: torch.Tensor,
        cat: torch.Tensor,
        semantic: torch.Tensor,
        semantic_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, length, _ = dense.shape
        positions = torch.arange(length, device=dense.device).unsqueeze(0)
        cat_h = torch.cat(
            [self.category_emb(cat[..., 0]), self.price_emb(cat[..., 1])], dim=-1
        )
        h = (
            self.dense_proj(dense)
            + self.cat_proj(cat_h)
            + self.semantic(semantic, semantic_mask)
            + self.position(positions)
        )
        # Calendar buckets remain valid even when empty; the first dense feature marks activity.
        mask = torch.ones((batch_size, length), dtype=dense.dtype, device=dense.device)
        out = self.norm(self.encoder(h))
        pooled = out.mean(dim=1)
        return out, pooled, mask


class SyneriseMicroEncoder(nn.Module):
    def __init__(
        self,
        category_cardinality: int,
        price_cardinality: int,
        entity_hash_buckets: int,
        code_length: int,
        d_model: int,
        cat_emb_dim: int,
        semantic_emb_dim: int,
        num_layers: int,
        nhead: int,
        ff_dim: int,
        max_len: int,
        dropout: float,
    ):
        super().__init__()
        self.event_emb = nn.Embedding(6, cat_emb_dim, padding_idx=0)
        self.entity_emb = nn.Embedding(entity_hash_buckets + 1, cat_emb_dim, padding_idx=0)
        self.category_emb = nn.Embedding(category_cardinality, cat_emb_dim, padding_idx=0)
        self.price_emb = nn.Embedding(price_cardinality, cat_emb_dim, padding_idx=0)
        self.cat_proj = nn.Linear(cat_emb_dim * 4, d_model)
        self.semantic = QuantizedSemanticEncoder(
            code_length=code_length,
            semantic_sources=1,
            embedding_dim=semantic_emb_dim,
            d_model=d_model,
        )
        self.time_proj = nn.Sequential(
            nn.Linear(6, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )
        self.position = nn.Embedding(max_len, d_model)
        self.empty_token = nn.Parameter(torch.randn(d_model) * 0.02)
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

    @staticmethod
    def _time_features(delta_hours: torch.Tensor, hour: torch.Tensor, dow: torch.Tensor):
        hour_f = hour.float()
        dow_f = dow.float()
        return torch.stack(
            [
                torch.log1p(delta_hours.clamp(min=0.0) / 24.0),
                torch.sin(2 * math.pi * hour_f / 24.0),
                torch.cos(2 * math.pi * hour_f / 24.0),
                torch.sin(2 * math.pi * dow_f / 7.0),
                torch.cos(2 * math.pi * dow_f / 7.0),
                (dow_f >= 5).float(),
            ],
            dim=-1,
        )

    def forward(self, batch: Dict[str, torch.Tensor]):
        mask = batch["micro_mask"] > 0.5
        batch_size, length = mask.shape
        cat_h = torch.cat(
            [
                self.event_emb(batch["micro_event_type"]),
                self.entity_emb(batch["micro_entity_hash"]),
                self.category_emb(batch["micro_category"]),
                self.price_emb(batch["micro_price"]),
            ],
            dim=-1,
        )
        positions = torch.arange(length, device=mask.device).unsqueeze(0)
        h = (
            self.cat_proj(cat_h)
            + self.semantic(batch["micro_semantic"], batch["micro_semantic_mask"])
            + self.time_proj(
                self._time_features(
                    batch["micro_delta_hours"],
                    batch["micro_hour"],
                    batch["micro_day_of_week"],
                )
            )
            + self.position(positions)
        )

        effective_mask = mask.clone()
        empty = ~effective_mask.any(dim=1)
        if empty.any():
            h = h.clone()
            h[empty, 0] = self.empty_token
            effective_mask[empty, 0] = True
        out = self.encoder(h, src_key_padding_mask=~effective_mask)
        out = self.norm(out) * effective_mask.unsqueeze(-1)
        pooled = out.sum(dim=1) / effective_mask.sum(dim=1, keepdim=True).clamp(min=1)
        return out, pooled, effective_mask.float(), empty


def _masked_soft_bce(
    logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    mask = mask.to(device=loss.device, dtype=loss.dtype)
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


class LLMPrototypeHead(nn.Module):
    """MBD-v15-style matching against offline prototype text embeddings."""

    def __init__(
        self,
        d_model: int,
        prototype_embeddings: np.ndarray,
        dropout: float,
        learnable_delta: bool,
        delta_scale: float,
    ):
        super().__init__()
        embeddings = np.asarray(prototype_embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValueError(f"Invalid semantic prototype embeddings: {embeddings.shape}")
        self.num_prototypes = int(embeddings.shape[0])
        self.embedding_dim = int(embeddings.shape[1])
        self.proj = nn.Sequential(
            nn.Linear(d_model, self.embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.embedding_dim),
        )
        base = torch.from_numpy(embeddings)
        self.register_buffer(
            "prototype_base", F.normalize(base, dim=-1), persistent=False
        )
        if learnable_delta:
            self.prototype_delta = nn.Parameter(
                torch.randn_like(base) * float(delta_scale)
            )
        else:
            self.register_buffer(
                "prototype_delta", torch.zeros_like(base), persistent=False
            )
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def text_vectors(self, device, dtype: torch.dtype, use_delta: bool = True) -> torch.Tensor:
        vectors = self.prototype_base.to(device=device, dtype=dtype)
        if use_delta:
            vectors = vectors + self.prototype_delta.to(device=device, dtype=dtype)
        return F.normalize(vectors, dim=-1)

    def forward(self, representation: torch.Tensor) -> torch.Tensor:
        projected = F.normalize(self.proj(representation), dim=-1)
        prototypes = self.text_vectors(projected.device, projected.dtype, use_delta=True)
        return projected @ prototypes.t() * self.logit_scale.exp().clamp(max=50.0)




class TaskPrototypeHead(nn.Module):
    """Original v15 task-space calibration for Macro/Meso prototypes."""

    def __init__(self, d_model: int, num_prototypes: int, task_dim: int, dropout: float):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model, task_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(task_dim),
        )
        self.prototype = nn.Parameter(torch.randn(num_prototypes, task_dim) * 0.02)
        self.logit_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.normalize(self.proj(z), dim=-1)
        p = F.normalize(self.prototype, dim=-1)
        return h @ p.t() * self.logit_scale.exp().clamp(max=20.0)


class SemanticTokenCompiler(nn.Module):
    """Original v15 Meso transition-token compiler."""

    def __init__(
        self,
        d_model: int,
        context_dim: int,
        num_tokens: int,
        nhead: int,
        hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.d_model = int(d_model)
        self.anchor_tokens = nn.Parameter(torch.randn(self.num_tokens, self.d_model) * 0.02)
        self.proto_mlp = nn.Sequential(
            nn.Linear(self.d_model + int(context_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden_dim), self.num_tokens * self.d_model),
        )
        self.cross_attn = nn.MultiheadAttention(
            self.d_model, int(nhead), dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, context_repr: torch.Tensor, scale_context: torch.Tensor) -> torch.Tensor:
        batch_size = context_repr.size(0)
        proto = self.proto_mlp(torch.cat([context_repr, scale_context], dim=-1)).view(
            batch_size, self.num_tokens, self.d_model
        )
        anchors = self.anchor_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        aligned, _ = self.cross_attn(anchors, proto, proto, need_weights=False)
        return self.norm(proto + aligned + anchors)


class SemanticHorizonFusionBlock(nn.Module):
    """Original v15 sequence/transition-semantic fusion for Meso."""

    def __init__(self, d_model: int, nhead: int, num_layers: int, ff_dim: int, dropout: float):
        super().__init__()
        self.cls_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.summary_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        seq_tokens: torch.Tensor,
        seq_mask: torch.Tensor,
        semantic_tokens: torch.Tensor,
        pooled_context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = pooled_context.size(0)
        cls = self.cls_proj(pooled_context).unsqueeze(1)
        cls_mask = torch.ones((batch_size, 1), dtype=seq_mask.dtype, device=seq_mask.device)
        sem_mask = torch.ones(
            (batch_size, semantic_tokens.size(1)),
            dtype=seq_mask.dtype,
            device=seq_mask.device,
        )
        tokens = torch.cat([cls, seq_tokens, semantic_tokens], dim=1)
        mask = torch.cat([cls_mask, seq_mask, sem_mask], dim=1)
        out = self.out_norm(
            self.encoder(tokens, src_key_padding_mask=~(mask > 0.5))
        )
        denom = seq_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        seq_summary = (seq_tokens * seq_mask.unsqueeze(-1)).sum(dim=1) / denom
        sem_summary = semantic_tokens.mean(dim=1)
        return out[:, 0], self.summary_proj(torch.cat([seq_summary, sem_summary], dim=-1))


class SequenceHorizonFusionBlock(nn.Module):
    """Original v15 pure event-sequence fusion for Micro."""

    def __init__(self, d_model: int, nhead: int, num_layers: int, ff_dim: int, dropout: float):
        super().__init__()
        self.cls_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        seq_tokens: torch.Tensor,
        seq_mask: torch.Tensor,
        pooled_context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = pooled_context.size(0)
        cls = self.cls_proj(pooled_context).unsqueeze(1)
        cls_mask = torch.ones((batch_size, 1), dtype=seq_mask.dtype, device=seq_mask.device)
        tokens = torch.cat([cls, seq_tokens], dim=1)
        mask = torch.cat([cls_mask, seq_mask], dim=1)
        out = self.out_norm(
            self.encoder(tokens, src_key_padding_mask=~(mask > 0.5))
        )
        denom = seq_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        seq_summary = (seq_tokens * seq_mask.unsqueeze(-1)).sum(dim=1) / denom
        return out[:, 0], seq_summary



class SyneriseScaleMatch(nn.Module):
    """
    Original ScaleMatch-v15 topology with Synerise-only input adapters.

    Macro has no sequence encoder/projector; Meso is sequence plus transition
    semantics; Micro is pure event sequence. Cross-horizon fusion and ordered
    residual reinjection are identical to v15.
    """

    def __init__(
        self,
        cfg: dict,
        manifest: dict,
        prototype_embeddings: Dict[str, np.ndarray] | None = None,
    ):
        super().__init__()
        model_cfg = cfg["model"]
        d_model = int(model_cfg["d_model"])
        nhead = int(model_cfg["nhead"])
        ff_dim = int(model_cfg["ff_dim"])
        num_layers = int(model_cfg["num_layers"])
        dropout = float(model_cfg.get("dropout", 0.1))
        cat_emb_dim = int(model_cfg["cat_emb_dim"])
        semantic_emb_dim = int(model_cfg["semantic_emb_dim"])
        category_cardinality = int(manifest["category_cardinality"])
        price_cardinality = int(manifest["price_cardinality"])

        self.d_model = d_model
        self.tau_macro = float(model_cfg.get("tau_macro", 120.0))
        self.tau_meso = float(model_cfg.get("tau_meso", 30.0))
        self.tau_micro = float(model_cfg.get("tau_micro", 7.0))

        # Only these two encoders are dataset adapters. Their positions and roles
        # are the same as MesoEncoder and MicroEncoder in the original v15 model.
        common = dict(
            category_cardinality=category_cardinality,
            price_cardinality=price_cardinality,
            code_length=int(manifest["semantic_code_length"]),
            d_model=d_model,
            cat_emb_dim=cat_emb_dim,
            semantic_emb_dim=semantic_emb_dim,
            num_layers=num_layers,
            nhead=nhead,
            ff_dim=ff_dim,
            dropout=dropout,
        )
        self.meso_encoder = SyneriseMesoEncoder(
            dense_dim=int(manifest["meso"]["dense_dim"]),
            max_len=int(manifest["meso"]["num_buckets"]),
            **common,
        )
        self.micro_encoder = SyneriseMicroEncoder(
            entity_hash_buckets=int(manifest["entity_hash_buckets"]),
            max_len=int(manifest["micro"]["max_events"]),
            **common,
        )
        projector_type = str(model_cfg.get("projector_type", "learnable_queries"))
        self.meso_projector = build_projector(
            projector_type, int(model_cfg["meso_tokens"]), d_model, dropout=dropout
        )
        self.micro_projector = build_projector(
            projector_type, int(model_cfg["micro_tokens"]), d_model, dropout=dropout
        )

        self.enforce_modality_order = bool(
            model_cfg.get("v15_enforce_modality_order", True)
        )
        init_macro = float(model_cfg.get("v15_macro_weight_init", 0.7))
        init_meso = float(model_cfg.get("v15_meso_weight_init", 1.0))
        init_micro = float(model_cfg.get("v15_micro_weight_init", 1.3))
        if self.enforce_modality_order:
            self.scale_raw_a = nn.Parameter(torch.tensor(self._inv_softplus(init_macro)))
            self.scale_raw_b = nn.Parameter(
                torch.tensor(self._inv_softplus(max(1e-4, init_meso - init_macro)))
            )
            self.scale_raw_c = nn.Parameter(
                torch.tensor(self._inv_softplus(max(1e-4, init_micro - init_meso)))
            )
        else:
            self.modality_weight_raw = nn.Parameter(
                torch.tensor(
                    [
                        self._inv_softplus(init_macro),
                        self._inv_softplus(init_meso),
                        self._inv_softplus(init_micro),
                    ],
                    dtype=torch.float32,
                )
            )

        self.scale_context_dim = 31
        self.semantic_meso = SemanticTokenCompiler(
            d_model=d_model,
            context_dim=self.scale_context_dim,
            num_tokens=int(model_cfg.get("v15_semantic_tokens_meso", 2)),
            nhead=int(model_cfg.get("v15_semantic_nhead", nhead)),
            hidden_dim=int(model_cfg.get("v15_semantic_hidden_dim", d_model)),
            dropout=dropout,
        )
        horizon_layers = int(model_cfg.get("v15_horizon_fusion_layers", 1))
        horizon_nhead = int(model_cfg.get("v15_horizon_nhead", nhead))
        horizon_ff = int(model_cfg.get("v15_horizon_ff_dim", ff_dim))
        self.fuse_meso = SemanticHorizonFusionBlock(
            d_model, horizon_nhead, horizon_layers, horizon_ff, dropout
        )
        self.fuse_micro = SequenceHorizonFusionBlock(
            d_model, horizon_nhead, horizon_layers, horizon_ff, dropout
        )

        self.cross_horizon_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_horizon_type_emb = nn.Embedding(4, d_model)
        cross_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=int(model_cfg.get("v15_cross_horizon_nhead", nhead)),
            dim_feedforward=int(model_cfg.get("v15_cross_horizon_ff_dim", ff_dim)),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.cross_horizon_encoder = nn.TransformerEncoder(
            cross_layer,
            num_layers=int(model_cfg.get("v15_cross_horizon_layers", 2)),
        )
        self.cross_horizon_norm = nn.LayerNorm(d_model)
        self.summary_proj = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        self.weight_gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.Sigmoid()
        )
        self.head = MultiLabelHead(
            d_model=d_model,
            num_labels=int(cfg["task"]["num_labels"]),
            hidden_dim=int(model_cfg.get("head_hidden_dim", d_model)),
            dropout=dropout,
        )
        # Optional auxiliary head: each sparse target category learns which
        # temporal scale is most useful.  It is a residual on the unchanged
        # ScaleMatch head, so disabling it exactly preserves existing runs.
        label_scale_cfg = model_cfg.get("label_aware_scale_head", {})
        self.label_aware_scale_enabled = bool(label_scale_cfg.get("enabled", False))
        self.label_aware_scale_residual = float(label_scale_cfg.get("residual_scale", 0.25))
        if self.label_aware_scale_enabled:
            num_labels = int(cfg["task"]["num_labels"])
            self.label_scale_queries = nn.Parameter(torch.randn(num_labels, d_model) * 0.02)
            self.label_scale_bias = nn.Parameter(torch.zeros(num_labels, 3))
            self.label_scale_output_bias = nn.Parameter(torch.zeros(num_labels))
            initial_temperature = float(label_scale_cfg.get("initial_logit_scale", 2.0))
            self.label_scale_logit_scale = nn.Parameter(
                torch.tensor(math.log(max(initial_temperature, 1e-3)))
            )

        proto_cfg = cfg["semantic_prototypes"]
        self.semantic_proto_enabled = bool(proto_cfg.get("enabled", True))
        if prototype_embeddings is None and self.semantic_proto_enabled:
            path = (
                Path(cfg["data"]["output_root"])
                / "semantic_prototypes"
                / "prototype_embeddings.npz"
            )
            if not path.exists():
                raise FileNotFoundError(
                    "Prototype embeddings are missing. Run "
                    "synerise_adapter_v4_resolution_matched_5_20_64.prepare --only prototypes first: "
                    f"{path}"
                )
            pack = np.load(path, allow_pickle=False)
            prototype_embeddings = {
                scale: np.asarray(pack[scale], dtype=np.float32)
                for scale in ("macro", "meso")
            }
        if prototype_embeddings is None:
            prototype_embeddings = {
                "macro": np.ones((10, d_model), dtype=np.float32),
                "meso": np.ones((8, d_model), dtype=np.float32),
            }

        learnable_delta = bool(proto_cfg.get("learnable_text_delta", True))
        delta_scale = float(proto_cfg.get("text_delta_scale", 0.02))
        self.semantic_proto_loss_weight = float(proto_cfg.get("loss_weight", 1.0))
        self.semantic_proto_macro_weight = float(proto_cfg.get("macro_weight", 0.05))
        self.semantic_proto_meso_weight = float(proto_cfg.get("meso_weight", 0.03))
        self.semantic_proto_text_ce_weight = float(
            proto_cfg.get("text_ce_weight", 0.02)
        )
        profile_cfg = model_cfg.get("macro_text_profile", {})
        self.macro_profile_use_text_delta = bool(
            profile_cfg.get("use_text_delta", False)
        )
        self.macro_profile_temperature = float(profile_cfg.get("temperature", 1.0))
        self.meso_llm_residual_scale = float(
            profile_cfg.get("meso_llm_residual_scale", 1.0)
        )
        self.proto_macro = LLMPrototypeHead(
            d_model,
            prototype_embeddings["macro"],
            dropout,
            learnable_delta,
            delta_scale,
        )
        self.proto_meso = LLMPrototypeHead(
            d_model,
            prototype_embeddings["meso"],
            dropout,
            learnable_delta,
            delta_scale,
        )
        self.macro_profile_to_model = self._make_text_to_model(
            self.proto_macro.embedding_dim, d_model, dropout
        )
        self.meso_llm_to_model = self._make_text_to_model(
            self.proto_meso.embedding_dim, d_model, dropout
        )
        self.meso_llm_gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.Sigmoid()
        )

        dual_cfg = proto_cfg.get("dual_proto", {})
        self.dual_proto_enabled = bool(dual_cfg.get("enabled", True))
        self.dual_proto_final_loss_weight = float(
            dual_cfg.get("final_loss_weight", 0.2)
        )
        self.dual_proto_task_aux_weight = float(
            dual_cfg.get("task_aux_weight", 0.0)
        )
        self.dual_proto_beta_max = float(dual_cfg.get("beta_max", 0.3))
        beta_init = float(dual_cfg.get("beta_init", 0.05))
        task_dim = int(dual_cfg.get("task_dim", d_model))
        self.task_proto_macro = TaskPrototypeHead(
            d_model, self.proto_macro.num_prototypes, task_dim, dropout
        )
        self.task_proto_meso = TaskPrototypeHead(
            d_model, self.proto_meso.num_prototypes, task_dim, dropout
        )
        self.dual_beta_macro_raw = nn.Parameter(
            torch.tensor(self._beta_to_raw(beta_init, self.dual_proto_beta_max))
        )
        self.dual_beta_meso_raw = nn.Parameter(
            torch.tensor(self._beta_to_raw(beta_init, self.dual_proto_beta_max))
        )

        self.macro_dense_dim = int(manifest["macro"]["dense_dim"])
        self.macro_cat_dim = 2
        self.macro_stat_dim = (
            9 * self.macro_dense_dim + 3 * self.macro_cat_dim + 4
        )
        sketch_cfg = model_cfg.get("macro_semantic_sketch", {})
        self.macro_numeric_residual_scale = float(
            sketch_cfg.get("numeric_residual_scale", 1.0)
        )
        self.macro_numeric_to_model = nn.Sequential(
            nn.Linear(self.macro_stat_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        self.macro_profile_gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.Sigmoid()
        )
        self.macro_profile_norm = nn.LayerNorm(d_model)
        self.register_buffer(
            "macro_cat_denominator",
            torch.tensor(
                [
                    max(category_cardinality - 1, 1),
                    max(price_cardinality - 1, 1),
                ],
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "macro_bucket_delta",
            self._bucket_centers(manifest["macro"]),
            persistent=False,
        )
        self.register_buffer(
            "meso_bucket_delta",
            self._bucket_centers(manifest["meso"]),
            persistent=False,
        )

    @staticmethod
    def _bucket_centers(scale_meta: dict) -> torch.Tensor:
        view_days = float(scale_meta["view_days"])
        bucket_days = float(scale_meta["bucket_days"])
        return torch.tensor(
            [
                view_days - (index + 0.5) * bucket_days
                for index in range(int(scale_meta["num_buckets"]))
            ],
            dtype=torch.float32,
        )

    @staticmethod
    def _make_text_to_model(
        embedding_dim: int, d_model: int, dropout: float
    ) -> nn.Module:
        return nn.Sequential(
            nn.Linear(embedding_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )

    @staticmethod
    def _inv_softplus(x: float) -> float:
        value = torch.tensor(float(x))
        return float(torch.log(torch.exp(value) - 1.0 + 1e-8))

    @staticmethod
    def _beta_to_raw(beta: float, beta_max: float) -> float:
        if beta_max <= 0:
            return -20.0
        ratio = min(max(beta / beta_max, 1e-4), 1.0 - 1e-4)
        return math.log(ratio / (1.0 - ratio))

    def _beta_values(self) -> Tuple[torch.Tensor, torch.Tensor]:
        beta_max = max(float(self.dual_proto_beta_max), 0.0)
        return (
            torch.sigmoid(self.dual_beta_macro_raw) * beta_max,
            torch.sigmoid(self.dual_beta_meso_raw) * beta_max,
        )

    def _modality_scales(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.enforce_modality_order:
            macro = F.softplus(self.scale_raw_a)
            meso = macro + F.softplus(self.scale_raw_b)
            micro = meso + F.softplus(self.scale_raw_c)
            return macro, meso, micro
        values = F.softplus(self.modality_weight_raw)
        return values[0], values[1], values[2]

    @staticmethod
    def _safe_exp_decay(
        delta_t: torch.Tensor, tau: float, mask: torch.Tensor
    ) -> torch.Tensor:
        return torch.exp(
            -delta_t.clamp(min=0.0) / max(float(tau), 1e-6)
        ) * mask

    @staticmethod
    def _masked_mean(
        x: torch.Tensor, weights: torch.Tensor, eps: float = 1e-6
    ) -> torch.Tensor:
        return (x * weights).sum(dim=1) / (weights.sum(dim=1) + eps)

    @staticmethod
    def _masked_feature_mean(
        x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6
    ) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(dtype=x.dtype)
        return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=eps)

    @staticmethod
    def _segment_mask(
        length: int, start: float, end: float, device: torch.device
    ) -> torch.Tensor:
        index = torch.arange(length, device=device, dtype=torch.float32)
        return ((index >= length * start) & (index < length * end)).float()

    @staticmethod
    def _count(dense: torch.Tensor, index: int) -> torch.Tensor:
        return torch.expm1(dense[..., index].clamp(min=0.0, max=20.0))

    def _build_scale_context_features(
        self, batch: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Synerise mapping into the unchanged v15 8+11+12 context contract."""
        macro_dense = batch["macro_dense"]
        meso_dense = batch["meso_dense"]
        dtype, device = macro_dense.dtype, macro_dense.device
        macro_mask = torch.ones(
            macro_dense.shape[:2], dtype=dtype, device=device
        )
        meso_mask = torch.ones(
            meso_dense.shape[:2], dtype=dtype, device=device
        )
        micro_mask = batch["micro_mask"].to(dtype=dtype)
        event_type = batch["micro_event_type"]

        macro_total = self._count(macro_dense, 0)
        meso_total = self._count(meso_dense, 0)
        macro_active = (macro_total > 0).to(dtype)
        meso_active = (meso_total > 0).to(dtype)
        micro_item = ((event_type >= 1) & (event_type <= 3)).to(dtype)
        micro_context = ((event_type == 4) | (event_type == 5)).to(dtype)
        micro_buy = (event_type == 1).to(dtype)

        macro_total_sum = (macro_total * macro_mask).sum(dim=1)
        meso_total_sum = (meso_total * meso_mask).sum(dim=1)
        macro_active_sum = (macro_active * macro_mask).sum(dim=1)
        meso_active_sum = (meso_active * meso_mask).sum(dim=1)
        micro_total_count = micro_mask.sum(dim=1)
        micro_item_count = (micro_item * micro_mask).sum(dim=1)
        micro_context_count = (micro_context * micro_mask).sum(dim=1)
        micro_buy_count = (micro_buy * micro_mask).sum(dim=1)
        base = torch.stack(
            [
                macro_total_sum,
                meso_total_sum,
                macro_active_sum,
                meso_active_sum,
                micro_total_count,
                micro_item_count,
                micro_context_count,
                micro_buy_count,
            ],
            dim=-1,
        )

        macro_delta = self.macro_bucket_delta.to(
            device=device, dtype=dtype
        ).unsqueeze(0).expand_as(macro_mask)
        meso_delta = self.meso_bucket_delta.to(
            device=device, dtype=dtype
        ).unsqueeze(0).expand_as(meso_mask)
        micro_delta = batch["micro_delta_hours"].to(dtype=dtype) / 24.0
        macro_w = self._safe_exp_decay(
            macro_delta, self.tau_macro, macro_mask
        )
        meso_w = self._safe_exp_decay(meso_delta, self.tau_meso, meso_mask)
        micro_w = self._safe_exp_decay(
            micro_delta, self.tau_micro, micro_mask
        )
        m_macro, m_meso, m_micro = self._modality_scales()

        macro_decay_total = (macro_total * macro_w).sum(dim=1)
        macro_decay_active = (macro_active * macro_w).sum(dim=1)
        meso_decay_total = (meso_total * meso_w).sum(dim=1)
        meso_decay_active = (meso_active * meso_w).sum(dim=1)
        micro_decay_total = micro_w.sum(dim=1)
        micro_decay_item = (micro_item * micro_w).sum(dim=1)
        micro_decay_context = (micro_context * micro_w).sum(dim=1)
        micro_decay_buy = (micro_buy * micro_w).sum(dim=1)
        aligned = torch.stack(
            [
                m_macro * macro_decay_total,
                m_macro * macro_decay_active,
                m_macro * self._masked_mean(macro_w, macro_mask),
                m_meso * meso_decay_total,
                m_meso * meso_decay_active,
                m_meso * self._masked_mean(meso_w, meso_mask),
                m_micro * micro_decay_total,
                m_micro * micro_decay_item,
                m_micro * micro_decay_context,
                m_micro * micro_decay_buy,
                m_micro * self._masked_mean(micro_w, micro_mask),
            ],
            dim=-1,
        )

        eps = 1e-6
        macro_recent = macro_decay_total / (macro_total_sum + eps)
        meso_recent = meso_decay_total / (meso_total_sum + eps)
        micro_recent = micro_decay_total / (micro_total_count + eps)
        macro_density = macro_active_sum / (macro_mask.sum(dim=1) + eps)
        meso_density = meso_active_sum / (meso_mask.sum(dim=1) + eps)
        trend = torch.stack(
            [
                macro_recent,
                meso_recent,
                micro_recent,
                torch.log1p(meso_total_sum) - torch.log1p(macro_total_sum),
                torch.log1p(micro_total_count) - torch.log1p(meso_total_sum),
                micro_item_count / (micro_total_count + eps),
                micro_context_count / (micro_total_count + eps),
                meso_density - macro_density,
                micro_recent - meso_recent,
                self._masked_mean(macro_delta, macro_mask),
                self._masked_mean(meso_delta, meso_mask),
                self._masked_mean(micro_delta, micro_mask),
            ],
            dim=-1,
        )
        context = torch.cat(
            [
                torch.log1p(base.clamp(min=0.0)),
                torch.log1p(aligned.clamp(min=0.0)),
                torch.tanh(trend),
            ],
            dim=-1,
        )
        if context.size(-1) != self.scale_context_dim:
            raise RuntimeError(
                f"scale context dim mismatch: {context.size(-1)}"
            )
        return context

    def _macro_dense_sketch(
        self, batch: Dict[str, torch.Tensor], dtype: torch.dtype
    ) -> List[torch.Tensor]:
        dense = batch["macro_dense"].to(dtype=dtype)
        mask = torch.ones(
            dense.shape[:2], dtype=dtype, device=dense.device
        )
        values = dense.abs()
        mean = self._masked_feature_mean(values, mask)
        second = self._masked_feature_mean(values * values, mask)
        std = (second - mean * mean).clamp(min=0.0).sqrt()
        maximum = values.amax(dim=1)
        delta = self.macro_bucket_delta.to(
            device=dense.device, dtype=dtype
        ).unsqueeze(0).expand_as(mask)
        recent = self._masked_feature_mean(
            values,
            self._safe_exp_decay(delta, self.tau_macro, mask),
        )
        length = int(dense.size(1))
        old = self._masked_feature_mean(
            values,
            mask * self._segment_mask(
                length, 0.0, 1.0 / 3.0, dense.device
            ).view(1, length),
        )
        middle = self._masked_feature_mean(
            values,
            mask * self._segment_mask(
                length, 1.0 / 3.0, 2.0 / 3.0, dense.device
            ).view(1, length),
        )
        new = self._masked_feature_mean(
            values,
            mask * self._segment_mask(
                length, 2.0 / 3.0, 1.0, dense.device
            ).view(1, length),
        )
        mean_l, std_l, max_l = (
            torch.log1p(mean),
            torch.log1p(std),
            torch.log1p(maximum),
        )
        recent_l, old_l, middle_l, new_l = (
            torch.log1p(recent),
            torch.log1p(old),
            torch.log1p(middle),
            torch.log1p(new),
        )
        return [
            mean_l,
            std_l,
            max_l,
            recent_l,
            old_l,
            middle_l,
            new_l,
            torch.tanh(new_l - old_l),
            torch.tanh(recent_l - mean_l),
        ]

    def _macro_cat_sketch(
        self, batch: Dict[str, torch.Tensor], dtype: torch.dtype
    ) -> List[torch.Tensor]:
        cat = batch["macro_cat"][:, :, : self.macro_cat_dim]
        mask = torch.ones(
            cat.shape[:2], dtype=dtype, device=cat.device
        )
        cat_float = cat.to(dtype=dtype)
        denominator = self.macro_cat_denominator.to(
            device=cat.device, dtype=dtype
        ).view(1, 1, -1)
        valid_count = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        nonzero = (
            (cat_float > 0).to(dtype) * mask.unsqueeze(-1)
        ).sum(dim=1) / valid_count
        id_mean = (
            (cat_float / denominator).clamp(0.0, 1.0)
            * mask.unsqueeze(-1)
        ).sum(dim=1) / valid_count
        pair_mask = (mask[:, 1:] * mask[:, :-1]).unsqueeze(-1)
        switches = (cat[:, 1:] != cat[:, :-1]).to(dtype)
        switch_rate = (switches * pair_mask).sum(
            dim=1
        ) / pair_mask.sum(dim=1).clamp(min=1.0)
        return [nonzero.clamp(0.0, 1.0), switch_rate, id_mean]

    def _macro_global_sketch(
        self, batch: Dict[str, torch.Tensor], dtype: torch.dtype
    ) -> torch.Tensor:
        dense = batch["macro_dense"].to(dtype=dtype)
        batch_size, length, _ = dense.shape
        mask = torch.ones(
            (batch_size, length), dtype=dtype, device=dense.device
        )
        valid_count = mask.sum(dim=1)
        activity = (
            (dense[:, :, 0].abs() > 0).to(dtype) * mask
        ).sum(dim=1) / valid_count.clamp(min=1.0)
        delta = self.macro_bucket_delta.to(
            device=dense.device, dtype=dtype
        ).unsqueeze(0).expand_as(mask)
        return torch.stack(
            [
                valid_count / max(float(length), 1.0),
                activity,
                torch.tanh(
                    self._masked_mean(delta, mask)
                    / max(self.tau_macro, 1.0)
                ),
                self._masked_mean(
                    self._safe_exp_decay(delta, self.tau_macro, mask),
                    mask,
                ),
            ],
            dim=-1,
        )

    def _macro_numeric_sketch(
        self, batch: Dict[str, torch.Tensor], reference: torch.Tensor
    ) -> torch.Tensor:
        parts = self._macro_dense_sketch(batch, reference.dtype)
        parts.extend(self._macro_cat_sketch(batch, reference.dtype))
        parts.append(self._macro_global_sketch(batch, reference.dtype))
        sketch = torch.cat(parts, dim=-1)
        if sketch.size(-1) != self.macro_stat_dim:
            raise RuntimeError(
                f"macro sketch dim mismatch: {sketch.size(-1)}"
            )
        return sketch.to(device=reference.device, dtype=reference.dtype)

    def _macro_profile_weights(
        self,
        batch: Dict[str, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if (
            "macro_proto_soft" not in batch
            or "macro_proto_mask" not in batch
        ):
            count = self.proto_macro.num_prototypes
            return torch.full(
                (1, count), 1.0 / count, device=device, dtype=dtype
            )
        mask = batch["macro_proto_mask"].to(device=device, dtype=dtype)
        weights = (
            batch["macro_proto_soft"].to(device=device, dtype=dtype)
            .clamp(min=0.0)
            * mask
        )
        if (
            self.macro_profile_temperature > 0
            and abs(self.macro_profile_temperature - 1.0) > 1e-6
        ):
            weights = (
                weights.pow(1.0 / self.macro_profile_temperature) * mask
            )
        denominator = weights.sum(dim=-1, keepdim=True)
        fallback = mask / mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return torch.where(
            denominator > 1e-6,
            weights / denominator.clamp(min=1e-6),
            fallback,
        )

    def _macro_profile_repr(
        self, batch: Dict[str, torch.Tensor], reference: torch.Tensor
    ) -> torch.Tensor:
        prototypes = self.proto_macro.text_vectors(
            reference.device,
            reference.dtype,
            use_delta=self.macro_profile_use_text_delta,
        )
        weights = self._macro_profile_weights(
            batch, reference.device, reference.dtype
        )
        if weights.shape[0] == 1 and reference.shape[0] != 1:
            weights = weights.expand(reference.shape[0], -1)
        text_repr = self.macro_profile_to_model(weights @ prototypes)
        numeric_repr = self.macro_numeric_to_model(
            self._macro_numeric_sketch(batch, reference)
        )
        gate = self.macro_profile_gate(
            torch.cat([text_repr, numeric_repr], dim=-1)
        )
        return self.macro_profile_norm(
            text_repr
            + self.macro_numeric_residual_scale * gate * numeric_repr
        )

    def _meso_llm_repr(self, logits: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(logits, dim=-1)
        prototypes = self.proto_meso.text_vectors(
            logits.device, logits.dtype, use_delta=True
        )
        return self.meso_llm_to_model(weights @ prototypes)

    def _meso_route(
        self, seq_repr: torch.Tensor, llm_repr: torch.Tensor
    ) -> torch.Tensor:
        gate = self.meso_llm_gate(
            torch.cat([seq_repr, llm_repr], dim=-1)
        )
        return (
            seq_repr + self.meso_llm_residual_scale * gate * llm_repr
        )

    def _cross_horizon_fuse(
        self,
        macro_repr: torch.Tensor,
        meso_repr: torch.Tensor,
        micro_repr: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = macro_repr.size(0)
        root = self.cross_horizon_token.expand(batch_size, -1, -1)
        tokens = torch.cat(
            [
                root,
                torch.stack([macro_repr, meso_repr, micro_repr], dim=1),
            ],
            dim=1,
        )
        token_types = torch.tensor(
            [0, 1, 2, 3], device=tokens.device, dtype=torch.long
        ).unsqueeze(0).expand(batch_size, -1)
        out = self.cross_horizon_encoder(
            tokens + self.cross_horizon_type_emb(token_types)
        )
        return self.cross_horizon_norm(out)[:, 0]

    @staticmethod
    def _soft_ce(
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        valid = (target * mask).sum(dim=-1) > 1e-6
        if not bool(valid.any()):
            return logits.new_tensor(0.0)
        target = target[valid] * mask[valid]
        target = target / target.sum(
            dim=-1, keepdim=True
        ).clamp(min=1e-6)
        return -(
            target * F.log_softmax(logits[valid], dim=-1)
        ).sum(dim=-1).mean()

    def _weighted_proto_loss(
        self, macro_loss: torch.Tensor, meso_loss: torch.Tensor
    ) -> torch.Tensor:
        return self.semantic_proto_loss_weight * (
            self.semantic_proto_macro_weight * macro_loss
            + self.semantic_proto_meso_weight * meso_loss
        )

    def _semantic_proto_loss(
        self,
        batch: Dict[str, torch.Tensor],
        macro_repr: torch.Tensor,
        meso_repr: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zero = macro_repr.new_tensor(0.0)
        required = [
            "macro_proto_soft",
            "meso_proto_soft",
            "macro_proto_mask",
            "meso_proto_mask",
        ]
        if (
            not self.semantic_proto_enabled
            or any(key not in batch for key in required)
        ):
            return zero, {}

        macro_logits = self.proto_macro(macro_repr)
        meso_logits = self.proto_meso(meso_repr)
        macro_loss = _masked_soft_bce(
            macro_logits,
            batch["macro_proto_soft"],
            batch["macro_proto_mask"],
        )
        meso_loss = _masked_soft_bce(
            meso_logits,
            batch["meso_proto_soft"],
            batch["meso_proto_mask"],
        )
        aux = self._weighted_proto_loss(macro_loss, meso_loss)
        text_ce = zero
        if self.semantic_proto_text_ce_weight > 0:
            text_ce = 0.5 * (
                self._soft_ce(
                    macro_logits,
                    batch["macro_proto_soft"],
                    batch["macro_proto_mask"],
                )
                + self._soft_ce(
                    meso_logits,
                    batch["meso_proto_soft"],
                    batch["meso_proto_mask"],
                )
            )
            aux = aux + self.semantic_proto_text_ce_weight * text_ce
        out = {
            "proto_logits_macro": macro_logits,
            "proto_logits_meso": meso_logits,
            "proto_loss_macro": macro_loss.detach(),
            "proto_loss_meso": meso_loss.detach(),
            "proto_loss_text_ce": text_ce.detach(),
        }
        if (
            not self.dual_proto_enabled
            or self.dual_proto_final_loss_weight <= 0
        ):
            return aux, out

        macro_task_logits = self.task_proto_macro(macro_repr)
        meso_task_logits = self.task_proto_meso(meso_repr)
        beta_macro, beta_meso = self._beta_values()
        macro_final_logits = (
            macro_logits + beta_macro * macro_task_logits
        )
        meso_final_logits = (
            meso_logits + beta_meso * meso_task_logits
        )
        macro_final_loss = _masked_soft_bce(
            macro_final_logits,
            batch["macro_proto_soft"],
            batch["macro_proto_mask"],
        )
        meso_final_loss = _masked_soft_bce(
            meso_final_logits,
            batch["meso_proto_soft"],
            batch["meso_proto_mask"],
        )
        final_aux = (
            self.dual_proto_final_loss_weight
            * self._weighted_proto_loss(
                macro_final_loss, meso_final_loss
            )
        )
        task_aux = zero
        if self.dual_proto_task_aux_weight > 0:
            macro_task_loss = _masked_soft_bce(
                macro_task_logits,
                batch["macro_proto_soft"],
                batch["macro_proto_mask"],
            )
            meso_task_loss = _masked_soft_bce(
                meso_task_logits,
                batch["meso_proto_soft"],
                batch["meso_proto_mask"],
            )
            task_aux = (
                self.dual_proto_task_aux_weight
                * self._weighted_proto_loss(
                    macro_task_loss, meso_task_loss
                )
            )
        out.update(
            {
                "proto_logits_macro_dual": macro_final_logits,
                "proto_logits_meso_dual": meso_final_logits,
                "proto_logits_macro_task": macro_task_logits,
                "proto_logits_meso_task": meso_task_logits,
                "proto_loss_macro_dual": macro_final_loss.detach(),
                "proto_loss_meso_dual": meso_final_loss.detach(),
                "dual_proto_aux_loss": final_aux.detach(),
                "dual_proto_task_aux_loss": task_aux.detach(),
                "dual_proto_beta_macro": beta_macro.detach(),
                "dual_proto_beta_meso": beta_meso.detach(),
            }
        )
        return aux + final_aux + task_aux, out

    def initialize_label_prior(
        self, positive_counts: torch.Tensor, num_users: int
    ) -> None:
        rate = positive_counts.float() / max(1, int(num_users))
        last_linear = None
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                last_linear = module
        if last_linear is not None and last_linear.bias is not None:
            rate = rate.to(last_linear.bias.device).clamp(1e-6, 1 - 1e-6)
            with torch.no_grad():
                last_linear.bias.copy_(torch.log(rate / (1 - rate)))

    def _label_aware_scale_logits(
        self,
        macro_repr: torch.Tensor,
        meso_repr: torch.Tensor,
        micro_repr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scale_repr = torch.stack([macro_repr, meso_repr, micro_repr], dim=1)
        normalized_scales = F.normalize(scale_repr, dim=-1)
        normalized_queries = F.normalize(self.label_scale_queries, dim=-1)
        attention_logits = torch.einsum("bsd,ld->bls", normalized_scales, normalized_queries)
        attention_logits = attention_logits * math.sqrt(float(self.d_model)) + self.label_scale_bias.unsqueeze(0)
        attention = torch.softmax(attention_logits, dim=-1)
        label_context = torch.einsum("bls,bsd->bld", attention, scale_repr)
        label_context = F.normalize(label_context, dim=-1)
        scale = self.label_scale_logit_scale.exp().clamp(max=20.0)
        logits = torch.einsum("bld,ld->bl", label_context, normalized_queries) * scale
        return logits + self.label_scale_output_bias, attention

    def forward(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        meso_seq, meso_pool, meso_mask = self.meso_encoder(
            batch["meso_dense"],
            batch["meso_cat"],
            batch["meso_semantic"],
            batch["meso_semantic_mask"],
        )
        (
            micro_seq,
            micro_pool,
            micro_mask,
            micro_empty,
        ) = self.micro_encoder(batch)

        meso_delta = self.meso_bucket_delta.to(
            meso_seq
        ).unsqueeze(0).expand(meso_seq.size(0), -1)
        micro_delta = (
            batch["micro_delta_hours"].to(micro_seq.dtype) / 24.0
        )
        if micro_empty.any():
            micro_delta = micro_delta.clone()
            micro_delta[micro_empty, 0] = self.tau_micro
        meso_tokens, meso_token_mask = self.meso_projector(
            meso_seq,
            meso_mask,
            meso_delta,
            tau=self.tau_meso,
            window_bias=0.0,
        )
        micro_tokens, micro_token_mask = self.micro_projector(
            micro_seq,
            micro_mask,
            micro_delta,
            tau=self.tau_micro,
            window_bias=0.0,
        )

        m_macro, m_meso, m_micro = self._modality_scales()
        modality_scales = torch.stack(
            [m_macro, m_meso, m_micro], dim=0
        )
        meso_tokens = meso_tokens * m_meso
        micro_tokens = micro_tokens * m_micro
        meso_pool = meso_pool * m_meso
        micro_pool = micro_pool * m_micro

        scale_context = self._build_scale_context_features(batch)
        macro_repr = (
            self._macro_profile_repr(batch, meso_pool) * m_macro
        )
        macro_summary = macro_repr

        meso_sem = self.semantic_meso(meso_pool, scale_context)
        meso_seq_repr, meso_summary = self.fuse_meso(
            meso_tokens,
            meso_token_mask,
            meso_sem,
            meso_pool,
        )
        meso_proto_logits_seq = self.proto_meso(meso_seq_repr)
        meso_llm_repr = self._meso_llm_repr(
            meso_proto_logits_seq
        )
        meso_repr = self._meso_route(
            meso_seq_repr, meso_llm_repr
        )

        micro_repr, micro_summary = self.fuse_micro(
            micro_tokens, micro_token_mask, micro_pool
        )
        horizon_core = self._cross_horizon_fuse(
            macro_repr, meso_repr, micro_repr
        )

        prior_weights = torch.softmax(modality_scales, dim=0)
        weighted_horizon = (
            prior_weights[0] * macro_repr
            + prior_weights[1] * meso_repr
            + prior_weights[2] * micro_repr
        )
        weighted_summary = (
            prior_weights[0] * macro_summary
            + prior_weights[1] * meso_summary
            + prior_weights[2] * micro_summary
        )
        summary = self.summary_proj(
            torch.cat(
                [macro_summary, meso_summary, micro_summary],
                dim=-1,
            )
        )
        gate = self.weight_gate(
            torch.cat([horizon_core, weighted_horizon], dim=-1)
        )
        final_repr = horizon_core + gate * weighted_horizon
        logits = self.head(final_repr)
        label_scale_attention = None
        if self.label_aware_scale_enabled:
            label_scale_logits, label_scale_attention = self._label_aware_scale_logits(
                macro_repr, meso_repr, micro_repr
            )
            logits = logits + self.label_aware_scale_residual * label_scale_logits
        task_repr_summary = (
            0.5 * summary + 0.5 * weighted_summary
        )
        aux_loss, proto_out = self._semantic_proto_loss(
            batch, macro_repr, meso_repr
        )
        out = {
            "logits": logits,
            "task_repr": final_repr,
            "task_repr_summary": task_repr_summary,
            "task_repr_base": horizon_core,
            "scale_context_feat": scale_context,
            "modality_scales": modality_scales,
            "z_macro": macro_repr,
            "z_meso": meso_repr,
            "z_micro": micro_repr,
            "z_macro_text_profile": macro_repr,
            "z_meso_seq": meso_seq_repr,
            "z_meso_llm": meso_llm_repr,
            "z_micro_seq": micro_repr,
            "proto_logits_meso_seq": meso_proto_logits_seq,
            "aux_loss": aux_loss,
            "scale_mode_macro_profile": logits.new_tensor(1.0),
            "scale_mode_meso_llm_seq": logits.new_tensor(1.0),
            "scale_mode_micro_seq": logits.new_tensor(1.0),
            "label_aware_scale_enabled": logits.new_tensor(
                1.0 if self.label_aware_scale_enabled else 0.0
            ),
        }
        if label_scale_attention is not None:
            out["label_scale_attention"] = label_scale_attention
        out.update(proto_out)
        return out
