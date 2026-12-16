from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_components.heads import MultiLabelHead
from model_components.meso_encoder import MesoEncoder
from model_components.micro_encoder import MicroEncoder
from model_components.token_projector import build_projector


def _masked_soft_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    mask = mask.to(dtype=loss.dtype, device=loss.device)
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def _load_embedding_pack(cfg: Dict[str, Any], feature_meta: Dict[str, Any]) -> Dict[str, np.ndarray]:
    proto_meta = feature_meta.get("semantic_proto", {}) if isinstance(feature_meta, dict) else {}
    path = str(proto_meta.get("embedding_path", "") or "")
    if not path:
        path = str(cfg.get("model", {}).get("semantic_proto", {}).get("embedding_path", "") or "")
    if not path:
        raise ValueError(
            "ScaleMatch requires prototype embeddings. Expected feature_meta['semantic_proto']['embedding_path'] "
            "from ensure_llm_semantic_proto_cache or model.semantic_proto.embedding_path."
        )
    embedding_path = Path(path)
    if not embedding_path.is_absolute():
        embedding_path = Path(__file__).resolve().parents[1] / embedding_path
    if not embedding_path.exists():
        raise FileNotFoundError(f"ScaleMatch prototype embedding file not found: {embedding_path}")
    data = np.load(embedding_path)
    return {scale: np.asarray(data[scale], dtype=np.float32) for scale in ["macro", "meso"]}


class LLMPrototypeHead(nn.Module):
    """
    Language prototype head used by ScaleMatch.

    The prototype vectors are produced offline by Qwen3-14B prototype discovery
    and Qwen3-Embedding-0.6B encoding. They are not generated or encoded during
    model forward, so inference remains a pure neural forward pass.
    """

    def __init__(
        self,
        d_model: int,
        prototype_embeddings: np.ndarray,
        dropout: float,
        learnable_delta: bool = True,
        delta_scale: float = 0.02,
    ):
        super().__init__()
        embeddings = np.asarray(prototype_embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValueError(f"Expected non-empty [num_prototypes, emb_dim] embeddings, got {embeddings.shape}")
        self.num_prototypes = int(embeddings.shape[0])
        self.embedding_dim = int(embeddings.shape[1])
        self.proj = nn.Sequential(
            nn.Linear(int(d_model), self.embedding_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.LayerNorm(self.embedding_dim),
        )
        base = torch.from_numpy(embeddings)
        self.register_buffer("prototype_base", F.normalize(base, dim=-1), persistent=False)
        if learnable_delta:
            self.prototype_delta = nn.Parameter(torch.randn_like(base) * float(delta_scale))
        else:
            self.register_buffer("prototype_delta", torch.zeros_like(base), persistent=False)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def text_vectors(self, device: torch.device, dtype: torch.dtype, use_delta: bool = True) -> torch.Tensor:
        vectors = self.prototype_base.to(device=device, dtype=dtype)
        if use_delta:
            vectors = vectors + self.prototype_delta.to(device=device, dtype=dtype)
        return F.normalize(vectors, dim=-1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.normalize(self.proj(z), dim=-1)
        p = self.text_vectors(z.device, z.dtype, use_delta=True)
        return torch.matmul(h, p.t()) * self.logit_scale.exp().clamp(max=50.0)


class SemanticTokenCompiler(nn.Module):
    """
    Generate meso transition tokens conditioned on sequence context and
    scale-aware statistics. The generated tokens enter the meso fusion block.
    """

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
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), self.num_tokens * self.d_model),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=int(nhead),
            dropout=float(dropout),
            batch_first=True,
        )
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, context_repr: torch.Tensor, scale_context: torch.Tensor) -> torch.Tensor:
        batch_size = context_repr.size(0)
        proto = self.proto_mlp(torch.cat([context_repr, scale_context], dim=-1)).view(
            batch_size,
            self.num_tokens,
            self.d_model,
        )
        anchors = self.anchor_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        aligned, _ = self.cross_attn(anchors, proto, proto, need_weights=False)
        return self.norm(proto + aligned + anchors)


class SemanticHorizonFusionBlock(nn.Module):
    """Fuse sequence evidence and semantic transition tokens for the meso horizon."""

    def __init__(self, d_model: int, nhead: int, num_layers: int, ff_dim: int, dropout: float):
        super().__init__()
        self.cls_proj = nn.Sequential(
            nn.Linear(int(d_model), int(d_model)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.LayerNorm(int(d_model)),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(nhead),
            dim_feedforward=int(ff_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(num_layers))
        self.out_norm = nn.LayerNorm(int(d_model))
        self.summary_proj = nn.Sequential(
            nn.Linear(2 * int(d_model), int(d_model)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.LayerNorm(int(d_model)),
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
        out = self.encoder(tokens, src_key_padding_mask=~(mask > 0.5))
        out = self.out_norm(out)
        horizon_repr = out[:, 0]

        if seq_tokens.size(1) > 0:
            denom = seq_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            seq_summary = (seq_tokens * seq_mask.unsqueeze(-1)).sum(dim=1) / denom
        else:
            seq_summary = torch.zeros_like(horizon_repr)
        sem_summary = semantic_tokens.mean(dim=1)
        horizon_summary = self.summary_proj(torch.cat([seq_summary, sem_summary], dim=-1))
        return horizon_repr, horizon_summary


class SequenceHorizonFusionBlock(nn.Module):
    """Pure event-sequence fusion block for the micro horizon."""

    def __init__(self, d_model: int, nhead: int, num_layers: int, ff_dim: int, dropout: float):
        super().__init__()
        self.cls_proj = nn.Sequential(
            nn.Linear(int(d_model), int(d_model)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.LayerNorm(int(d_model)),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(nhead),
            dim_feedforward=int(ff_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(num_layers))
        self.out_norm = nn.LayerNorm(int(d_model))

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
        out = self.encoder(tokens, src_key_padding_mask=~(mask > 0.5))
        out = self.out_norm(out)
        horizon_repr = out[:, 0]

        if seq_tokens.size(1) > 0:
            denom = seq_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            seq_summary = (seq_tokens * seq_mask.unsqueeze(-1)).sum(dim=1) / denom
        else:
            seq_summary = torch.zeros_like(horizon_repr)
        return horizon_repr, seq_summary


class ScaleMatchModel(nn.Module):
    """
    Scale-matched semantic-temporal model for sparse user-event prediction.

    Clean forward path:
    - Macro: LLM text-profile prototypes + recency-aware numeric profile sketch.
      No macro event encoder, no macro token projector, no macro semantic token
      compiler is initialized.
    - Meso: temporal sequence encoder + transition semantic tokens + LLM
      transition prototype residual.
    - Micro: pure event-sequence encoder/fusion. No LLM prototype supervision and
      no semantic-token branch are used for micro.
    - Fusion: cross-horizon Transformer + ordered scale-weight residual gate.
    """

    def __init__(self, cfg: Dict[str, Any], feature_meta: Dict[str, Any]):
        super().__init__()
        model_cfg = cfg["model"]
        enc_cfg = model_cfg["encoder"]
        emb_cfg = model_cfg["embeddings"]
        tp_cfg = model_cfg["token_projector"]
        decay_cfg = model_cfg.get("decay", {})
        proto_cfg = model_cfg.get("semantic_proto", {})

        d_model = int(model_cfg["d_model"])
        dropout = float(model_cfg.get("dropout", 0.1))
        num_labels = int(cfg["features"].get("label_count", 4))
        dense_dims = feature_meta["dense_dims"]
        cards = feature_meta["cat_cardinalities"]

        self.d_model = d_model
        self.tau_macro = float(decay_cfg.get("tau_macro", 120.0))
        self.tau_meso = float(decay_cfg.get("tau_meso", 30.0))
        self.tau_micro = float(decay_cfg.get("tau_micro", 7.0))

        self.meso_encoder = MesoEncoder(
            dense_dim=dense_dims["meso_dense"],
            cat_cardinalities=cards["meso"],
            d_model=d_model,
            emb_dim=int(emb_cfg["cat_emb_dim"]),
            encoder_type=enc_cfg.get("meso_type", "transformer"),
            num_layers=int(enc_cfg["num_layers"]),
            nhead=int(enc_cfg["nhead"]),
            ff_dim=int(enc_cfg["ff_dim"]),
            dropout=dropout,
            max_len=32,
        )
        self.micro_encoder = MicroEncoder(
            trx_dense_dim=dense_dims["micro_trx_dense"],
            time_feat_dim=dense_dims["micro_time_feat"],
            trx_cat_cardinalities=cards["micro_trx"],
            geo_cat_cardinalities=cards["micro_geo"],
            d_model=d_model,
            cat_emb_dim=int(emb_cfg["cat_emb_dim"]),
            modality_emb_dim=int(emb_cfg["modality_emb_dim"]),
            time_mlp_hidden=int(emb_cfg["time_mlp_hidden"]),
            encoder_type=enc_cfg.get("micro_type", "transformer"),
            num_layers=int(enc_cfg["num_layers"]),
            nhead=int(enc_cfg["nhead"]),
            ff_dim=int(enc_cfg["ff_dim"]),
            tcn_kernel_size=int(enc_cfg.get("tcn_kernel_size", 3)),
            dropout=dropout,
        )

        proj_type = tp_cfg.get("type", "learnable_queries")
        self.meso_projector = build_projector(proj_type, int(tp_cfg["meso_tokens"]), d_model, dropout=dropout)
        self.micro_projector = build_projector(proj_type, int(tp_cfg["micro_tokens"]), d_model, dropout=dropout)

        mw_cfg = model_cfg.get("modality_weights", {})
        self.enforce_modality_order = bool(mw_cfg.get("enforce_order", True))
        init_macro = float(mw_cfg.get("macro_init", 0.7))
        init_meso = float(mw_cfg.get("meso_init", 1.0))
        init_micro = float(mw_cfg.get("micro_init", 1.3))
        if self.enforce_modality_order:
            self.scale_raw_a = nn.Parameter(torch.tensor(self._inv_softplus(init_macro)))
            self.scale_raw_b = nn.Parameter(torch.tensor(self._inv_softplus(max(1e-4, init_meso - init_macro))))
            self.scale_raw_c = nn.Parameter(torch.tensor(self._inv_softplus(max(1e-4, init_micro - init_meso))))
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
        semantic_token_cfg = model_cfg.get("semantic_tokens", {})
        sem_tokens_meso = int(semantic_token_cfg.get("meso_tokens", 2))
        sem_hidden = int(semantic_token_cfg.get("hidden_dim", d_model))
        sem_nhead = int(semantic_token_cfg.get("nhead", max(1, int(enc_cfg.get("nhead", 4)))))
        self.semantic_meso = SemanticTokenCompiler(
            d_model=d_model,
            context_dim=self.scale_context_dim,
            num_tokens=sem_tokens_meso,
            nhead=sem_nhead,
            hidden_dim=sem_hidden,
            dropout=dropout,
        )

        horizon_cfg = model_cfg.get("horizon_fusion", {})
        horizon_layers = int(horizon_cfg.get("num_layers", 1))
        horizon_ff_dim = int(horizon_cfg.get("ff_dim", int(enc_cfg.get("ff_dim", d_model * 2))))
        horizon_nhead = int(horizon_cfg.get("nhead", max(1, int(enc_cfg.get("nhead", 4)))))
        self.fuse_meso = SemanticHorizonFusionBlock(
            d_model=d_model,
            nhead=horizon_nhead,
            num_layers=horizon_layers,
            ff_dim=horizon_ff_dim,
            dropout=dropout,
        )
        self.fuse_micro = SequenceHorizonFusionBlock(
            d_model=d_model,
            nhead=horizon_nhead,
            num_layers=horizon_layers,
            ff_dim=horizon_ff_dim,
            dropout=dropout,
        )

        self.cross_horizon_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_horizon_type_emb = nn.Embedding(4, d_model)
        cross_cfg = model_cfg.get("cross_horizon", {})
        cross_layers = int(cross_cfg.get("num_layers", 2))
        cross_nhead = int(cross_cfg.get("nhead", max(1, int(enc_cfg.get("nhead", 4)))))
        cross_ff_dim = int(cross_cfg.get("ff_dim", int(enc_cfg.get("ff_dim", d_model * 2))))
        cross_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=cross_nhead,
            dim_feedforward=cross_ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.cross_horizon_encoder = nn.TransformerEncoder(cross_layer, num_layers=cross_layers)
        self.cross_horizon_norm = nn.LayerNorm(d_model)
        self.summary_proj = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        self.weight_gate = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.Sigmoid())
        head_hidden = int(model_cfg.get("head", {}).get("hidden_dim", d_model))
        self.head = MultiLabelHead(d_model=d_model, num_labels=num_labels, hidden_dim=head_hidden, dropout=dropout)

        embeddings = _load_embedding_pack(cfg, feature_meta)
        learnable_delta = bool(proto_cfg.get("learnable_text_delta", True))
        delta_scale = float(proto_cfg.get("text_delta_scale", 0.02))
        self.semantic_proto_enabled = bool(proto_cfg.get("enabled", True))
        self.semantic_proto_loss_weight = float(proto_cfg.get("loss_weight", 1.0))
        self.semantic_proto_macro_weight = float(proto_cfg.get("macro_weight", 0.05))
        self.semantic_proto_meso_weight = float(proto_cfg.get("meso_weight", 0.03))
        self.semantic_proto_text_ce_weight = float(proto_cfg.get("text_ce_weight", 0.02))
        macro_profile_cfg = model_cfg.get("macro_profile", {})
        meso_transition_cfg = model_cfg.get("meso_transition", {})
        self.macro_profile_use_text_delta = bool(macro_profile_cfg.get("use_text_delta", False))
        self.macro_profile_temperature = float(macro_profile_cfg.get("temperature", 1.0))
        self.meso_llm_residual_scale = float(meso_transition_cfg.get("llm_residual_scale", 1.0))
        self.proto_macro = LLMPrototypeHead(d_model, embeddings["macro"], dropout, learnable_delta, delta_scale)
        self.proto_meso = LLMPrototypeHead(d_model, embeddings["meso"], dropout, learnable_delta, delta_scale)
        self.macro_profile_to_model = self._make_text_to_model(self.proto_macro.embedding_dim, d_model, dropout)
        self.meso_llm_to_model = self._make_text_to_model(self.proto_meso.embedding_dim, d_model, dropout)
        self.meso_llm_gate = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.Sigmoid())

        macro_cards = cards.get("macro", []) if isinstance(cards, dict) else []
        if isinstance(macro_cards, dict):
            macro_cards = list(macro_cards.values())
        if not isinstance(macro_cards, (list, tuple)):
            macro_cards = []
        self.macro_dense_dim = int(dense_dims.get("macro_dense", 0))
        self.macro_cat_dim = int(len(macro_cards))
        self.macro_stat_dim = 9 * self.macro_dense_dim + 3 * self.macro_cat_dim + 4
        self.macro_numeric_residual_scale = float(macro_profile_cfg.get("numeric_residual_scale", 1.0))
        self.macro_numeric_to_model = nn.Sequential(
            nn.Linear(self.macro_stat_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        self.macro_profile_gate = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.Sigmoid())
        self.macro_profile_norm = nn.LayerNorm(d_model)
        if self.macro_cat_dim > 0:
            denom = torch.tensor([max(float(card) - 1.0, 1.0) for card in macro_cards], dtype=torch.float32)
        else:
            denom = torch.ones(0, dtype=torch.float32)
        self.register_buffer("macro_cat_denominator", denom, persistent=False)

    @staticmethod
    def _make_text_to_model(embedding_dim: int, d_model: int, dropout: float) -> nn.Module:
        return nn.Sequential(
            nn.Linear(int(embedding_dim), int(d_model)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.LayerNorm(int(d_model)),
        )

    @staticmethod
    def _inv_softplus(x: float) -> float:
        value = torch.tensor(float(x))
        return float(torch.log(torch.exp(value) - 1.0 + 1e-8))

    def _modality_scales(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.enforce_modality_order:
            macro = F.softplus(self.scale_raw_a)
            meso = macro + F.softplus(self.scale_raw_b)
            micro = meso + F.softplus(self.scale_raw_c)
            return macro, meso, micro
        vals = F.softplus(self.modality_weight_raw)
        return vals[0], vals[1], vals[2]

    @staticmethod
    def _safe_exp_decay(delta_t: torch.Tensor, tau: float, mask: torch.Tensor) -> torch.Tensor:
        tau = max(float(tau), 1e-6)
        return torch.exp(-delta_t.clamp(min=0.0) / tau) * mask

    @staticmethod
    def _masked_mean(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return (x * w).sum(dim=1) / (w.sum(dim=1) + eps)

    @staticmethod
    def _masked_feature_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(dtype=x.dtype)
        return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=eps)

    @staticmethod
    def _segment_mask(length: int, start_frac: float, end_frac: float, device: torch.device) -> torch.Tensor:
        idx = torch.arange(length, device=device, dtype=torch.float32)
        start = float(length) * float(start_frac)
        end = float(length) * float(end_frac)
        return ((idx >= start) & (idx < end)).float()

    def _build_scale_context_features(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        macro_mask = batch["macro_mask"]
        meso_mask = batch["meso_mask"]
        micro_mask = batch["micro_mask"]
        micro_modality = batch["micro_modality"]

        macro_amt = batch["macro_dense"][:, :, 0].abs()
        meso_amt = batch["meso_dense"][:, :, 0].abs()
        micro_amt = batch["micro_trx_dense"][:, :, 0].abs()

        macro_nonzero = (macro_amt > 0).float()
        meso_nonzero = (meso_amt > 0).float()
        micro_trx_ind = ((micro_modality > 0.5) & (micro_modality < 1.5)).float()
        micro_geo_ind = (micro_modality >= 1.5).float()

        macro_total_sum = (macro_amt * macro_mask).sum(dim=1)
        meso_total_sum = (meso_amt * meso_mask).sum(dim=1)
        micro_total_sum = (micro_amt * micro_mask).sum(dim=1)
        macro_nonzero_sum = (macro_nonzero * macro_mask).sum(dim=1)
        meso_nonzero_sum = (meso_nonzero * meso_mask).sum(dim=1)
        micro_total_count = micro_mask.sum(dim=1)
        micro_trx_count = (micro_trx_ind * micro_mask).sum(dim=1)
        micro_geo_count = (micro_geo_ind * micro_mask).sum(dim=1)
        base = torch.stack(
            [
                macro_total_sum,
                meso_total_sum,
                macro_nonzero_sum,
                meso_nonzero_sum,
                micro_total_count,
                micro_trx_count,
                micro_geo_count,
                micro_total_sum,
            ],
            dim=-1,
        )

        macro_w = self._safe_exp_decay(batch["macro_delta_t"], self.tau_macro, macro_mask)
        meso_w = self._safe_exp_decay(batch["meso_delta_t"], self.tau_meso, meso_mask)
        micro_w = self._safe_exp_decay(batch["micro_delta_t"], self.tau_micro, micro_mask)
        m_macro, m_meso, m_micro = self._modality_scales()

        macro_decay_sum = (macro_amt * macro_w).sum(dim=1)
        macro_decay_cnt = (macro_nonzero * macro_w).sum(dim=1)
        macro_decay_mean_w = self._masked_mean(macro_w, macro_mask)
        meso_decay_sum = (meso_amt * meso_w).sum(dim=1)
        meso_decay_cnt = (meso_nonzero * meso_w).sum(dim=1)
        meso_decay_mean_w = self._masked_mean(meso_w, meso_mask)
        micro_decay_total = micro_w.sum(dim=1)
        micro_decay_trx = (micro_trx_ind * micro_w).sum(dim=1)
        micro_decay_geo = (micro_geo_ind * micro_w).sum(dim=1)
        micro_decay_amt = (micro_amt * micro_w).sum(dim=1)
        micro_decay_mean_w = self._masked_mean(micro_w, micro_mask)
        aligned = torch.stack(
            [
                m_macro * macro_decay_sum,
                m_macro * macro_decay_cnt,
                m_macro * macro_decay_mean_w,
                m_meso * meso_decay_sum,
                m_meso * meso_decay_cnt,
                m_meso * meso_decay_mean_w,
                m_micro * micro_decay_total,
                m_micro * micro_decay_trx,
                m_micro * micro_decay_geo,
                m_micro * micro_decay_amt,
                m_micro * micro_decay_mean_w,
            ],
            dim=-1,
        )

        eps = 1e-6
        macro_recent_ratio = macro_decay_sum / (macro_total_sum + eps)
        meso_recent_ratio = meso_decay_sum / (meso_total_sum + eps)
        micro_recent_ratio = micro_decay_amt / (micro_total_sum + eps)
        meso_macro_gap = torch.log1p(meso_total_sum) - torch.log1p(macro_total_sum)
        micro_meso_gap = torch.log1p(micro_total_sum) - torch.log1p(meso_total_sum)
        micro_trx_ratio = micro_trx_count / (micro_total_count + eps)
        micro_geo_ratio = micro_geo_count / (micro_total_count + eps)
        macro_density = macro_nonzero_sum / (macro_mask.sum(dim=1) + eps)
        meso_density = meso_nonzero_sum / (meso_mask.sum(dim=1) + eps)
        density_shift = meso_density - macro_density
        burst_shift = micro_recent_ratio - meso_recent_ratio
        macro_dt = self._masked_mean(batch["macro_delta_t"], macro_mask)
        meso_dt = self._masked_mean(batch["meso_delta_t"], meso_mask)
        micro_dt = self._masked_mean(batch["micro_delta_t"], micro_mask)
        trend = torch.stack(
            [
                macro_recent_ratio,
                meso_recent_ratio,
                micro_recent_ratio,
                meso_macro_gap,
                micro_meso_gap,
                micro_trx_ratio,
                micro_geo_ratio,
                density_shift,
                burst_shift,
                macro_dt,
                meso_dt,
                micro_dt,
            ],
            dim=-1,
        )
        trend = torch.tanh(trend)
        return torch.cat([torch.log1p(base.clamp(min=0.0)), torch.log1p(aligned.clamp(min=0.0)), trend], dim=-1)

    def _macro_dense_sketch(self, batch: Dict[str, torch.Tensor], dtype: torch.dtype) -> List[torch.Tensor]:
        dense = batch["macro_dense"].to(dtype=dtype)
        mask = batch["macro_mask"].to(device=dense.device, dtype=dtype)
        abs_dense = dense.abs()
        mean_abs = self._masked_feature_mean(abs_dense, mask)
        second_abs = self._masked_feature_mean(abs_dense * abs_dense, mask)
        std_abs = (second_abs - mean_abs * mean_abs).clamp(min=0.0).sqrt()
        max_abs = abs_dense.masked_fill(mask.unsqueeze(-1) <= 0.5, 0.0).amax(dim=1)
        recency_weight = self._safe_exp_decay(batch["macro_delta_t"].to(device=dense.device, dtype=dtype), self.tau_macro, mask)
        recent_mean = self._masked_feature_mean(abs_dense, recency_weight)

        seq_len = int(dense.size(1))
        old_mask = mask * self._segment_mask(seq_len, 0.0, 1.0 / 3.0, dense.device).view(1, seq_len)
        mid_mask = mask * self._segment_mask(seq_len, 1.0 / 3.0, 2.0 / 3.0, dense.device).view(1, seq_len)
        new_mask = mask * self._segment_mask(seq_len, 2.0 / 3.0, 1.0, dense.device).view(1, seq_len)
        old_mean = self._masked_feature_mean(abs_dense, old_mask)
        mid_mean = self._masked_feature_mean(abs_dense, mid_mask)
        new_mean = self._masked_feature_mean(abs_dense, new_mask)

        mean_l = torch.log1p(mean_abs.clamp(min=0.0))
        std_l = torch.log1p(std_abs.clamp(min=0.0))
        max_l = torch.log1p(max_abs.clamp(min=0.0))
        recent_l = torch.log1p(recent_mean.clamp(min=0.0))
        old_l = torch.log1p(old_mean.clamp(min=0.0))
        mid_l = torch.log1p(mid_mean.clamp(min=0.0))
        new_l = torch.log1p(new_mean.clamp(min=0.0))
        return [
            mean_l,
            std_l,
            max_l,
            recent_l,
            old_l,
            mid_l,
            new_l,
            torch.tanh(new_l - old_l),
            torch.tanh(recent_l - mean_l),
        ]

    def _macro_cat_sketch(self, batch: Dict[str, torch.Tensor], dtype: torch.dtype) -> List[torch.Tensor]:
        if self.macro_cat_dim <= 0 or "macro_cat" not in batch:
            return []
        cat = batch["macro_cat"].to(device=self.macro_cat_denominator.device)
        if cat.size(-1) != self.macro_cat_dim:
            cat = cat[:, :, : self.macro_cat_dim]
        mask = batch["macro_mask"].to(device=cat.device, dtype=dtype)
        cat_float = cat.to(dtype=dtype)
        denom = self.macro_cat_denominator.to(device=cat.device, dtype=dtype).view(1, 1, -1)
        valid_count = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        nonzero_ratio = ((cat_float > 0).to(dtype=dtype) * mask.unsqueeze(-1)).sum(dim=1) / valid_count
        id_mean = ((cat_float.clamp(min=0.0) / denom).clamp(0.0, 1.0) * mask.unsqueeze(-1)).sum(dim=1) / valid_count
        if cat.size(1) > 1:
            pair_mask = (mask[:, 1:] * mask[:, :-1]).unsqueeze(-1)
            switch = (cat[:, 1:] != cat[:, :-1]).to(dtype=dtype)
            switch_rate = (switch * pair_mask).sum(dim=1) / pair_mask.sum(dim=1).clamp(min=1.0)
        else:
            switch_rate = torch.zeros_like(nonzero_ratio)
        return [nonzero_ratio.clamp(0.0, 1.0), switch_rate.clamp(0.0, 1.0), id_mean]

    def _macro_global_sketch(self, batch: Dict[str, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
        mask = batch["macro_mask"].to(dtype=dtype)
        batch_size, seq_len = mask.shape
        valid_count = mask.sum(dim=1)
        valid_ratio = valid_count / max(float(seq_len), 1.0)
        dense = batch["macro_dense"].to(dtype=dtype)
        if dense.size(-1) > 0:
            amount_density = ((dense[:, :, 0].abs() > 0).to(dtype=dtype) * mask).sum(dim=1) / valid_count.clamp(min=1.0)
        else:
            amount_density = torch.zeros(batch_size, device=mask.device, dtype=dtype)
        delta_t = batch["macro_delta_t"].to(device=mask.device, dtype=dtype)
        mean_delta = self._masked_mean(delta_t, mask)
        delta_scaled = torch.tanh(mean_delta / max(float(self.tau_macro), 1.0))
        recency_weight = self._safe_exp_decay(delta_t, self.tau_macro, mask)
        recency_mean = self._masked_mean(recency_weight, mask)
        return torch.stack(
            [
                valid_ratio.clamp(0.0, 1.0),
                amount_density.clamp(0.0, 1.0),
                delta_scaled,
                recency_mean.clamp(0.0, 1.0),
            ],
            dim=-1,
        )

    def _macro_numeric_sketch(self, batch: Dict[str, torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        if self.macro_dense_dim > 0:
            parts.extend(self._macro_dense_sketch(batch, reference.dtype))
        parts.extend(self._macro_cat_sketch(batch, reference.dtype))
        parts.append(self._macro_global_sketch(batch, reference.dtype))
        sketch = torch.cat(parts, dim=-1)
        if sketch.size(-1) != self.macro_stat_dim:
            raise RuntimeError(f"macro sketch dim mismatch: got {sketch.size(-1)}, expected {self.macro_stat_dim}")
        return sketch.to(device=reference.device, dtype=reference.dtype)

    def _macro_profile_weights(self, batch: Dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if "macro_proto_soft" not in batch or "macro_proto_mask" not in batch:
            num_proto = int(self.proto_macro.num_prototypes)
            return torch.full((1, num_proto), 1.0 / float(num_proto), device=device, dtype=dtype)
        soft = batch["macro_proto_soft"].to(device=device, dtype=dtype)
        mask = batch["macro_proto_mask"].to(device=device, dtype=dtype)
        weights = soft.clamp(min=0.0) * mask
        if self.macro_profile_temperature > 0 and abs(self.macro_profile_temperature - 1.0) > 1e-6:
            weights = weights.pow(1.0 / self.macro_profile_temperature) * mask
        denom = weights.sum(dim=-1, keepdim=True)
        fallback = mask / mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return torch.where(denom > 1e-6, weights / denom.clamp(min=1e-6), fallback)

    def _macro_profile_repr(self, batch: Dict[str, torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
        text_vectors = self.proto_macro.text_vectors(
            reference.device,
            reference.dtype,
            use_delta=self.macro_profile_use_text_delta,
        )
        weights = self._macro_profile_weights(batch, reference.device, reference.dtype)
        if weights.shape[0] == 1 and reference.shape[0] != 1:
            weights = weights.expand(reference.shape[0], -1)
        text_repr = self.macro_profile_to_model(torch.matmul(weights, text_vectors))
        numeric_repr = self.macro_numeric_to_model(self._macro_numeric_sketch(batch, reference))
        gate = self.macro_profile_gate(torch.cat([text_repr, numeric_repr], dim=-1))
        return self.macro_profile_norm(text_repr + self.macro_numeric_residual_scale * gate * numeric_repr)

    def _meso_llm_repr(self, logits: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(logits, dim=-1)
        prototypes = self.proto_meso.text_vectors(logits.device, logits.dtype, use_delta=True)
        return self.meso_llm_to_model(torch.matmul(weights, prototypes))

    def _meso_route(self, seq_repr: torch.Tensor, llm_repr: torch.Tensor) -> torch.Tensor:
        gate = self.meso_llm_gate(torch.cat([seq_repr, llm_repr], dim=-1))
        return seq_repr + self.meso_llm_residual_scale * gate * llm_repr

    def _cross_horizon_fuse(self, macro_repr: torch.Tensor, meso_repr: torch.Tensor, micro_repr: torch.Tensor) -> torch.Tensor:
        batch_size = macro_repr.size(0)
        stacked = torch.stack([macro_repr, meso_repr, micro_repr], dim=1)
        root = self.cross_horizon_token.expand(batch_size, -1, -1)
        tokens = torch.cat([root, stacked], dim=1)
        token_types = torch.tensor([0, 1, 2, 3], device=tokens.device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        out = self.cross_horizon_encoder(tokens + self.cross_horizon_type_emb(token_types))
        return self.cross_horizon_norm(out)[:, 0]

    @staticmethod
    def _soft_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = (target * mask).sum(dim=-1) > 1e-6
        if valid.sum() == 0:
            return logits.new_tensor(0.0)
        target = target[valid] * mask[valid]
        target = target / target.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return -(target * F.log_softmax(logits[valid], dim=-1)).sum(dim=-1).mean()

    def _weighted_proto_loss(self, macro_loss: torch.Tensor, meso_loss: torch.Tensor) -> torch.Tensor:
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
        if not self.semantic_proto_enabled:
            return zero, {}
        required = ["macro_proto_soft", "meso_proto_soft", "macro_proto_mask", "meso_proto_mask"]
        if any(key not in batch for key in required):
            return zero, {}

        macro_logits = self.proto_macro(macro_repr)
        meso_logits = self.proto_meso(meso_repr)
        macro_loss = _masked_soft_bce(macro_logits, batch["macro_proto_soft"], batch["macro_proto_mask"])
        meso_loss = _masked_soft_bce(meso_logits, batch["meso_proto_soft"], batch["meso_proto_mask"])

        aux = self._weighted_proto_loss(macro_loss, meso_loss)
        text_ce = zero
        if self.semantic_proto_text_ce_weight > 0:
            text_ce = 0.5 * (
                self._soft_ce(macro_logits, batch["macro_proto_soft"], batch["macro_proto_mask"])
                + self._soft_ce(meso_logits, batch["meso_proto_soft"], batch["meso_proto_mask"])
            )
            aux = aux + self.semantic_proto_text_ce_weight * text_ce

        out = {
            "proto_logits_macro": macro_logits,
            "proto_logits_meso": meso_logits,
            "proto_loss_macro": macro_loss.detach(),
            "proto_loss_meso": meso_loss.detach(),
            "proto_loss_text_ce": text_ce.detach(),
        }
        return aux, out

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        meso_seq, meso_pool = self.meso_encoder(batch["meso_dense"], batch["meso_cat"], batch["meso_mask"])
        micro_seq, micro_pool = self.micro_encoder(
            batch["micro_trx_dense"],
            batch["micro_trx_cat"],
            batch["micro_geo_cat"],
            batch["micro_time_feat"],
            batch["micro_modality"],
            batch["micro_mask"],
            batch["micro_delta_t"],
        )
        meso_tokens, meso_tmask = self.meso_projector(
            meso_seq,
            batch["meso_mask"],
            batch["meso_delta_t"],
            tau=self.tau_meso,
            window_bias=0.0,
        )
        micro_tokens, micro_tmask = self.micro_projector(
            micro_seq,
            batch["micro_mask"],
            batch["micro_delta_t"],
            tau=self.tau_micro,
            window_bias=0.0,
        )

        m_macro, m_meso, m_micro = self._modality_scales()
        modality_scales = torch.stack([m_macro, m_meso, m_micro], dim=0)
        meso_tokens = meso_tokens * m_meso
        micro_tokens = micro_tokens * m_micro
        meso_pool = meso_pool * m_meso
        micro_pool = micro_pool * m_micro

        scale_context = self._build_scale_context_features(batch)
        macro_repr = self._macro_profile_repr(batch, meso_pool) * m_macro
        macro_summary = macro_repr

        meso_sem = self.semantic_meso(meso_pool, scale_context)
        meso_seq_repr, meso_summary = self.fuse_meso(meso_tokens, meso_tmask, meso_sem, meso_pool)
        meso_proto_logits_seq = self.proto_meso(meso_seq_repr)
        meso_llm_repr = self._meso_llm_repr(meso_proto_logits_seq)
        meso_repr = self._meso_route(meso_seq_repr, meso_llm_repr)

        micro_repr, micro_summary = self.fuse_micro(micro_tokens, micro_tmask, micro_pool)
        horizon_core = self._cross_horizon_fuse(macro_repr, meso_repr, micro_repr)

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
        summary = self.summary_proj(torch.cat([macro_summary, meso_summary, micro_summary], dim=-1))
        gate_w = self.weight_gate(torch.cat([horizon_core, weighted_horizon], dim=-1))
        final_repr = horizon_core + gate_w * weighted_horizon
        logits = self.head(final_repr)

        task_repr_summary = 0.5 * summary + 0.5 * weighted_summary
        aux_loss, proto_out = self._semantic_proto_loss(batch, macro_repr, meso_repr)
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
        }
        out.update(proto_out)
        return out
