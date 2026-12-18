from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class AsymmetricLoss(nn.Module):
    """Asymmetric loss for extremely sparse multi-label targets."""

    def __init__(
        self,
        gamma_positive: float = 0.0,
        gamma_negative: float = 4.0,
        negative_clip: float = 0.05,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.gamma_positive = float(gamma_positive)
        self.gamma_negative = float(gamma_negative)
        self.negative_clip = float(negative_clip)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        positive_prob = torch.sigmoid(logits)
        negative_prob = 1.0 - positive_prob
        if self.negative_clip > 0:
            negative_prob = (negative_prob + self.negative_clip).clamp(max=1.0)

        loss = targets * torch.log(positive_prob.clamp(min=self.eps))
        loss = loss + (1.0 - targets) * torch.log(negative_prob.clamp(min=self.eps))

        if self.gamma_positive > 0 or self.gamma_negative > 0:
            pt = positive_prob * targets + negative_prob * (1.0 - targets)
            gamma = self.gamma_positive * targets + self.gamma_negative * (1.0 - targets)
            loss = loss * torch.pow(1.0 - pt, gamma)
        return -loss.mean()


def compute_pos_weight(
    positive_counts: torch.Tensor,
    num_users: int,
    *,
    use_sqrt: bool,
    max_value: float,
) -> torch.Tensor:
    positive = positive_counts.float().clamp(min=1.0)
    negative = float(num_users) - positive
    weight = negative.clamp(min=0.0) / positive
    if use_sqrt:
        weight = torch.sqrt(weight)
    if max_value > 0:
        weight = weight.clamp(max=float(max_value))
    return weight


def build_loss(
    cfg: dict,
    positive_counts: Optional[torch.Tensor] = None,
    num_users: int | None = None,
) -> nn.Module:
    loss_cfg = cfg["training"]["loss"]
    loss_type = str(loss_cfg.get("type", "asymmetric")).lower()
    if loss_type == "asymmetric":
        return AsymmetricLoss(
            gamma_positive=loss_cfg.get("gamma_positive", 0.0),
            gamma_negative=loss_cfg.get("gamma_negative", 4.0),
            negative_clip=loss_cfg.get("negative_clip", 0.05),
        )
    if loss_type in {"bce", "bce_pos_weight"}:
        pos_weight = None
        if loss_type == "bce_pos_weight":
            if positive_counts is None or num_users is None:
                raise ValueError("bce_pos_weight requires positive_counts and num_users")
            pos_weight = compute_pos_weight(
                positive_counts,
                int(num_users),
                use_sqrt=bool(loss_cfg.get("use_sqrt_pos_weight", True)),
                max_value=float(loss_cfg.get("pos_weight_max", 20.0)),
            )
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    raise ValueError(f"Unsupported training.loss.type: {loss_type}")
