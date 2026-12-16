from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiLabelFocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else torch.tensor([]), persistent=False)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=self.pos_weight if self.pos_weight.numel() > 0 else None,
        )
        p = torch.sigmoid(logits)
        pt = p * targets + (1.0 - p) * (1.0 - targets)
        loss = ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


def build_loss(cfg: Dict, pos_weight: Optional[torch.Tensor] = None) -> nn.Module:
    imb_cfg = cfg["training"]["class_imbalance"]
    use_focal = bool(imb_cfg.get("use_focal_loss", False))

    if use_focal:
        return MultiLabelFocalLoss(gamma=float(imb_cfg.get("focal_gamma", 2.0)), pos_weight=pos_weight)

    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def compute_pos_weight(labels: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # labels: [N, C]
    pos = labels.sum(dim=0)
    neg = labels.shape[0] - pos
    return (neg + eps) / (pos + eps)
