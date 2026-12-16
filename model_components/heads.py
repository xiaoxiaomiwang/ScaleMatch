from __future__ import annotations

import torch.nn as nn


class MultiLabelHead(nn.Module):
    def __init__(self, d_model: int, num_labels: int = 4, hidden_dim: int = 0, dropout: float = 0.1):
        super().__init__()
        if hidden_dim and hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_labels),
            )
        else:
            self.net = nn.Linear(d_model, num_labels)

    def forward(self, x):
        return self.net(x)
