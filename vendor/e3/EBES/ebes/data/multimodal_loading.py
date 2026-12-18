from dataclasses import dataclass, fields

import numpy as np
import torch

from ..types import Batch


@dataclass(kw_only=True)
class MultiModalBatch:
    trx: Batch
    geo: Batch
    dialog_embeddings: torch.Tensor
    dialog_time: torch.Tensor
    dialog_lengths: torch.Tensor
    geo_present: torch.Tensor
    dialog_present: torch.Tensor
    index: np.ndarray
    target: torch.Tensor | None = None

    def __len__(self) -> int:
        return len(self.trx)

    def to(self, device: str):
        self.trx.to(device)
        self.geo.to(device)
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, torch.Tensor):
                setattr(self, field.name, value.to(device))
        return self

    def pop_target(self) -> torch.Tensor | None:
        target = self.target
        self.target = None
        return target
