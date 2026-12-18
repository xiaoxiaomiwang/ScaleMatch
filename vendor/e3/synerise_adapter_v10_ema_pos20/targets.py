from __future__ import annotations

from pathlib import Path
import numpy as np


class SparseMultiLabelTargets:
    """CSR-like target storage without requiring scipy at training time."""

    def __init__(self, path: str | Path):
        data = np.load(path, allow_pickle=False)
        self.indptr = data["indptr"].astype(np.int64, copy=False)
        self.indices = data["indices"].astype(np.int32, copy=False)
        self.candidate_values = data["candidate_values"]
        self.num_users = int(data["num_users"])
        self.num_labels = int(data["num_labels"])

    def dense_row(self, user_idx: int) -> np.ndarray:
        out = np.zeros(self.num_labels, dtype=np.float32)
        start, end = self.indptr[user_idx : user_idx + 2]
        out[self.indices[start:end]] = 1.0
        return out

    def positive_counts(self) -> np.ndarray:
        return np.bincount(self.indices, minlength=self.num_labels).astype(np.int64)
