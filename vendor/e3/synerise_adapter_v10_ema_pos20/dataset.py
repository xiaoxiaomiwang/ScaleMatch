from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

from .targets import SparseMultiLabelTargets


class SyneriseScaleDataset(Dataset):
    """Memory-mapped ScaleMatch inputs; raw Synerise files are never opened here."""

    def __init__(
        self,
        cache_root: str | Path,
        task_name: str,
        split: str,
        indices: np.ndarray | None = None,
        prototype_root: str | Path | None = None,
    ):
        self.root = Path(cache_root)
        with open(self.root / "manifest.json", "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.clients = np.load(self.root / "clients.npy", mmap_mode="r")
        self.indices = (
            np.arange(len(self.clients), dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        self.targets = SparseMultiLabelTargets(
            self.root / "labels" / f"{task_name}_{split}.npz"
        )
        if self.targets.num_users != len(self.clients):
            raise ValueError("Feature and target user counts do not match")

        scales = self.root / "scales"
        self.macro_dense = np.load(scales / "macro_base_dense.npy", mmap_mode="r")
        self.macro_cat = np.load(scales / "macro_cat.npy", mmap_mode="r")
        self.macro_semantic = np.load(scales / "macro_semantic.npy", mmap_mode="r")
        self.macro_semantic_mask = np.load(
            scales / "macro_semantic_mask.npy", mmap_mode="r"
        )

        self.meso_dense = np.load(scales / "meso_dense.npy", mmap_mode="r")
        self.meso_cat = np.load(scales / "meso_cat.npy", mmap_mode="r")
        self.meso_semantic = np.load(scales / "meso_semantic.npy", mmap_mode="r")
        self.meso_semantic_mask = np.load(
            scales / "meso_semantic_mask.npy", mmap_mode="r"
        )

        self.micro_offsets = np.load(scales / "micro_offsets.npy", mmap_mode="r")
        self.micro_arrays = {
            "event_type": np.load(scales / "micro_event_type.npy", mmap_mode="r"),
            "entity_hash": np.load(scales / "micro_entity_hash.npy", mmap_mode="r"),
            "category": np.load(scales / "micro_category.npy", mmap_mode="r"),
            "price": np.load(scales / "micro_price.npy", mmap_mode="r"),
            "semantic": np.load(scales / "micro_semantic.npy", mmap_mode="r"),
            "semantic_mask": np.load(scales / "micro_semantic_mask.npy", mmap_mode="r"),
            "delta_hours": np.load(scales / "micro_delta_hours.npy", mmap_mode="r"),
            "hour": np.load(scales / "micro_hour.npy", mmap_mode="r"),
            "day_of_week": np.load(scales / "micro_day_of_week.npy", mmap_mode="r"),
        }
        proto_root = (
            Path(prototype_root)
            if prototype_root is not None
            else self.root / "semantic_prototypes"
        )
        prototype_files = {
            "macro_proto_soft": proto_root / "macro_soft.npy",
            "meso_proto_soft": proto_root / "meso_soft.npy",
            "macro_proto_mask": proto_root / "macro_mask.npy",
            "meso_proto_mask": proto_root / "meso_mask.npy",
        }
        existing = {key: path.exists() for key, path in prototype_files.items()}
        if any(existing.values()) and not all(existing.values()):
            missing = [str(prototype_files[key]) for key, present in existing.items() if not present]
            raise FileNotFoundError(f"Incomplete semantic prototype sidecar; missing {missing}")
        self.semantic_prototypes = (
            {
                key: np.load(path, mmap_mode="r")
                for key, path in prototype_files.items()
            }
            if all(existing.values())
            else None
        )
        if self.semantic_prototypes is not None:
            for key, values in self.semantic_prototypes.items():
                if values.shape[0] != len(self.clients):
                    raise ValueError(f"Semantic prototype user count mismatch: {key}")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, np.ndarray | int]:
        user_idx = int(self.indices[item])
        start = int(self.micro_offsets[user_idx])
        end = int(self.micro_offsets[user_idx + 1])
        sample = {
            "user_idx": user_idx,
            "client_id": int(self.clients[user_idx]),
            "macro_dense": np.asarray(self.macro_dense[user_idx], dtype=np.float32),
            "macro_cat": np.asarray(self.macro_cat[user_idx], dtype=np.int64),
            "macro_semantic": np.asarray(self.macro_semantic[user_idx], dtype=np.int64),
            "macro_semantic_mask": np.asarray(
                self.macro_semantic_mask[user_idx], dtype=np.float32
            ),
            "meso_dense": np.asarray(self.meso_dense[user_idx], dtype=np.float32),
            "meso_cat": np.asarray(self.meso_cat[user_idx], dtype=np.int64),
            "meso_semantic": np.asarray(self.meso_semantic[user_idx], dtype=np.int64),
            "meso_semantic_mask": np.asarray(
                self.meso_semantic_mask[user_idx], dtype=np.float32
            ),
            "micro": {
                key: np.asarray(values[start:end]) for key, values in self.micro_arrays.items()
            },
            "label": self.targets.dense_row(user_idx),
        }
        if self.semantic_prototypes is not None:
            sample.update(
                {
                    key: np.asarray(values[user_idx], dtype=np.float32)
                    for key, values in self.semantic_prototypes.items()
                }
            )
        return sample


def synerise_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor | List[int]]:
    batch_size = len(batch)
    lengths = [len(sample["micro"]["event_type"]) for sample in batch]
    max_len = max(1, max(lengths, default=0))
    semantic_length = int(batch[0]["macro_semantic"].shape[-1])

    micro = {
        "event_type": np.zeros((batch_size, max_len), dtype=np.int64),
        "entity_hash": np.zeros((batch_size, max_len), dtype=np.int64),
        "category": np.zeros((batch_size, max_len), dtype=np.int64),
        "price": np.zeros((batch_size, max_len), dtype=np.int64),
        "semantic": np.zeros((batch_size, max_len, semantic_length), dtype=np.int64),
        "semantic_mask": np.zeros((batch_size, max_len), dtype=np.float32),
        "delta_hours": np.zeros((batch_size, max_len), dtype=np.float32),
        "hour": np.zeros((batch_size, max_len), dtype=np.int64),
        "day_of_week": np.zeros((batch_size, max_len), dtype=np.int64),
        "mask": np.zeros((batch_size, max_len), dtype=np.float32),
    }
    for row_idx, sample in enumerate(batch):
        length = lengths[row_idx]
        if length == 0:
            continue
        for key in (
            "event_type",
            "entity_hash",
            "category",
            "price",
            "semantic",
            "semantic_mask",
            "delta_hours",
            "hour",
            "day_of_week",
        ):
            micro[key][row_idx, :length] = sample["micro"][key]
        micro["mask"][row_idx, :length] = 1.0

    out: Dict[str, torch.Tensor | List[int]] = {
        "user_idx": torch.as_tensor([x["user_idx"] for x in batch], dtype=torch.long),
        "client_id": [int(x["client_id"]) for x in batch],
        "macro_dense": torch.from_numpy(np.stack([x["macro_dense"] for x in batch])),
        "macro_cat": torch.from_numpy(np.stack([x["macro_cat"] for x in batch])),
        "macro_semantic": torch.from_numpy(
            np.stack([x["macro_semantic"] for x in batch])
        ),
        "macro_semantic_mask": torch.from_numpy(
            np.stack([x["macro_semantic_mask"] for x in batch])
        ),
        "meso_dense": torch.from_numpy(np.stack([x["meso_dense"] for x in batch])),
        "meso_cat": torch.from_numpy(np.stack([x["meso_cat"] for x in batch])),
        "meso_semantic": torch.from_numpy(
            np.stack([x["meso_semantic"] for x in batch])
        ),
        "meso_semantic_mask": torch.from_numpy(
            np.stack([x["meso_semantic_mask"] for x in batch])
        ),
        "label": torch.from_numpy(np.stack([x["label"] for x in batch])),
    }
    for key, value in micro.items():
        out[f"micro_{key}"] = torch.from_numpy(value)
    for key in (
        "macro_proto_soft",
        "meso_proto_soft",
        "macro_proto_mask",
        "meso_proto_mask",
    ):
        if key in batch[0]:
            out[key] = torch.from_numpy(
                np.stack([sample[key] for sample in batch]).astype(np.float32)
            )
    return out
