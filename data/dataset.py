from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info


class MBDDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


class TransformedFeatureIterableDataset(IterableDataset):
    """Transform raw feature dictionaries lazily for evaluation and inference."""

    def __init__(self, raw_samples: List[Dict[str, Any]], preprocessor):
        super().__init__()
        self.raw_samples = raw_samples
        self.preprocessor = preprocessor

    def __iter__(self):
        worker = get_worker_info()
        if worker is None:
            start, step = 0, 1
        else:
            start, step = worker.id, worker.num_workers
        for index in range(start, len(self.raw_samples), step):
            yield self.preprocessor.transform_sample(self.raw_samples[index])


def _decode_json_field(value: Any, default: Any):
    if value is None:
        return default
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return default
    return value


class CachedFeatureIterableDataset(IterableDataset):
    """
    Stream cached raw samples from parquet batches and apply preprocessor on-the-fly.
    This avoids materializing the entire transformed fold in RAM.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        preprocessor,
        sample_count: int,
        shuffle_files: bool = False,
    ):
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.preprocessor = preprocessor
        self.sample_count = int(sample_count)
        self.shuffle_files = bool(shuffle_files)
        self.batch_files = sorted(self.cache_dir.glob("batch_*.parquet"))
        if not self.batch_files:
            raise FileNotFoundError(f"No cached parquet batches found under: {self.cache_dir}")

    def __len__(self) -> int:
        return self.sample_count

    def _iter_rows(self, files: Iterable[Path]):
        transform_with_context = getattr(self.preprocessor, "transform_sample_with_context", None)
        for batch_file in files:
            df = pd.read_parquet(batch_file)
            for row_idx, (_, row) in enumerate(df.iterrows()):
                raw = {
                    "client_id": row.get("client_id", ""),
                    "reporting_date": row.get("reporting_date", ""),
                    "label": _decode_json_field(row.get("label"), []),
                    "macro_tokens": _decode_json_field(row.get("macro_tokens"), []),
                    "meso_tokens": _decode_json_field(row.get("meso_tokens"), []),
                    "micro_events": _decode_json_field(row.get("micro_events"), []),
                }
                if callable(transform_with_context):
                    yield transform_with_context(raw, batch_file=batch_file, row_idx=row_idx)
                else:
                    yield raw

    def __iter__(self):
        worker = get_worker_info()
        files = self.batch_files

        if worker is not None:
            files = [f for i, f in enumerate(files) if i % worker.num_workers == worker.id]
        else:
            files = list(files)

        if self.shuffle_files and len(files) > 1:
            seed = int(torch.initial_seed() % (2**32))
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(files))
            files = [files[i] for i in order]

        for raw in self._iter_rows(files):
            if isinstance(raw, dict) and "macro_dense" in raw:
                yield raw
            else:
                yield self.preprocessor.transform_sample(raw)


def _pad_2d(arrays: Sequence[np.ndarray], pad_value: float = 0.0, dtype=np.float32) -> Tuple[np.ndarray, np.ndarray]:
    if len(arrays) == 0:
        return np.zeros((0, 0, 0), dtype=dtype), np.zeros((0, 0), dtype=np.float32)

    max_len = max(a.shape[0] for a in arrays)
    feat_dim = arrays[0].shape[1] if arrays[0].ndim == 2 and arrays[0].shape[0] > 0 else (
        arrays[0].shape[1] if arrays[0].ndim == 2 else 0
    )
    out = np.full((len(arrays), max_len, feat_dim), pad_value, dtype=dtype)
    mask = np.zeros((len(arrays), max_len), dtype=np.float32)

    for i, a in enumerate(arrays):
        if a.ndim != 2:
            raise ValueError("Expected 2D array for padding")
        L = a.shape[0]
        if L == 0:
            continue
        out[i, :L, : a.shape[1]] = a.astype(dtype)
        mask[i, :L] = 1.0

    return out, mask


def _pad_1d(arrays: Sequence[np.ndarray], pad_value: float = 0.0, dtype=np.float32) -> Tuple[np.ndarray, np.ndarray]:
    if len(arrays) == 0:
        return np.zeros((0, 0), dtype=dtype), np.zeros((0, 0), dtype=np.float32)

    max_len = max(a.shape[0] for a in arrays)
    out = np.full((len(arrays), max_len), pad_value, dtype=dtype)
    mask = np.zeros((len(arrays), max_len), dtype=np.float32)

    for i, a in enumerate(arrays):
        L = a.shape[0]
        if L == 0:
            continue
        out[i, :L] = a.astype(dtype)
        mask[i, :L] = 1.0

    return out, mask


def mbd_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    macro_dense, _ = _pad_2d([x["macro_dense"] for x in batch], pad_value=0.0, dtype=np.float32)
    macro_cat, _ = _pad_2d([x["macro_cat"] for x in batch], pad_value=0, dtype=np.int64)
    macro_mask, _ = _pad_1d([x["macro_mask"] for x in batch], pad_value=0.0, dtype=np.float32)
    macro_delta_t, _ = _pad_1d([x["macro_delta_t"] for x in batch], pad_value=0.0, dtype=np.float32)

    meso_dense, _ = _pad_2d([x["meso_dense"] for x in batch], pad_value=0.0, dtype=np.float32)
    meso_cat, _ = _pad_2d([x["meso_cat"] for x in batch], pad_value=0, dtype=np.int64)
    meso_mask, _ = _pad_1d([x["meso_mask"] for x in batch], pad_value=0.0, dtype=np.float32)
    meso_delta_t, _ = _pad_1d([x["meso_delta_t"] for x in batch], pad_value=0.0, dtype=np.float32)

    micro_trx_dense, _ = _pad_2d([x["micro_trx_dense"] for x in batch], pad_value=0.0, dtype=np.float32)
    micro_trx_cat, _ = _pad_2d([x["micro_trx_cat"] for x in batch], pad_value=0, dtype=np.int64)
    micro_geo_cat, _ = _pad_2d([x["micro_geo_cat"] for x in batch], pad_value=0, dtype=np.int64)
    micro_time_feat, _ = _pad_2d([x["micro_time_feat"] for x in batch], pad_value=0.0, dtype=np.float32)
    micro_modality, _ = _pad_1d([x["micro_modality"] for x in batch], pad_value=0.0, dtype=np.float32)
    micro_mask, _ = _pad_1d([x["micro_mask"] for x in batch], pad_value=0.0, dtype=np.float32)
    micro_delta_t, _ = _pad_1d([x["micro_delta_t"] for x in batch], pad_value=0.0, dtype=np.float32)

    labels = np.stack([x["label"] for x in batch], axis=0).astype(np.float32)

    out = {
        "macro_dense": torch.from_numpy(macro_dense),
        "macro_cat": torch.from_numpy(macro_cat),
        "macro_mask": torch.from_numpy(macro_mask),
        "macro_delta_t": torch.from_numpy(macro_delta_t),
        "meso_dense": torch.from_numpy(meso_dense),
        "meso_cat": torch.from_numpy(meso_cat),
        "meso_mask": torch.from_numpy(meso_mask),
        "meso_delta_t": torch.from_numpy(meso_delta_t),
        "micro_trx_dense": torch.from_numpy(micro_trx_dense),
        "micro_trx_cat": torch.from_numpy(micro_trx_cat),
        "micro_geo_cat": torch.from_numpy(micro_geo_cat),
        "micro_time_feat": torch.from_numpy(micro_time_feat),
        "micro_modality": torch.from_numpy(micro_modality),
        "micro_mask": torch.from_numpy(micro_mask),
        "micro_delta_t": torch.from_numpy(micro_delta_t),
        "label": torch.from_numpy(labels),
        "client_id": [x["client_id"] for x in batch],
        "reporting_date": [x["reporting_date"] for x in batch],
    }

    # ScaleMatch attaches macro/meso semantic prototype sidecar labels.
    optional_float_keys = [
        "macro_proto_soft",
        "meso_proto_soft",
        "macro_proto_mask",
        "meso_proto_mask",
    ]
    for key in optional_float_keys:
        if key in batch[0]:
            out[key] = torch.from_numpy(np.stack([x[key] for x in batch], axis=0).astype(np.float32))

    return out
