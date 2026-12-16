from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from data.llm_semantic_prototypes import apply_llm_prototypes
from data.preprocess import FoldPreprocessor
from data.semantic_prototypes import extract_proto_stats
from data.semantic_sidecar_paths import (
    semantic_sidecar_root,
    semantic_sidecar_shard_path_for_batch,
    source_name_from_cfg,
)


class SemanticFoldPreprocessor(FoldPreprocessor):
    """
    Attach semantic prototype sidecar labels to T-aligned feature batches.

    ScaleMatch consumes macro and meso prototype labels. Micro remains a pure
    event-sequence branch and therefore has no prototype sidecar fields.
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        self._proto_shard_key = None
        self._proto_shard = None
        self._runtime_proto_key = None
        self._runtime_proto = None
        self._fold_id = int(cfg.get("_active_fold_id", -1))

    @classmethod
    def from_existing(
        cls,
        existing: FoldPreprocessor,
        cfg: Dict[str, Any],
        fold_id: int,
    ) -> "SemanticFoldPreprocessor":
        obj = cls(cfg)
        obj.__dict__.update(existing.__dict__)
        obj.cfg = cfg
        obj._proto_shard_key = None
        obj._proto_shard = None
        obj._runtime_proto_key = None
        obj._runtime_proto = None
        obj._fold_id = int(fold_id)
        return obj

    def set_fold_id(self, fold_id: int) -> None:
        self._fold_id = int(fold_id)
        self._proto_shard_key = None
        self._proto_shard = None
        self._runtime_proto_key = None
        self._runtime_proto = None

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_proto_shard_key"] = None
        state["_proto_shard"] = None
        state["_runtime_proto_key"] = None
        state["_runtime_proto"] = None
        return state

    @staticmethod
    def _decode_array(value: Any, dtype=np.float32) -> np.ndarray:
        if isinstance(value, np.ndarray):
            return value.astype(dtype, copy=False)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except Exception:
                value = []
        return np.asarray(value, dtype=dtype)

    def _load_proto_shard(self, batch_file: str | Path) -> pd.DataFrame:
        if self._fold_id < 0:
            raise RuntimeError("SemanticFoldPreprocessor fold_id is not set.")
        shard_path = semantic_sidecar_shard_path_for_batch(self.cfg, batch_file, self._fold_id)
        key = str(shard_path)
        if self._proto_shard_key == key and self._proto_shard is not None:
            return self._proto_shard
        if not shard_path.exists():
            raise FileNotFoundError(
                "Semantic prototype sidecar shard is missing. "
                f"Expected: {shard_path}. Build semantic prototype cache first."
            )
        shard = pd.read_parquet(shard_path)
        self._proto_shard_key = key
        self._proto_shard = shard
        return shard

    def _load_runtime_prototypes(self) -> tuple[Dict[str, Any], Dict[str, Any]]:
        if self._fold_id < 0:
            raise RuntimeError("SemanticFoldPreprocessor fold_id is not set.")
        fold_root = semantic_sidecar_root(self.cfg) / source_name_from_cfg(self.cfg) / f"fold_{self._fold_id}"
        thresholds_path = fold_root / "thresholds.json"
        specs_path = fold_root / "llm_proto_specs.json"
        key = f"{thresholds_path}:{specs_path}"
        runtime_key = getattr(self, "_runtime_proto_key", None)
        runtime_proto = getattr(self, "_runtime_proto", None)
        if runtime_key == key and runtime_proto is not None:
            return runtime_proto
        if not thresholds_path.exists() or not specs_path.exists():
            raise FileNotFoundError(
                "Semantic prototype rules are missing. "
                f"Expected {thresholds_path} and {specs_path}."
            )
        thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
        specs = json.loads(specs_path.read_text(encoding="utf-8"))
        self._runtime_proto_key = key
        self._runtime_proto = (thresholds, specs)
        return thresholds, specs

    def transform_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        out = super().transform_sample(sample)
        thresholds, specs = self._load_runtime_prototypes()
        labels = apply_llm_prototypes(extract_proto_stats(sample), thresholds, specs)
        out["macro_proto_soft"] = labels["macro"]
        out["meso_proto_soft"] = labels["meso"]
        out["macro_proto_mask"] = np.ones_like(labels["macro"], dtype=np.float32)
        out["meso_proto_mask"] = np.ones_like(labels["meso"], dtype=np.float32)
        return out

    def transform_sample_with_context(
        self,
        sample: Dict[str, Any],
        batch_file: str | Path,
        row_idx: int,
    ) -> Dict[str, Any]:
        out = super().transform_sample(sample)
        shard = self._load_proto_shard(batch_file)
        idx = int(row_idx)
        if idx < 0 or idx >= len(shard):
            raise IndexError(f"row_idx={idx} out of semantic prototype shard range rows={len(shard)}")
        row = shard.iloc[idx]
        out["macro_proto_soft"] = self._decode_array(row.get("macro_proto_soft", []))
        out["meso_proto_soft"] = self._decode_array(row.get("meso_proto_soft", []))
        out["macro_proto_mask"] = self._decode_array(row.get("macro_proto_mask", []))
        out["meso_proto_mask"] = self._decode_array(row.get("meso_proto_mask", []))
        return out
