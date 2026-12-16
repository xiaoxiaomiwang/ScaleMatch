from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


THRESHOLDS_FILE = "thresholds.json"
PRETRAIN_THRESHOLDS_FILE = "thresholds_pretrain_internal.json"


def log_message(logger, message: str) -> None:
    if logger is not None:
        logger.info(message)
    else:
        print(message, flush=True)


def source_name_from_cfg(cfg: Dict[str, Any]) -> str:
    cache_cfg = cfg.get("data", {}).get("cache", {})
    source = str(cache_cfg.get("source_experiment_name", "") or "").strip()
    if source:
        return source
    return str(cfg.get("experiment", {}).get("name", "default"))


def semantic_sidecar_root(cfg: Dict[str, Any]) -> Path:
    cache_cfg = cfg.get("data", {}).get("cache", {})
    root = str(cache_cfg.get("semantic_proto_dir", "./artifacts/semantic_sidecars") or "./artifacts/semantic_sidecars")
    return Path(root)


def semantic_sidecar_dir_for_feature_cache(
    cfg: Dict[str, Any],
    feature_cache_dir: str | Path,
    fold_id: int,
) -> Path:
    feature_cache = Path(feature_cache_dir)
    source_name = source_name_from_cfg(cfg)
    source_fold_root = Path(cfg["data"]["cache"]["dir"]) / source_name / f"fold_{int(fold_id)}"
    try:
        rel = feature_cache.relative_to(source_fold_root)
    except ValueError:
        rel = Path("feature_cache") / feature_cache.name
    return semantic_sidecar_root(cfg) / source_name / f"fold_{int(fold_id)}" / rel


def semantic_sidecar_shard_path_for_batch(
    cfg: Dict[str, Any],
    batch_file: str | Path,
    fold_id: int,
) -> Path:
    batch_path = Path(batch_file)
    sidecar_dir = semantic_sidecar_dir_for_feature_cache(cfg, batch_path.parent, fold_id)
    return sidecar_dir / batch_path.name


def batch_files(cache_dir: str | Path) -> List[Path]:
    return sorted(Path(cache_dir).glob("batch_*.parquet"))
