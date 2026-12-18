from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: Path, cache: Path) -> Dict[str, Any]:
    """Start from the prepared cache, retaining the V10 model and optimizer checks."""
    cfg = yaml.safe_load(path.read_text())
    cfg['data']['output_root'] = str(cache)
    cfg['pretraining']['reuse_prototype_embeddings'] = str(cache / 'semantic_prototypes/prototype_embeddings.npz')
    if not (cache / 'manifest.json').is_file():
        raise FileNotFoundError(f"Missing E3 cache at {cache}. Set SM_DATA to the directory containing synerise/.")
    validate_config(cfg)
    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    data = cfg["data"]
    windows = data["windows"]
    macro_days = int(windows["macro_days"])
    meso_days = int(windows["meso_days"])
    micro_days = int(windows["micro_days"])
    if not macro_days >= meso_days >= micro_days > 0:
        raise ValueError("Nested windows require macro_days >= meso_days >= micro_days > 0")
    if macro_days % int(windows["macro_bucket_days"]) != 0:
        raise ValueError("macro_days must be divisible by macro_bucket_days")
    if meso_days % int(windows["meso_bucket_days"]) != 0:
        raise ValueError("meso_days must be divisible by meso_bucket_days")
    if int(windows["micro_max_events"]) <= 0:
        raise ValueError("micro_max_events must be positive")

    task = cfg["task"]
    if task["name"] not in {"category", "sku"}:
        raise ValueError("task.name must be 'category' or 'sku'")
    if int(task["num_labels"]) != 100:
        raise ValueError("Official Category/SKU candidate sets contain 100 labels")

    if str(cfg["model"].get("head_type", "mlp")) != "mlp":
        raise ValueError(
            "Synerise labels use an ordinary MLP head; prototypes supervise Macro/Meso semantics"
        )
    prototype = cfg.get("semantic_prototypes", {})
    if not prototype:
        raise ValueError("semantic_prototypes configuration is required")
    if int(prototype.get("threshold_fit_users", 0)) <= 0:
        raise ValueError("semantic_prototypes.threshold_fit_users must be positive")
    if int(prototype.get("chunk_size", 0)) <= 0:
        raise ValueError("semantic_prototypes.chunk_size must be positive")
    for key in ("loss_weight", "macro_weight", "meso_weight", "text_ce_weight"):
        if float(prototype.get(key, 0.0)) < 0:
            raise ValueError(f"semantic_prototypes.{key} cannot be negative")
    embedding = prototype.get("embedding_model", {})
    if str(embedding.get("backend", "qwen")) not in {"qwen", "hash"}:
        raise ValueError("semantic prototype embedding backend must be qwen or hash")
    pretraining = cfg.get("pretraining", {})
    if not bool(pretraining.get("enabled", True)):
        raise ValueError("v4 requires pretraining.enabled=true")
    ratio = float(pretraining.get("internal_val_ratio", 0.1))
    if not 0.0 < ratio < 1.0:
        raise ValueError("pretraining.internal_val_ratio must be in (0,1)")
    for key in (
        "epochs",
        "batch_size",
        "grad_accum_steps",
        "mask_prob_dense",
        "mask_prob_cat",
        "mask_prob_time",
        "mask_prob_semantic",
        "mask_prob_modality",
        "temperature",
    ):
        if key not in pretraining:
            raise ValueError(f"pretraining.{key} is required by the v4 pipeline")
    for key in (
        "mask_prob_dense",
        "mask_prob_cat",
        "mask_prob_time",
        "mask_prob_semantic",
        "mask_prob_modality",
    ):
        value = float(pretraining[key])
        if not 0.0 <= value < 1.0:
            raise ValueError(f"pretraining.{key} must be in [0,1)")
    if float(pretraining["temperature"]) <= 0:
        raise ValueError("pretraining.temperature must be positive")

    training = cfg.get("training", {})
    if int(training.get("epochs", 0)) <= 0:
        raise ValueError("training.epochs must be positive")
    loss_type = str(training.get("loss", {}).get("type", "")).lower()
    if loss_type not in {"asymmetric", "bce", "bce_pos_weight"}:
        raise ValueError("training.loss.type must be asymmetric, bce, or bce_pos_weight")
    monitor = str(training.get("monitor_metric", "macro_auroc"))
    if monitor not in {"macro_auroc", "macro_auprc", "recall_at_5", "recall_at_10"}:
        raise ValueError(f"Unsupported training.monitor_metric: {monitor}")
