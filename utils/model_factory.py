from __future__ import annotations

from typing import Any, Dict

from model import ScaleMatchModel


def get_model_version(cfg: Dict[str, Any]) -> str:
    version = str(cfg.get("model", {}).get("name", "scalematch")).strip().lower()
    if version == "scalematch":
        return "scalematch"
    raise ValueError(
        f"Unsupported model.name={version!r}. "
        "This repository intentionally exposes only ScaleMatch."
    )


def build_model(cfg: Dict[str, Any], feature_meta: Dict[str, Any]):
    _ = get_model_version(cfg)
    return ScaleMatchModel(cfg, feature_meta)
