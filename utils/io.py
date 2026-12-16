from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_yaml(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    base_path = config.pop("_base_", None) if isinstance(config, dict) else None
    if base_path:
        base_path = Path(str(base_path))
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        config = merge_dict(load_yaml(base_path), config)
    return _expand_config_paths(config)


def _expand_config_paths(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_config_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_config_paths(item) for item in value]
    if isinstance(value, str):
        value = value.replace("${PROJECT_ROOT}", str(PROJECT_ROOT))
        return os.path.expanduser(os.path.expandvars(value))
    return value


def save_yaml(obj: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


def save_json(obj: Dict[str, Any], path: str | Path, indent: int = 2) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_pickle(obj: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str | Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def load_table(path: str | Path, fmt: str = "auto") -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Table not found: {path}")

    if fmt == "auto":
        if path.is_dir():
            # Parquet datasets are often stored as partitioned directories.
            fmt = "parquet"
        else:
            suffix = path.suffix.lower()
            if suffix in {".csv", ".txt"}:
                fmt = "csv"
            elif suffix in {".parquet", ".pq"}:
                fmt = "parquet"
            elif suffix in {".pkl", ".pickle"}:
                fmt = "pickle"
            else:
                raise ValueError(f"Unsupported file extension for auto format: {path}")

    if fmt == "csv":
        return pd.read_csv(path)
    if fmt == "parquet":
        return pd.read_parquet(path)
    if fmt == "pickle":
        return pd.read_pickle(path)

    raise ValueError(f"Unsupported format: {fmt}")


def resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_cfg == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(state: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    torch.save(state, path)


def load_checkpoint(path: str | Path, map_location: Optional[str | torch.device] = None) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def merge_dict(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_dict(out[k], v)
        else:
            out[k] = v
    return out
