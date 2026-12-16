from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from data.llm_semantic_prototypes import (
    METHOD_NAME,
    apply_llm_prototypes,
    discover_candidate_prototypes,
    encode_specs_with_embedding_model,
    fit_thresholds_from_cache,
    generate_specs_with_qwen,
    proto_counts_from_specs,
)
from data.semantic_sidecar_paths import (
    PRETRAIN_THRESHOLDS_FILE,
    THRESHOLDS_FILE,
    batch_files as _batch_files,
    log_message as _log,
    semantic_sidecar_dir_for_feature_cache as semantic_proto_cache_dir_for_feature_cache,
    semantic_sidecar_root as semantic_proto_root,
    source_name_from_cfg as _source_name_from_cfg,
)
from data.semantic_prototypes import extract_proto_stats, raw_sample_from_row
from utils.io import ensure_dir


SUCCESS_FILE = "_LLM_SEMANTIC_PROTO_SUCCESS.json"
SPECS_FILE = "llm_proto_specs.json"
RAW_LLM_FILE = "llm_proto_specs.raw.txt"
EMBEDDINGS_FILE = "llm_proto_embeddings.npz"


def _json_hash(payload: Dict[str, Any]) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _thresholds_path_for_train_cache(cfg: Dict[str, Any], fold_id: int, train_cache_dir: str | Path) -> Path:
    fold_root = semantic_proto_root(cfg) / _source_name_from_cfg(cfg) / f"fold_{int(fold_id)}"
    parts = set(Path(train_cache_dir).parts)
    name = PRETRAIN_THRESHOLDS_FILE if "pretrain_internal" in parts else THRESHOLDS_FILE
    return fold_root / name


def _specs_path(cfg: Dict[str, Any], fold_id: int) -> Path:
    return semantic_proto_root(cfg) / _source_name_from_cfg(cfg) / f"fold_{int(fold_id)}" / SPECS_FILE


def _raw_llm_path(cfg: Dict[str, Any], fold_id: int) -> Path:
    return semantic_proto_root(cfg) / _source_name_from_cfg(cfg) / f"fold_{int(fold_id)}" / RAW_LLM_FILE


def _embeddings_path(cfg: Dict[str, Any], fold_id: int) -> Path:
    return semantic_proto_root(cfg) / _source_name_from_cfg(cfg) / f"fold_{int(fold_id)}" / EMBEDDINGS_FILE


def _candidates_path(cfg: Dict[str, Any], fold_id: int, train_cache_dir: str | Path) -> Path:
    fold_root = semantic_proto_root(cfg) / _source_name_from_cfg(cfg) / f"fold_{int(fold_id)}"
    parts = set(Path(train_cache_dir).parts)
    name = "llm_proto_candidates_pretrain_internal.json" if "pretrain_internal" in parts else "llm_proto_candidates.json"
    return fold_root / name


def _success_path(proto_dir: Path) -> Path:
    return proto_dir / SUCCESS_FILE


def _is_complete(proto_dir: Path, source_batches: List[Path], spec_hash: str) -> bool:
    success_path = _success_path(proto_dir)
    if not success_path.exists():
        return False
    try:
        info = json.loads(success_path.read_text(encoding="utf-8"))
        if not bool(info.get("complete", False)):
            return False
        if str(info.get("spec_hash", "")) != str(spec_hash):
            return False
        if int(info.get("num_batches", -1)) != len(source_batches):
            return False
    except Exception:
        return False
    for batch_file in source_batches:
        if not (proto_dir / batch_file.name).exists():
            return False
    return True


def _write_success(
    proto_dir: Path,
    source_batches: List[Path],
    total_rows: int,
    elapsed: float,
    specs: Dict[str, Any],
    embedding_meta: Dict[str, Any],
) -> None:
    payload = {
        "complete": True,
        "method": METHOD_NAME,
        "num_batches": int(len(source_batches)),
        "total_rows": int(total_rows),
        "elapsed_seconds": float(elapsed),
        "spec_hash": _json_hash(specs),
        "proto_counts": proto_counts_from_specs(specs),
        "embedding_meta": embedding_meta,
    }
    _success_path(proto_dir).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _ensure_thresholds(
    cfg: Dict[str, Any],
    fold_id: int,
    train_cache_dir: str | Path,
    logger=None,
) -> Dict[str, Any]:
    proto_cfg = cfg.get("model", {}).get("semantic_proto", {})
    thresholds_path = _thresholds_path_for_train_cache(cfg, fold_id, train_cache_dir)
    force_rebuild = bool(proto_cfg.get("force_rebuild", False))
    ensure_dir(thresholds_path.parent)
    if thresholds_path.exists() and not force_rebuild:
        _log(logger, f"LLM semantic prototype thresholds hit: {thresholds_path}")
        return json.loads(thresholds_path.read_text(encoding="utf-8"))

    discovery_cfg = proto_cfg.get("discovery", {})
    max_rows = int(discovery_cfg.get("threshold_max_rows", 0) or 0)
    _log(logger, f"LLM semantic prototype fitting thresholds from train cache: {train_cache_dir}")
    thresholds = fit_thresholds_from_cache(train_cache_dir, max_rows=max_rows)
    thresholds_path.write_text(json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(logger, f"LLM semantic prototype thresholds saved: {thresholds_path}")
    return thresholds


def _ensure_specs_and_embeddings(
    cfg: Dict[str, Any],
    fold_id: int,
    train_cache_dir: str | Path,
    thresholds: Dict[str, Any],
    logger=None,
) -> Dict[str, Any]:
    proto_cfg = cfg.get("model", {}).get("semantic_proto", {})
    discovery_cfg = proto_cfg.get("discovery", {})
    force_rebuild = bool(proto_cfg.get("force_rebuild", False))
    force_llm = bool(proto_cfg.get("force_regenerate_specs", False))

    specs_path = _specs_path(cfg, fold_id)
    embeddings_path = _embeddings_path(cfg, fold_id)
    ensure_dir(specs_path.parent)

    specs_generated = False
    if specs_path.exists() and (not force_rebuild) and (not force_llm):
        specs = json.loads(specs_path.read_text(encoding="utf-8"))
        _log(logger, f"LLM prototype specs hit: {specs_path}")
    else:
        candidates_path = _candidates_path(cfg, fold_id, train_cache_dir)
        if candidates_path.exists() and (not force_rebuild):
            candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
            _log(logger, f"LLM prototype candidates hit: {candidates_path}")
        else:
            _log(logger, f"Discover data-driven prototype candidates from: {train_cache_dir}")
            candidates = discover_candidate_prototypes(
                cache_dir=train_cache_dir,
                thresholds=thresholds,
                label_count=int(cfg.get("features", {}).get("label_count", 4)),
                max_rows=int(discovery_cfg.get("max_rows", 250000)),
                atomic_top_k_for_pairs=int(discovery_cfg.get("atomic_top_k_for_pairs", 12)),
                max_candidates_per_scale=int(discovery_cfg.get("max_candidates_per_scale", 40)),
            )
            candidates_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
            _log(logger, f"LLM prototype candidates saved: {candidates_path}")

        _log(logger, "Generating prototype specs with Qwen3 generator.")
        specs = generate_specs_with_qwen(candidates, cfg, output_raw_path=_raw_llm_path(cfg, fold_id))
        specs["generator"] = {
            "model_path": str(proto_cfg.get("llm_generator", {}).get("model_path", "")),
            "source_train_cache": str(train_cache_dir),
        }
        specs_path.write_text(json.dumps(specs, ensure_ascii=False, indent=2), encoding="utf-8")
        specs_generated = True
        _log(logger, f"LLM prototype specs saved: {specs_path}")

    if embeddings_path.exists() and (not force_rebuild) and (not specs_generated):
        embedding_meta = {
            "embedding_path": str(embeddings_path),
            "proto_counts": proto_counts_from_specs(specs),
        }
        _log(logger, f"LLM prototype embeddings hit: {embeddings_path}")
    else:
        _log(logger, "Encoding prototype text with Qwen3 embedding model.")
        embedding_meta = encode_specs_with_embedding_model(specs, cfg, embeddings_path)
        _log(logger, f"LLM prototype embeddings saved: {embeddings_path}")

    return {
        "specs": specs,
        "specs_path": str(specs_path),
        "embedding_meta": embedding_meta,
        "embedding_path": str(embeddings_path),
    }


def _build_split(
    cfg: Dict[str, Any],
    fold_id: int,
    feature_cache_dir: str | Path,
    thresholds: Dict[str, Any],
    specs: Dict[str, Any],
    embedding_meta: Dict[str, Any],
    logger=None,
) -> Dict[str, Any]:
    source_batches = _batch_files(feature_cache_dir)
    if not source_batches:
        raise FileNotFoundError(f"No feature cache batches found: {feature_cache_dir}")

    proto_dir = semantic_proto_cache_dir_for_feature_cache(cfg, feature_cache_dir, fold_id)
    ensure_dir(proto_dir)
    spec_hash = _json_hash(specs)
    if _is_complete(proto_dir, source_batches, spec_hash):
        _log(logger, f"LLM semantic prototype cache hit: {proto_dir}")
        metadata = json.loads(_success_path(proto_dir).read_text(encoding="utf-8"))
        metadata["embedding_meta"] = embedding_meta
        return metadata

    start = time.time()
    total_rows = 0
    counts = proto_counts_from_specs(specs)
    macro_mask = [1.0] * counts["macro"]
    meso_mask = [1.0] * counts["meso"]

    for batch_index, batch_file in enumerate(source_batches, start=1):
        df = pd.read_parquet(batch_file)
        rows = []
        for _, row in df.iterrows():
            sample = raw_sample_from_row(row)
            labels = apply_llm_prototypes(extract_proto_stats(sample), thresholds, specs)
            rows.append(
                {
                    "client_id": str(sample.get("client_id", "")),
                    "reporting_date": str(sample.get("reporting_date", "")),
                    "macro_proto_soft": json.dumps(labels["macro"].tolist()),
                    "meso_proto_soft": json.dumps(labels["meso"].tolist()),
                    "macro_proto_mask": json.dumps(macro_mask),
                    "meso_proto_mask": json.dumps(meso_mask),
                }
            )
        pd.DataFrame(rows).to_parquet(proto_dir / batch_file.name, index=False, engine="pyarrow", compression="snappy")
        total_rows += len(rows)
        if batch_index == 1 or batch_index % 10 == 0 or batch_index == len(source_batches):
            _log(logger, f"LLM semantic prototype cache build {proto_dir}: batch {batch_index}/{len(source_batches)}")

    elapsed = time.time() - start
    _write_success(proto_dir, source_batches, total_rows, elapsed, specs, embedding_meta)
    _log(logger, f"LLM semantic prototype cache built: {proto_dir} rows={total_rows} elapsed={elapsed:.1f}s")
    return json.loads(_success_path(proto_dir).read_text(encoding="utf-8"))


def ensure_llm_semantic_proto_cache(
    cfg: Dict[str, Any],
    fold_id: int,
    train_cache_dir: str | Path,
    val_cache_dir: str | Path,
    logger=None,
) -> Dict[str, Any]:
    proto_cfg = cfg.get("model", {}).get("semantic_proto", {})
    if not bool(proto_cfg.get("enabled", False)):
        return {}

    thresholds = _ensure_thresholds(cfg, fold_id, train_cache_dir, logger=logger)
    spec_pack = _ensure_specs_and_embeddings(cfg, fold_id, train_cache_dir, thresholds, logger=logger)
    specs = spec_pack["specs"]
    embedding_meta = spec_pack["embedding_meta"]

    train_meta = _build_split(cfg, fold_id, train_cache_dir, thresholds, specs, embedding_meta, logger=logger)
    val_meta = _build_split(cfg, fold_id, val_cache_dir, thresholds, specs, embedding_meta, logger=logger)
    return {
        "method": METHOD_NAME,
        "thresholds_path": str(_thresholds_path_for_train_cache(cfg, fold_id, train_cache_dir)),
        "specs_path": spec_pack["specs_path"],
        "embedding_path": spec_pack["embedding_path"],
        "embedding_meta": embedding_meta,
        "train": train_meta,
        "val": val_meta,
        "proto_counts": proto_counts_from_specs(specs),
    }
