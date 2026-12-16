from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from data.dataset import CachedFeatureIterableDataset, mbd_collate_fn
from data.feature_builder import TableBundle
from data.preprocess import FoldPreprocessor
from data.split import build_fold_splits, merge_external_fold
from training.losses import build_loss, compute_pos_weight
from training.trainer import Trainer
from utils.io import ensure_dir, load_checkpoint, load_table, save_checkpoint, save_json
from utils.logger import ExperimentLogger
from utils.model_factory import build_model, get_model_version


def _load_state_dict_compatible(model: torch.nn.Module, init_state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Load checkpoint weights safely when vocab/cardinality drift causes tensor-shape mismatch.
    Only same-shape tensors are loaded; mismatched/unexpected keys are skipped and reported.
    """
    model_state = model.state_dict()
    loadable: Dict[str, torch.Tensor] = {}
    mismatched: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = []
    unexpected: List[str] = []

    for k, v in init_state.items():
        if k not in model_state:
            unexpected.append(k)
            continue
        tgt = model_state[k]
        if not isinstance(v, torch.Tensor):
            unexpected.append(k)
            continue
        if tuple(v.shape) != tuple(tgt.shape):
            mismatched.append((k, tuple(v.shape), tuple(tgt.shape)))
            continue
        loadable[k] = v

    ret = model.load_state_dict(loadable, strict=False)
    missing = list(getattr(ret, "missing_keys", []))
    unexpected_after = list(getattr(ret, "unexpected_keys", []))
    if unexpected_after:
        unexpected.extend(unexpected_after)

    return {
        "loaded_count": int(len(loadable)),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "mismatched": mismatched,
    }


def _sample_targets_for_debug(
    targets: pd.DataFrame,
    client_col: str,
    fold_col: str,
    debug_cfg: Dict[str, Any],
) -> pd.DataFrame:
    if not debug_cfg:
        return targets

    max_clients_per_fold = int(debug_cfg.get("max_clients_per_fold", 0) or 0)
    max_targets = int(debug_cfg.get("max_targets", 0) or 0)
    seed = int(debug_cfg.get("seed", 42))
    stratified = bool(debug_cfg.get("stratified_by_fold", True))

    if max_clients_per_fold <= 0 and max_targets <= 0:
        return targets

    rng = np.random.default_rng(seed)
    out = targets

    if max_clients_per_fold > 0 and fold_col in out.columns:
        selected_clients = []
        for fold in sorted(out[fold_col].dropna().astype(int).unique().tolist()):
            cands = out.loc[out[fold_col].astype(int) == fold, client_col].astype(str).drop_duplicates().values
            if len(cands) <= max_clients_per_fold:
                chosen = cands
            else:
                chosen = rng.choice(cands, size=max_clients_per_fold, replace=False)
            selected_clients.extend([str(x) for x in chosen])
        selected_clients = set(selected_clients)
        out = out[out[client_col].astype(str).isin(selected_clients)].copy()

    if max_targets > 0 and len(out) > max_targets:
        if stratified and fold_col in out.columns:
            folds = sorted(out[fold_col].dropna().astype(int).unique().tolist())
            per = max(1, max_targets // max(1, len(folds)))
            parts = []
            for f in folds:
                part = out[out[fold_col].astype(int) == f]
                if len(part) > per:
                    part = part.sample(n=per, random_state=seed)
                parts.append(part)
            out = pd.concat(parts, axis=0, ignore_index=True)
            if len(out) > max_targets:
                out = out.sample(n=max_targets, random_state=seed)
        else:
            out = out.sample(n=max_targets, random_state=seed)

    return out.reset_index(drop=True)


def _load_parquet_with_client_filter(path: str, client_col: str, clients: List[str]) -> pd.DataFrame:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    filt = pc.field(client_col).isin(pa.array(clients))
    table = dataset.to_table(filter=filt)
    return table.to_pandas()


def _load_event_table_with_client_filter(
    path: str,
    fmt: str,
    client_col: str,
    selected_clients: List[str],
    prefer_parquet_filter: bool = True,
) -> pd.DataFrame:
    if not selected_clients:
        return pd.DataFrame()

    p = Path(path)
    is_parquet_like = fmt == "parquet" or p.suffix.lower() in {".parquet", ".pq"} or p.is_dir()

    if prefer_parquet_filter and is_parquet_like:
        try:
            return _load_parquet_with_client_filter(path, client_col, selected_clients)
        except Exception:
            # fallback to plain loader below
            pass

    df = load_table(path, fmt=fmt)
    return df[df[client_col].astype(str).isin(selected_clients)].reset_index(drop=True)


def load_tables(cfg: Dict[str, Any]) -> TableBundle:
    tcfg = cfg["data"]["tables"]
    fcfg = cfg["data"].get("formats", {})

    # 1) targets first
    targets = load_table(tcfg["targets_path"], fmt=fcfg.get("targets", "auto"))

    f_targets = cfg["data"]["fields"]["targets"]
    client_col = f_targets["client_id"]
    report_col = f_targets["reporting_date"]
    fold_col = f_targets.get("fold", "fold")

    if fold_col not in targets.columns:
        folds_path = tcfg.get("folds_path", "")
        if folds_path:
            folds = load_table(folds_path, fmt=fcfg.get("folds", "auto"))
            targets = merge_external_fold(targets, folds, client_col=client_col, fold_col=fold_col)

    targets[client_col] = targets[client_col].astype(str)
    targets[report_col] = pd.to_datetime(targets[report_col], errors="coerce")
    targets = targets.dropna(subset=[report_col]).reset_index(drop=True)

    # Optional debug sampling on targets BEFORE loading huge event tables
    debug_cfg = cfg["data"].get("debug", {})
    targets = _sample_targets_for_debug(targets, client_col=client_col, fold_col=fold_col, debug_cfg=debug_cfg)

    # 2) load event tables with client-level filter (to avoid loading full detail tables when debugging)
    selected_clients = targets[client_col].astype(str).drop_duplicates().tolist()
    prefer_parquet_filter = bool(debug_cfg.get("prefer_parquet_filter", True))

    f_trx_client = cfg["data"]["fields"]["trx"]["client_id"]
    f_geo_client = cfg["data"]["fields"]["geo"]["client_id"]
    f_dialog_client = cfg["data"]["fields"]["dialog"]["client_id"]

    trx = _load_event_table_with_client_filter(
        path=tcfg["trx_path"],
        fmt=fcfg.get("trx", "auto"),
        client_col=f_trx_client,
        selected_clients=selected_clients,
        prefer_parquet_filter=prefer_parquet_filter,
    )
    geo = _load_event_table_with_client_filter(
        path=tcfg["geo_path"],
        fmt=fcfg.get("geo", "auto"),
        client_col=f_geo_client,
        selected_clients=selected_clients,
        prefer_parquet_filter=prefer_parquet_filter,
    )
    dialog = _load_event_table_with_client_filter(
        path=tcfg["dialog_path"],
        fmt=fcfg.get("dialog", "auto"),
        client_col=f_dialog_client,
        selected_clients=selected_clients,
        prefer_parquet_filter=prefer_parquet_filter,
    )

    return TableBundle(targets=targets, trx=trx, geo=geo, dialog=dialog)


def _fold_cache_paths(cfg: Dict[str, Any], fold_id: int) -> Dict[str, Path]:
    cache_root = Path(cfg["data"]["cache"]["dir"]) / cfg["experiment"]["name"] / f"fold_{fold_id}"
    return {
        "root": cache_root,
        "train_samples": cache_root / "train_samples.pkl",
        "val_samples": cache_root / "val_samples.pkl",
        "preprocessor": cache_root / "preprocessor.pkl",
        "feature_meta": cache_root / "feature_meta.json",
    }


def _new_preprocessor(cfg: Dict[str, Any]) -> FoldPreprocessor:
    model_version = str(get_model_version(cfg)).lower()
    if model_version == "scalematch":
        from data.preprocess_semantic import SemanticFoldPreprocessor

        return SemanticFoldPreprocessor(cfg)
    raise ValueError(f"Unsupported model_version={model_version!r}; this repository supports only ScaleMatch.")


def _cache_has_batches(cache_dir: Path) -> bool:
    if not cache_dir.exists():
        return False
    return any(cache_dir.glob("batch_*.parquet"))


def _cache_row_count(cache_dir: Path) -> int:
    files = sorted(cache_dir.glob("batch_*.parquet"))
    total = 0
    for f in files:
        total += int(pq.ParquetFile(f).metadata.num_rows)
    return int(total)


def _cache_has_complete_batches(cache_dir: Path, expected_rows: int) -> bool:
    if expected_rows < 0:
        return False
    if not _cache_has_batches(cache_dir):
        return False
    try:
        return _cache_row_count(cache_dir) == int(expected_rows)
    except Exception:
        return False


def _prepare_fold_targets(cfg: Dict[str, Any], targets: pd.DataFrame, fold_id: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    f_targets = cfg["data"]["fields"]["targets"]
    client_col = f_targets["client_id"]
    fold_col = f_targets.get("fold", "fold")

    splits = build_fold_splits(
        targets=targets,
        client_col=client_col,
        fold_col=fold_col,
        n_folds=int(cfg["data"]["split"]["n_folds"]),
        seed=int(cfg["experiment"]["seed"]),
        official_fold_required=bool(cfg["data"]["split"].get("official_fold_required", True)),
    )

    selected = None
    for s in splits:
        if int(s.fold_id) == int(fold_id):
            selected = s
            break
    if selected is None:
        raise ValueError(f"Fold {fold_id} not found.")

    overlap = selected.train_clients.intersection(selected.val_clients)
    if overlap:
        raise RuntimeError(f"Client leakage in fold={fold_id}, overlap={len(overlap)}")

    train_df = targets.iloc[selected.train_idx].reset_index(drop=True)
    val_df = targets.iloc[selected.val_idx].reset_index(drop=True)
    return train_df, val_df


def build_fold_datasets(
    cfg: Dict[str, Any],
    bundle: TableBundle,
    fold_id: int,
    logger: ExperimentLogger,
) -> Tuple[str, str, FoldPreprocessor, Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    paths = _fold_cache_paths(cfg, fold_id)
    cache_cfg = cfg["data"]["cache"]
    use_cache = bool(cache_cfg.get("enabled", True))
    rebuild = bool(cache_cfg.get("rebuild", False))
    resume_partial = bool(cache_cfg.get("resume_partial", True))
    source_experiment_name = str(cache_cfg.get("source_experiment_name", "") or "").strip()
    shared_preproc_path = str(cfg.get("training", {}).get("shared_preprocessor_path", "") or "").strip()
    model_version = str(get_model_version(cfg)).lower()
    use_shared_preproc = (model_version == "scalematch") and (len(shared_preproc_path) > 0)
    shared_preproc_obj = None

    train_df, val_df = _prepare_fold_targets(cfg, bundle.targets, fold_id)

    feature_root = paths["root"]
    if source_experiment_name:
        feature_root = Path(cache_cfg["dir"]) / source_experiment_name / f"fold_{fold_id}"
    train_cache_dir = feature_root / "feature_cache" / "train"
    val_cache_dir = feature_root / "feature_cache" / "val"
    expected_train_rows = int(len(train_df))
    expected_val_rows = int(len(val_df))
    train_cache_ok = _cache_has_complete_batches(train_cache_dir, expected_train_rows)
    val_cache_ok = _cache_has_complete_batches(val_cache_dir, expected_val_rows)

    # 调试信息
    logger.info(f"[DEBUG] fold={fold_id} use_cache={use_cache} rebuild={rebuild}")
    if source_experiment_name:
        logger.info(f"[DEBUG] source_experiment_name={source_experiment_name} feature_root={feature_root}")
    logger.info(f"[DEBUG] train_cache complete: {train_cache_ok} ({train_cache_dir}, expected_rows={expected_train_rows})")
    logger.info(f"[DEBUG] val_cache complete: {val_cache_ok} ({val_cache_dir}, expected_rows={expected_val_rows})")
    logger.info(f"[DEBUG] preprocessor.pkl exists: {paths['preprocessor'].exists()}")
    if len(shared_preproc_path) > 0 and not use_shared_preproc:
        logger.info(
            f"[DEBUG] shared_preprocessor_path is set but ignored for model_version={model_version}."
        )
    if use_shared_preproc:
        shared_path = Path(shared_preproc_path)
        logger.info(f"[DEBUG] shared_preprocessor_path: {shared_path}")
        if not shared_path.exists():
            raise FileNotFoundError(f"shared_preprocessor_path not found: {shared_path}")
        shared_preproc_obj = FoldPreprocessor.load(shared_path)
        shared_preproc_obj.cfg = cfg
        logger.info(f"Using shared preprocessor for fold={fold_id}: {shared_path}")

    if (
        use_cache
        and (not rebuild)
        and train_cache_ok
        and val_cache_ok
    ):
        logger.info(f"Load fold={fold_id} cached parquet batches from {paths['root']}")
        if use_shared_preproc:
            preprocessor = shared_preproc_obj
            logger.info("Load preprocessor from shared_preprocessor_path (cache-hit mode).")
            if hasattr(preprocessor, "set_fold_id"):
                preprocessor.set_fold_id(int(fold_id))
        else:
            if not paths["preprocessor"].exists():
                if not source_experiment_name:
                    raise FileNotFoundError(
                        f"Fold cache preprocessor missing while feature cache is complete: {paths['preprocessor']}"
                    )
                source_preprocessor_path = feature_root / "preprocessor.pkl"
                if model_version == "scalematch" and source_preprocessor_path.exists():
                    from data.preprocess_semantic import SemanticFoldPreprocessor as ProtoPreprocessor

                    source_preprocessor = FoldPreprocessor.load(source_preprocessor_path)
                    preprocessor = ProtoPreprocessor.from_existing(source_preprocessor, cfg, int(fold_id))
                    logger.info(
                        f"Load ScaleMatch preprocessor state from source cache and attach semantic sidecar context: "
                        f"{source_preprocessor_path}"
                    )
                else:
                    from data.feature_builder_batch import load_all_batches_streaming

                    logger.info("Fit fold-local preprocessor from source cached train batches.")
                    cfg["_active_fold_id"] = int(fold_id)
                    preprocessor = _new_preprocessor(cfg)
                    preprocessor.fit(load_all_batches_streaming(str(train_cache_dir)))
            else:
                preprocessor = FoldPreprocessor.load(paths["preprocessor"])
                preprocessor.cfg = cfg
                logger.info("Load preprocessor from fold-local cache.")
            if hasattr(preprocessor, "set_fold_id"):
                preprocessor.set_fold_id(int(fold_id))
        feature_meta = preprocessor.feature_meta()
        if model_version == "scalematch":
            from data.llm_semantic_proto_cache import ensure_llm_semantic_proto_cache as ensure_proto_cache

            proto_meta = ensure_proto_cache(cfg, fold_id, train_cache_dir, val_cache_dir, logger=logger)
            feature_meta = dict(feature_meta)
            feature_meta["semantic_proto"] = dict(proto_meta)
        ensure_dir(paths["root"])
        if not paths["preprocessor"].exists():
            preprocessor.save(paths["preprocessor"])
        if not paths["feature_meta"].exists():
            save_json(feature_meta, paths["feature_meta"])
        return str(train_cache_dir), str(val_cache_dir), preprocessor, feature_meta, train_df, val_df

    if source_experiment_name:
        raise FileNotFoundError(
            "source_experiment_name is set, but source feature cache is incomplete. "
            f"train_ok={train_cache_ok} val_ok={val_cache_ok} feature_root={feature_root}"
        )

    logger.info(f"Stage0 fold={fold_id}: build raw features")

    # 使用分批处理版本，避免 OOM；
    from data.feature_builder_batch import build_samples_with_cache

    # 训练集：需要流式迭代用于 fit
    train_raw_gen = build_samples_with_cache(
        cfg,
        bundle,
        train_df,
        cache_dir=str(train_cache_dir),
        use_cache=use_cache and not rebuild,
        batch_size=10000,
        return_generator=True,
        resume_partial=resume_partial,
    )

    # 验证集：只需要保证缓存存在，不进行 list 化
    _ = build_samples_with_cache(
        cfg,
        bundle,
        val_df,
        cache_dir=str(val_cache_dir),
        use_cache=use_cache and not rebuild,
        batch_size=10000,
        return_generator=True,
        resume_partial=resume_partial,
    )

    if use_shared_preproc:
        preprocessor = shared_preproc_obj
        logger.info(f"Stage0 fold={fold_id}: reuse shared preprocessor; skip fit.")
    else:
        logger.info(f"Stage0 fold={fold_id}: fit preprocessors on train only")
        cfg["_active_fold_id"] = int(fold_id)
        preprocessor = _new_preprocessor(cfg)
        logger.info(f"Stage0 fold={fold_id}: fitting preprocessor (streaming)...")
        preprocessor.fit(train_raw_gen)
    if hasattr(preprocessor, "set_fold_id"):
        preprocessor.set_fold_id(int(fold_id))
    feature_meta = preprocessor.feature_meta()
    if model_version == "scalematch":
        from data.llm_semantic_proto_cache import ensure_llm_semantic_proto_cache as ensure_proto_cache

        proto_meta = ensure_proto_cache(cfg, fold_id, train_cache_dir, val_cache_dir, logger=logger)
        feature_meta = dict(feature_meta)
        feature_meta["semantic_proto"] = dict(proto_meta)

    ensure_dir(paths["root"])
    preprocessor.save(paths["preprocessor"])
    save_json(feature_meta, paths["feature_meta"])
    logger.info(f"Stage0 fold={fold_id}: streaming cache ready (no in-memory full materialization).")

    return str(train_cache_dir), str(val_cache_dir), preprocessor, feature_meta, train_df, val_df


def create_dataloaders(
    cfg: Dict[str, Any],
    train_cache_dir: str,
    val_cache_dir: str,
    preprocessor: FoldPreprocessor,
    train_size: int,
    val_size: int,
    logger: ExperimentLogger,
):
    batch_size = int(cfg["training"]["batch_size"])
    nw = int(cfg["experiment"].get("num_workers", 4))

    if bool(cfg["training"]["class_imbalance"].get("class_balanced_sampling", False)):
        logger.info(
            "class_balanced_sampling is not supported in streaming mode; fallback to regular shuffled file order."
        )

    train_ds = CachedFeatureIterableDataset(
        cache_dir=train_cache_dir,
        preprocessor=preprocessor,
        sample_count=train_size,
        shuffle_files=True,
    )
    val_ds = CachedFeatureIterableDataset(
        cache_dir=val_cache_dir,
        preprocessor=preprocessor,
        sample_count=val_size,
        shuffle_files=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=True,
        collate_fn=mbd_collate_fn,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=True,
        collate_fn=mbd_collate_fn,
        drop_last=False,
    )
    return train_loader, val_loader


def _build_scheduler(cfg: Dict[str, Any], optimizer, train_loader_len: int):
    scfg = cfg["training"].get("scheduler", {})
    if not bool(scfg.get("use", False)):
        return None

    epochs = int(cfg["training"]["epochs"])
    grad_accum_steps = max(1, int(cfg["training"].get("grad_accum_steps", 1)))
    steps_per_epoch = (max(1, train_loader_len) + grad_accum_steps - 1) // grad_accum_steps
    total_steps = max(1, epochs * steps_per_epoch)
    min_lr = float(scfg.get("min_lr", 1e-5))

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=min_lr,
    )
    return scheduler


def train_one_fold(
    cfg: Dict[str, Any],
    bundle: TableBundle,
    fold_id: int,
    output_root: Path,
    device: torch.device,
) -> Dict[str, Any]:
    fold_dir = output_root / f"fold_{fold_id}"
    ensure_dir(fold_dir)

    logger = ExperimentLogger(
        log_dir=fold_dir,
        level=cfg["logging"].get("level", "INFO"),
        use_tensorboard=bool(cfg["logging"].get("use_tensorboard", True)),
        use_csv=bool(cfg["logging"].get("use_csv", True)),
    )

    logger.info(f"===== Fold {fold_id} =====")
    train_cache_dir, val_cache_dir, preprocessor, feature_meta, train_df, val_df = build_fold_datasets(
        cfg, bundle, fold_id, logger
    )
    model_version = get_model_version(cfg)
    save_json(feature_meta, fold_dir / "feature_meta.json")

    train_loader, val_loader = create_dataloaders(
        cfg=cfg,
        train_cache_dir=train_cache_dir,
        val_cache_dir=val_cache_dir,
        preprocessor=preprocessor,
        train_size=len(train_df),
        val_size=len(val_df),
        logger=logger,
    )

    logger.info(f"Using model version: {model_version}")
    model = build_model(cfg, feature_meta).to(device)

    init_model_ckpt = str(cfg["training"].get("init_model_checkpoint", "") or "").strip()
    if init_model_ckpt:
        st_init = load_checkpoint(init_model_ckpt, map_location=device)
        strict = bool(cfg["training"].get("init_model_strict", True))
        allow_shape_mismatch = bool(cfg["training"].get("init_model_allow_shape_mismatch", True))
        if strict and (not allow_shape_mismatch):
            model.load_state_dict(st_init["model_state"], strict=True)
            logger.info(f"Initialized model from {init_model_ckpt} (strict=True)")
        else:
            load_info = _load_state_dict_compatible(model, st_init["model_state"])
            n_missing = len(load_info["missing_keys"])
            n_unexpected = len(load_info["unexpected_keys"])
            n_mismatch = len(load_info["mismatched"])
            logger.info(
                "Initialized model from "
                f"{init_model_ckpt} (compatible load, loaded={load_info['loaded_count']}, "
                f"missing={n_missing}, unexpected={n_unexpected}, mismatched={n_mismatch})"
            )
            if n_mismatch > 0:
                preview = ", ".join(
                    f"{k}:{src}->{dst}" for k, src, dst in load_info["mismatched"][:8]
                )
                logger.info(f"Skipped mismatched init params (show up to 8): {preview}")

    label_cols = cfg["data"]["fields"]["targets"]["labels"]
    labels = torch.tensor(train_df[label_cols].to_numpy(dtype=np.float32, copy=False), dtype=torch.float32)
    pos_weight = None
    imb_cfg = cfg["training"]["class_imbalance"]
    if bool(imb_cfg.get("use_pos_weight", True)):
        pos_weight = compute_pos_weight(labels).to(device)
        if bool(imb_cfg.get("use_sqrt_pos_weight", False)):
            pos_weight = torch.sqrt(pos_weight)
        pos_weight_max = float(imb_cfg.get("pos_weight_max", 0.0) or 0.0)
        if pos_weight_max > 0:
            pos_weight = torch.clamp(pos_weight, max=pos_weight_max)
        logger.info(f"pos_weight used: {pos_weight.detach().cpu().numpy().tolist()}")

    criterion = build_loss(cfg, pos_weight=pos_weight)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"].get("weight_decay", 1e-4)),
    )
    scheduler = _build_scheduler(cfg, optimizer, len(train_loader))

    target_names = cfg["data"]["fields"]["targets"]["labels"]
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        target_names=target_names,
        mixed_precision=bool(cfg["experiment"].get("mixed_precision", True)),
        grad_clip_norm=float(cfg["training"].get("grad_clip_norm", 1.0)),
        logger=logger,
        log_every_n_steps=int(cfg["logging"].get("log_every_n_steps", 50)),
        grad_accum_steps=int(cfg["training"].get("grad_accum_steps", 1)),
        metrics_config=cfg.get("metrics", {}),
    )

    ckpt_best = fold_dir / "best.pt"
    ckpt_last = fold_dir / "last.pt"
    ckpt_step = fold_dir / "last_step.pt"
    preproc_path = fold_dir / "preprocessor.pkl"
    preprocessor.save(preproc_path)

    start_epoch = 1
    resume_step = 0
    resume_running_loss = 0.0
    resume_step_count = 0
    best_score = -1e18
    best_metrics: Dict[str, float] = {}
    patience = int(cfg["training"].get("early_stopping_patience", 6))
    wait = 0

    resume_path = str(cfg["training"].get("resume_checkpoint", "") or "").strip()
    if (not resume_path) and bool(cfg["training"].get("auto_resume", True)):
        candidates = [p for p in [ckpt_last, ckpt_step] if p.exists()]
        if candidates:
            resume_path = str(max(candidates, key=lambda p: p.stat().st_mtime))
    if resume_path:
        st = load_checkpoint(resume_path, map_location=device)
        model.load_state_dict(st["model_state"])
        optimizer.load_state_dict(st["optimizer_state"])
        if scheduler is not None and st.get("scheduler_state") is not None:
            scheduler.load_state_dict(st["scheduler_state"])
        checkpoint_type = str(st.get("checkpoint_type", "finetune_epoch"))
        if checkpoint_type == "finetune_step":
            start_epoch = int(st.get("epoch", 1))
            resume_step = int(st.get("step", 0))
            resume_running_loss = float(st.get("running_loss", 0.0) or 0.0)
            resume_step_count = int(st.get("step_count", 0) or 0)
        else:
            start_epoch = int(st.get("epoch", 0)) + 1
        best_score = float(st.get("best_score", best_score))
        best_metrics = st.get("best_metrics", best_metrics) or best_metrics
        wait = int(st.get("early_stop_wait", wait) or wait)
        logger.info(
            f"Resumed from {resume_path}, checkpoint_type={checkpoint_type}, "
            f"start_epoch={start_epoch}, resume_step={resume_step}"
        )

    if start_epoch > int(cfg["training"]["epochs"]):
        logger.info(
            f"Checkpoint already reached max epoch (start_epoch={start_epoch}); no further finetune steps."
        )
        best_ref = ckpt_best if ckpt_best.exists() else ckpt_last
        if best_ref.exists():
            st_best = load_checkpoint(best_ref, map_location=device)
            best_score = float(st_best.get("best_score", best_score))
        best_metrics = trainer.evaluate(val_loader, split="val")
        logger.close()
        return {
            "fold": int(fold_id),
            "best_score": float(best_score),
            "best_metrics": best_metrics,
            "best_checkpoint": str(ckpt_best),
            "last_checkpoint": str(ckpt_last),
            "preprocessor_path": str(preproc_path),
        }

    monitor_metric = cfg["training"].get("monitor_metric", "val_roc_auc_macro")
    monitor_mode = cfg["training"].get("monitor_mode", "max")
    maximize = monitor_mode.lower() == "max"
    step_checkpoint_every = int(cfg["training"].get("step_checkpoint_every_n_steps", 0) or 0)

    def _save_finetune_step_checkpoint(epoch: int, step: int, running_loss: float, step_count: int) -> None:
        state = {
            "checkpoint_type": "finetune_step",
            "epoch": int(epoch),
            "step": int(step),
            "running_loss": float(running_loss),
            "step_count": int(step_count),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "best_score": best_score,
            "best_metrics": best_metrics,
            "early_stop_wait": wait,
            "monitor_metric": monitor_metric,
            "feature_meta": feature_meta,
            "config": cfg,
            "preprocessor_path": str(preproc_path),
        }
        save_checkpoint(state, ckpt_step)
        logger.info(f"finetune step checkpoint saved: {ckpt_step} epoch={epoch} step={step}")

    for epoch in range(start_epoch, int(cfg["training"]["epochs"]) + 1):
        cur_resume_step = resume_step if epoch == start_epoch else 0
        cur_resume_running_loss = resume_running_loss if epoch == start_epoch else 0.0
        cur_resume_step_count = resume_step_count if epoch == start_epoch else 0
        train_metrics = trainer.train_one_epoch(
            train_loader,
            epoch,
            resume_step=cur_resume_step,
            initial_running_loss=cur_resume_running_loss,
            initial_step_count=cur_resume_step_count,
            step_checkpoint_fn=_save_finetune_step_checkpoint if step_checkpoint_every > 0 else None,
            step_checkpoint_every_n_steps=step_checkpoint_every,
        )
        resume_step = 0
        resume_running_loss = 0.0
        resume_step_count = 0
        val_metrics = trainer.evaluate(val_loader, split="val")

        metrics = {**train_metrics, **val_metrics}
        metrics["lr"] = optimizer.param_groups[0]["lr"]
        logger.log_metrics(step=epoch, metrics=metrics)
        logger.info(
            f"epoch={epoch} train_loss={metrics['train_loss']:.6f} "
            f"val_loss={metrics['val_loss']:.6f} val_roc_auc_macro={metrics.get('val_roc_auc_macro', float('nan')):.6f}"
        )

        score = float(metrics.get(monitor_metric, float("nan")))
        score_is_finite = bool(np.isfinite(score))
        if score_is_finite:
            if not np.isfinite(best_score):
                improved = True
            else:
                improved = (score > best_score) if maximize else (score < best_score)
        else:
            improved = False
        # Extremely imbalanced folds may produce NaN AUC (single-class validation).
        # Keep at least one best snapshot so downstream metrics/result files stay usable.
        if not score_is_finite:
            improved = len(best_metrics) == 0

        state = {
            "checkpoint_type": "finetune_epoch",
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "best_score": best_score,
            "best_metrics": best_metrics,
            "early_stop_wait": wait,
            "monitor_metric": monitor_metric,
            "feature_meta": feature_meta,
            "config": cfg,
            "preprocessor_path": str(preproc_path),
        }
        save_checkpoint(state, ckpt_last)

        if improved:
            best_score = score
            best_metrics = metrics
            wait = 0
            state["best_score"] = best_score
            state["best_metrics"] = best_metrics
            state["early_stop_wait"] = wait
            save_checkpoint(state, ckpt_best)
            if score_is_finite:
                logger.info(f"New best epoch={epoch} {monitor_metric}={score:.6f}")
            else:
                logger.info(
                    f"New best epoch={epoch} {monitor_metric}=nan (single-class fold fallback snapshot)"
                )
        else:
            wait += 1
            logger.info(f"No improvement. early_stop_wait={wait}/{patience}")

        if wait >= patience:
            logger.info("Early stopping triggered.")
            break

    if not ckpt_best.exists():
        save_checkpoint(
            {
                "epoch": epoch,
                "checkpoint_type": "finetune_epoch",
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                "best_score": best_score,
                "best_metrics": best_metrics,
                "early_stop_wait": wait,
                "monitor_metric": monitor_metric,
                "feature_meta": feature_meta,
                "config": cfg,
                "preprocessor_path": str(preproc_path),
            },
            ckpt_best,
        )

    logger.close()
    return {
        "fold": int(fold_id),
        "best_score": float(best_score),
        "best_metrics": best_metrics,
        "best_checkpoint": str(ckpt_best),
        "last_checkpoint": str(ckpt_last),
        "preprocessor_path": str(preproc_path),
    }


def aggregate_fold_results(fold_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics_keys = set()
    for r in fold_results:
        metrics_keys.update(r.get("best_metrics", {}).keys())

    summary = {"fold_count": len(fold_results), "metrics": {}}
    for k in sorted(metrics_keys):
        vals = [float(r["best_metrics"].get(k, np.nan)) for r in fold_results]
        arr = np.asarray(vals, dtype=np.float64)
        summary["metrics"][k] = {
            "mean": float(np.nanmean(arr)) if not np.all(np.isnan(arr)) else float("nan"),
            "std": float(np.nanstd(arr)) if not np.all(np.isnan(arr)) else float("nan"),
            "values": [float(x) for x in arr],
        }

    return summary
