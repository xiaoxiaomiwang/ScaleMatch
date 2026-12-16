from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import amp

from training.engine import (
    _cache_has_complete_batches,
    _new_preprocessor,
    _prepare_fold_targets,
    aggregate_fold_results,
    build_fold_datasets,
    create_dataloaders,
    load_tables,
    train_one_fold,
)
from utils.io import ensure_dir, load_checkpoint, load_json, save_checkpoint, save_json, load_yaml, resolve_device
from utils.logger import ExperimentLogger
from utils.model_factory import build_model, get_model_version
from utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pretraining + finetuning pipeline")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    return parser.parse_args()


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if (
                k.endswith("cat")
                or k.endswith("_input_ids")
                or k.endswith("_attention_mask")
                or k.endswith("_token_count")
            ):
                out[k] = v.to(device, non_blocking=True).long()
            else:
                out[k] = v.to(device, non_blocking=True).float()
        else:
            out[k] = v
    return out


def _mask_dense(x: torch.Tensor, mask: torch.Tensor, p: float) -> torch.Tensor:
    if p <= 0:
        return x
    keep = (torch.rand(x.size(0), x.size(1), 1, device=x.device) > p).float()
    keep = keep * mask.unsqueeze(-1)
    return x * keep


def _mask_cat(x: torch.Tensor, mask: torch.Tensor, p: float) -> torch.Tensor:
    if p <= 0:
        return x
    drop = (torch.rand(x.size(0), x.size(1), 1, device=x.device) < p) & (mask.unsqueeze(-1) > 0.5)
    y = x.clone()
    y[drop.expand_as(y)] = 0
    return y


def _build_view(batch: Dict[str, torch.Tensor], cfg: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    v = {k: val.clone() if isinstance(val, torch.Tensor) else val for k, val in batch.items()}
    v["_is_augmented_view"] = True
    mask_pd = float(cfg.get("mask_prob_dense", 0.15))
    mask_pc = float(cfg.get("mask_prob_cat", 0.15))
    mask_pt = float(cfg.get("mask_prob_time", 0.15))
    mask_pm = float(cfg.get("mask_prob_modality", 0.10))

    v["macro_dense"] = _mask_dense(v["macro_dense"], v["macro_mask"], mask_pd)
    v["meso_dense"] = _mask_dense(v["meso_dense"], v["meso_mask"], mask_pd)
    v["micro_trx_dense"] = _mask_dense(v["micro_trx_dense"], v["micro_mask"], mask_pd)
    v["micro_time_feat"] = _mask_dense(v["micro_time_feat"], v["micro_mask"], mask_pt)

    v["macro_cat"] = _mask_cat(v["macro_cat"], v["macro_mask"], mask_pc)
    v["meso_cat"] = _mask_cat(v["meso_cat"], v["meso_mask"], mask_pc)
    v["micro_trx_cat"] = _mask_cat(v["micro_trx_cat"], v["micro_mask"], mask_pc)
    v["micro_geo_cat"] = _mask_cat(v["micro_geo_cat"], v["micro_mask"], mask_pc)

    if mask_pm > 0:
        drop = (torch.rand(v["micro_modality"].shape, device=v["micro_modality"].device) < mask_pm) & (
            v["micro_mask"] > 0.5
        )
        v["micro_modality"] = v["micro_modality"].clone()
        v["micro_modality"][drop] = 0.0

    return v


def _nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    if z1.size(0) <= 1:
        return torch.tensor(0.0, device=z1.device, dtype=z1.dtype)
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    n = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # [2N, D]
    sim = torch.matmul(z, z.transpose(0, 1)) / max(float(temperature), 1e-6)
    eye = torch.eye(2 * n, device=z.device, dtype=torch.bool)
    neg_inf = torch.finfo(sim.dtype).min
    sim = sim.masked_fill(eye, neg_inf)
    labels = torch.arange(2 * n, device=z.device)
    labels = (labels + n) % (2 * n)
    return F.cross_entropy(sim, labels)


def _pretrain_one_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    cfg: Dict[str, Any],
    mixed_precision: bool,
    grad_clip_norm: float,
    logger=None,
    epoch: int = 0,
    resume_step: int = 0,
    initial_running: Dict[str, float] | None = None,
    initial_step_count: int = 0,
    step_checkpoint_path: Path | None = None,
    checkpoint_state_fn=None,
) -> Tuple[float, float, float, float]:
    model.train()
    running = {"loss": 0.0, "con": 0.0, "rec": 0.0, "align": 0.0}
    if initial_running:
        for k in running:
            running[k] = float(initial_running.get(k, running[k]))
    step_count = int(initial_step_count)
    scaler = amp.GradScaler("cuda", enabled=(mixed_precision and device.type == "cuda"))
    autocast_dev = "cuda" if device.type == "cuda" else "cpu"

    temp = float(cfg.get("temperature", 0.2))
    w_con = float(cfg.get("weight_contrastive", 1.0))
    w_rec = float(cfg.get("weight_reconstruction", 1.0))
    w_align = float(cfg.get("weight_alignment", 0.2))
    include_model_aux = bool(cfg.get("include_model_aux_loss", False))
    grad_accum_steps = max(1, int(cfg.get("grad_accum_steps", 1)))
    max_train_steps = int(cfg.get("max_train_steps", 0))
    log_every_n_steps = int(cfg.get("log_every_n_steps", 0) or 0)
    ckpt_every_n_steps = int(cfg.get("step_checkpoint_every_n_steps", 0) or 0)
    total_steps = len(loader)
    epoch_t0 = time.time()

    optimizer.zero_grad(set_to_none=True)
    for step, raw_batch in enumerate(loader, start=1):
        if max_train_steps > 0 and step > max_train_steps:
            break
        if resume_step > 0 and step <= resume_step:
            if logger is not None and log_every_n_steps > 0 and step % log_every_n_steps == 0:
                logger.info(f"pretrain epoch={epoch} resume skip step={step}/{total_steps}")
            continue
        batch = _move_batch(raw_batch, device)
        v1 = _build_view(batch, cfg)
        v2 = _build_view(batch, cfg)

        with amp.autocast(device_type=autocast_dev, enabled=(mixed_precision and device.type == "cuda")):
            with torch.no_grad():
                tgt = model(batch)["task_repr"].detach()

            out1 = model(v1)
            out2 = model(v2)
            z1 = out1["task_repr"]
            z2 = out2["task_repr"]

            l_con = _nt_xent(z1, z2, temperature=temp)
            l_rec = 0.5 * (F.mse_loss(z1, tgt) + F.mse_loss(z2, tgt))

            s1 = out1.get("task_repr_summary", z1)
            s2 = out2.get("task_repr_summary", z2)
            l_align = 0.5 * ((1.0 - F.cosine_similarity(z1, s1, dim=-1)).mean() + (1.0 - F.cosine_similarity(z2, s2, dim=-1)).mean())

            loss = w_con * l_con + w_rec * l_rec + w_align * l_align
            if include_model_aux:
                aux1 = out1.get("aux_loss")
                aux2 = out2.get("aux_loss")
                if isinstance(aux1, torch.Tensor) and isinstance(aux2, torch.Tensor):
                    loss = loss + 0.5 * (aux1 + aux2)

        loss_scaled = loss / float(grad_accum_steps)
        scaler.scale(loss_scaled).backward()
        should_step = (step % grad_accum_steps == 0) or (step == len(loader))
        if should_step:
            if grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        running["loss"] += float(loss.item())
        running["con"] += float(l_con.item())
        running["rec"] += float(l_rec.item())
        running["align"] += float(l_align.item())
        step_count += 1

        if logger is not None and log_every_n_steps > 0 and step % log_every_n_steps == 0:
            elapsed = time.time() - epoch_t0
            speed = float(step_count) / max(1e-6, elapsed)
            lr = float(optimizer.param_groups[0]["lr"])
            logger.info(
                f"pretrain epoch={epoch} step={step}/{total_steps} "
                f"loss={running['loss'] / max(1, step_count):.6f} "
                f"con={running['con'] / max(1, step_count):.6f} "
                f"rec={running['rec'] / max(1, step_count):.6f} "
                f"align={running['align'] / max(1, step_count):.6f} "
                f"lr={lr:.6g} speed={speed:.2f} batch/s"
            )

        if (
            step_checkpoint_path is not None
            and checkpoint_state_fn is not None
            and ckpt_every_n_steps > 0
            and should_step
            and step % ckpt_every_n_steps == 0
        ):
            state = checkpoint_state_fn(
                epoch=epoch,
                step=step,
                running=dict(running),
                step_count=int(step_count),
            )
            save_checkpoint(state, step_checkpoint_path)
            if logger is not None:
                logger.info(f"pretrain step checkpoint saved: {step_checkpoint_path} epoch={epoch} step={step}")

    denom = max(1, step_count)
    return (
        running["loss"] / denom,
        running["con"] / denom,
        running["rec"] / denom,
        running["align"] / denom,
    )


@torch.no_grad()
def _pretrain_eval(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    cfg: Dict[str, Any],
    mixed_precision: bool,
) -> Tuple[float, float, float, float]:
    model.eval()
    running = {"loss": 0.0, "con": 0.0, "rec": 0.0, "align": 0.0}
    step_count = 0
    autocast_dev = "cuda" if device.type == "cuda" else "cpu"

    temp = float(cfg.get("temperature", 0.2))
    w_con = float(cfg.get("weight_contrastive", 1.0))
    w_rec = float(cfg.get("weight_reconstruction", 1.0))
    w_align = float(cfg.get("weight_alignment", 0.2))
    include_model_aux = bool(cfg.get("include_model_aux_loss", False))
    max_val_steps = int(cfg.get("max_val_steps", 0))

    for step, raw_batch in enumerate(loader, start=1):
        if max_val_steps > 0 and step > max_val_steps:
            break
        batch = _move_batch(raw_batch, device)
        v1 = _build_view(batch, cfg)
        v2 = _build_view(batch, cfg)

        with amp.autocast(device_type=autocast_dev, enabled=(mixed_precision and device.type == "cuda")):
            tgt = model(batch)["task_repr"].detach()
            out1 = model(v1)
            out2 = model(v2)
            z1 = out1["task_repr"]
            z2 = out2["task_repr"]

            l_con = _nt_xent(z1, z2, temperature=temp)
            l_rec = 0.5 * (F.mse_loss(z1, tgt) + F.mse_loss(z2, tgt))
            s1 = out1.get("task_repr_summary", z1)
            s2 = out2.get("task_repr_summary", z2)
            l_align = 0.5 * ((1.0 - F.cosine_similarity(z1, s1, dim=-1)).mean() + (1.0 - F.cosine_similarity(z2, s2, dim=-1)).mean())
            loss = w_con * l_con + w_rec * l_rec + w_align * l_align
            if include_model_aux:
                aux1 = out1.get("aux_loss")
                aux2 = out2.get("aux_loss")
                if isinstance(aux1, torch.Tensor) and isinstance(aux2, torch.Tensor):
                    loss = loss + 0.5 * (aux1 + aux2)

        running["loss"] += float(loss.item())
        running["con"] += float(l_con.item())
        running["rec"] += float(l_rec.item())
        running["align"] += float(l_align.item())
        step_count += 1

    denom = max(1, step_count)
    return (
        running["loss"] / denom,
        running["con"] / denom,
        running["rec"] / denom,
        running["align"] / denom,
    )


def _build_scheduler(cfg: Dict[str, Any], optimizer, train_loader_len: int):
    scfg = cfg.get("scheduler", {})
    if not bool(scfg.get("use", True)):
        return None
    epochs = int(cfg.get("epochs", 1))
    grad_accum_steps = max(1, int(cfg.get("grad_accum_steps", 1)))
    steps_per_epoch = (max(1, train_loader_len) + grad_accum_steps - 1) // grad_accum_steps
    total_steps = max(1, epochs * steps_per_epoch)
    min_lr = float(scfg.get("min_lr", 1e-5))
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=min_lr)


def _split_train_internal_val_by_client(
    train_df,
    cfg: Dict[str, Any],
    fold_id: int,
    ratio: float,
) -> Tuple[Any, Any]:
    if ratio <= 0.0 or ratio >= 1.0:
        raise ValueError(f"pretraining.internal_val_ratio must be in (0,1), got {ratio}")

    f_targets = cfg["data"]["fields"]["targets"]
    client_col = f_targets["client_id"]
    clients = train_df[client_col].astype(str).drop_duplicates().to_numpy()
    n_clients = int(len(clients))
    if n_clients < 2:
        raise ValueError(f"Not enough unique train clients for internal split: {n_clients}")

    n_val_clients = int(round(n_clients * ratio))
    n_val_clients = max(1, min(n_clients - 1, n_val_clients))

    seed = int(cfg["experiment"].get("seed", 42)) + int(fold_id) * 1009 + 17
    rng = np.random.default_rng(seed)
    chosen = rng.choice(clients, size=n_val_clients, replace=False)
    val_clients = set(str(x) for x in chosen.tolist())

    client_series = train_df[client_col].astype(str)
    val_mask = client_series.isin(val_clients)
    pre_val_df = train_df[val_mask].reset_index(drop=True)
    pre_train_df = train_df[~val_mask].reset_index(drop=True)

    train_clients = set(pre_train_df[client_col].astype(str).drop_duplicates().tolist())
    preval_clients = set(pre_val_df[client_col].astype(str).drop_duplicates().tolist())
    overlap = train_clients.intersection(preval_clients)
    if overlap:
        raise RuntimeError(f"Internal pretrain split leakage: overlap clients={len(overlap)}")
    if len(pre_train_df) == 0 or len(pre_val_df) == 0:
        raise RuntimeError("Internal pretrain split produced empty train/val subset")

    return pre_train_df, pre_val_df


def _build_pretrain_datasets_strict(
    cfg: Dict[str, Any],
    bundle,
    fold_id: int,
    logger: ExperimentLogger,
):
    pre_cfg = cfg.get("pretraining", {})
    ratio = float(pre_cfg.get("internal_val_ratio", 0.10))

    train_df, _ = _prepare_fold_targets(cfg, bundle.targets, fold_id)
    pre_train_df, pre_val_df = _split_train_internal_val_by_client(train_df, cfg, fold_id, ratio=ratio)

    f_targets = cfg["data"]["fields"]["targets"]
    client_col = f_targets["client_id"]
    train_clients = pre_train_df[client_col].astype(str).nunique()
    preval_clients = pre_val_df[client_col].astype(str).nunique()
    logger.info(
        "Strict pretrain isolation: internal split from train fold only "
        f"(pretrain_train_rows={len(pre_train_df)}, pretrain_val_rows={len(pre_val_df)}, "
        f"pretrain_train_clients={train_clients}, pretrain_val_clients={preval_clients}, ratio={ratio:.4f})"
    )

    cache_cfg = cfg["data"]["cache"]
    use_cache = bool(cache_cfg.get("enabled", True))
    rebuild = bool(cache_cfg.get("rebuild", False))
    resume_partial = bool(cache_cfg.get("resume_partial", True))
    source_experiment_name = str(cache_cfg.get("source_experiment_name", "") or "").strip()
    cache_experiment_name = source_experiment_name or cfg["experiment"]["name"]
    cache_root = Path(cfg["data"]["cache"]["dir"]) / cache_experiment_name / f"fold_{fold_id}" / "pretrain_internal"
    train_cache_dir = cache_root / "feature_cache" / "train"
    val_cache_dir = cache_root / "feature_cache" / "val"

    from data.feature_builder_batch import build_samples_with_cache
    from data.feature_builder_batch import load_all_batches_streaming

    if source_experiment_name:
        train_ok = _cache_has_complete_batches(train_cache_dir, int(len(pre_train_df)))
        val_ok = _cache_has_complete_batches(val_cache_dir, int(len(pre_val_df)))
        logger.info(
            f"Strict pretrain source cache: source={source_experiment_name} "
            f"train_ok={train_ok} val_ok={val_ok} root={cache_root}"
        )
        if not train_ok or not val_ok:
            raise FileNotFoundError(
                "source_experiment_name is set, but source pretrain_internal cache is incomplete. "
                f"train_ok={train_ok} val_ok={val_ok} root={cache_root}"
            )
        train_raw_gen = load_all_batches_streaming(str(train_cache_dir))
    else:
        train_raw_gen = build_samples_with_cache(
            cfg,
            bundle,
            pre_train_df,
            cache_dir=str(train_cache_dir),
            use_cache=use_cache and not rebuild,
            batch_size=10000,
            return_generator=True,
            resume_partial=resume_partial,
        )
        _ = build_samples_with_cache(
            cfg,
            bundle,
            pre_val_df,
            cache_dir=str(val_cache_dir),
            use_cache=use_cache and not rebuild,
            batch_size=10000,
            return_generator=True,
            resume_partial=resume_partial,
        )

    cfg["_active_fold_id"] = int(fold_id)
    model_version = str(get_model_version(cfg)).lower()
    source_preprocessor_path = cache_root / "preprocessor.pkl"
    if source_experiment_name and model_version == "scalematch" and source_preprocessor_path.exists():
        from data.preprocess import FoldPreprocessor
        from data.preprocess_semantic import SemanticFoldPreprocessor as ProtoPreprocessor

        source_preprocessor = FoldPreprocessor.load(source_preprocessor_path)
        preprocessor = ProtoPreprocessor.from_existing(source_preprocessor, cfg, int(fold_id))
        logger.info(
            f"Strict pretrain isolation: load ScaleMatch preprocessor state from source pretrain cache "
            f"{source_preprocessor_path}"
        )
    else:
        preprocessor = _new_preprocessor(cfg)
        logger.info("Strict pretrain isolation: fitting preprocessor on pretrain_train only")
        preprocessor.fit(train_raw_gen)
    if hasattr(preprocessor, "set_fold_id"):
        preprocessor.set_fold_id(int(fold_id))
    feature_meta = preprocessor.feature_meta()
    if str(get_model_version(cfg)).lower() == "scalematch":
        from data.llm_semantic_proto_cache import ensure_llm_semantic_proto_cache as ensure_proto_cache

        proto_meta = ensure_proto_cache(cfg, fold_id, train_cache_dir, val_cache_dir, logger=logger)
        feature_meta = dict(feature_meta)
        feature_meta["semantic_proto"] = dict(proto_meta)

    return str(train_cache_dir), str(val_cache_dir), preprocessor, feature_meta, pre_train_df, pre_val_df


def pretrain_one_fold(
    cfg: Dict[str, Any],
    bundle,
    fold_id: int,
    output_root: Path,
    device: torch.device,
) -> Tuple[str, str]:
    pre_cfg = cfg.get("pretraining", {})
    if not bool(pre_cfg.get("enabled", True)):
        return "", ""

    fold_dir = output_root / f"fold_{fold_id}" / "pretrain"
    ensure_dir(fold_dir)
    logger = ExperimentLogger(
        log_dir=fold_dir,
        level=cfg["logging"].get("level", "INFO"),
        use_tensorboard=bool(cfg["logging"].get("use_tensorboard", True)),
        use_csv=bool(cfg["logging"].get("use_csv", True)),
    )
    logger.info(f"===== Pretrain Fold {fold_id} =====")
    model_version = get_model_version(cfg)
    strict_isolation = bool(pre_cfg.get("strict_isolation", False)) or (model_version == "scalematch")
    if strict_isolation:
        train_cache_dir, val_cache_dir, preprocessor, feature_meta, train_df, val_df = _build_pretrain_datasets_strict(
            cfg, bundle, fold_id, logger
        )
    else:
        train_cache_dir, val_cache_dir, preprocessor, feature_meta, train_df, val_df = build_fold_datasets(
            cfg, bundle, fold_id, logger
        )

    # Persist the pretrain feature-space definition for finetune reuse.
    preproc_path = fold_dir / "preprocessor.pkl"
    pre_feat_meta_path = fold_dir / "feature_meta.json"
    preprocessor.save(preproc_path)
    save_json(feature_meta, pre_feat_meta_path)
    train_loader, val_loader = create_dataloaders(
        cfg=cfg,
        train_cache_dir=train_cache_dir,
        val_cache_dir=val_cache_dir,
        preprocessor=preprocessor,
        train_size=len(train_df),
        val_size=len(val_df),
        logger=logger,
    )

    logger.info(f"Using model version for pretraining: {model_version}")
    logger.info(f"Pretraining selection set source: {'train-internal' if strict_isolation else 'outer-val'}")
    model = build_model(cfg, feature_meta).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(pre_cfg.get("lr", cfg["training"]["lr"])),
        weight_decay=float(pre_cfg.get("weight_decay", cfg["training"].get("weight_decay", 1e-4))),
    )
    scheduler = _build_scheduler(pre_cfg, optimizer, len(train_loader))
    grad_clip_norm = float(pre_cfg.get("grad_clip_norm", cfg["training"].get("grad_clip_norm", 1.0)))
    mixed_precision = bool(cfg["experiment"].get("mixed_precision", True))
    epochs = int(pre_cfg.get("epochs", 1))

    best_val = float("inf")
    best_ckpt = fold_dir / "best_pretrain.pt"
    last_ckpt = fold_dir / "last_pretrain.pt"
    step_ckpt = fold_dir / "last_pretrain_step.pt"
    start_epoch = 1
    resume_step = 0
    resume_running = None
    resume_step_count = 0

    # Pretrain resume: explicit checkpoint has highest priority;
    # otherwise optionally auto-resume from the newest epoch/step checkpoint.
    resume_ckpt = str(pre_cfg.get("resume_checkpoint", "") or "").strip()
    auto_resume = bool(pre_cfg.get("auto_resume", True))
    if resume_ckpt:
        resume_path = Path(resume_ckpt)
    elif auto_resume:
        candidates = [p for p in [last_ckpt, step_ckpt] if p.exists()]
        resume_path = max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None
    else:
        resume_path = None

    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Pretrain resume checkpoint not found: {resume_path}")
        st = load_checkpoint(resume_path, map_location=device)
        model.load_state_dict(st["model_state"])
        if "optimizer_state" in st and st["optimizer_state"] is not None:
            optimizer.load_state_dict(st["optimizer_state"])
        if scheduler is not None and st.get("scheduler_state") is not None:
            scheduler.load_state_dict(st["scheduler_state"])
        checkpoint_type = str(st.get("checkpoint_type", "pretrain_epoch"))
        if checkpoint_type == "pretrain_step":
            start_epoch = int(st.get("epoch", 1))
            resume_step = int(st.get("step", 0))
            resume_running = st.get("running")
            resume_step_count = int(st.get("step_count", 0) or 0)
        else:
            start_epoch = int(st.get("epoch", 0)) + 1
        best_val = float(st.get("best_pretrain_val", st.get("pretrain_val_loss", best_val)))
        logger.info(
            f"Resumed pretrain from {resume_path}, checkpoint_type={checkpoint_type}, "
            f"start_epoch={start_epoch}, resume_step={resume_step}, best_val={best_val:.6f}"
        )

    if start_epoch > epochs:
        logger.info(
            f"Pretrain already finished for fold={fold_id} (start_epoch={start_epoch} > epochs={epochs}); skip."
        )
        logger.close()
        if best_ckpt.exists():
            return str(best_ckpt), str(preproc_path)
        if last_ckpt.exists():
            return str(last_ckpt), str(preproc_path)
        return "", str(preproc_path)
    def _make_pretrain_step_state(epoch: int, step: int, running: Dict[str, float], step_count: int) -> Dict[str, Any]:
        return {
            "checkpoint_type": "pretrain_step",
            "epoch": int(epoch),
            "step": int(step),
            "running": running,
            "step_count": int(step_count),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "feature_meta": feature_meta,
            "config": cfg,
            "fold_id": fold_id,
            "best_pretrain_val": best_val,
        }

    for epoch in range(start_epoch, epochs + 1):
        cur_resume_step = resume_step if epoch == start_epoch else 0
        cur_resume_running = resume_running if epoch == start_epoch else None
        cur_resume_step_count = resume_step_count if epoch == start_epoch else 0
        tr = _pretrain_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            pre_cfg,
            mixed_precision,
            grad_clip_norm,
            logger=logger,
            epoch=epoch,
            resume_step=cur_resume_step,
            initial_running=cur_resume_running,
            initial_step_count=cur_resume_step_count,
            step_checkpoint_path=step_ckpt,
            checkpoint_state_fn=_make_pretrain_step_state,
        )
        resume_step = 0
        resume_running = None
        resume_step_count = 0
        va = _pretrain_eval(model, val_loader, device, pre_cfg, mixed_precision)
        logger.info(
            f"pretrain epoch={epoch} train_loss={tr[0]:.6f} val_loss={va[0]:.6f} "
            f"train_con={tr[1]:.6f} val_con={va[1]:.6f}"
        )
        logger.log_metrics(
            step=epoch,
            metrics={
                "pretrain_train_loss": tr[0],
                "pretrain_train_contrastive": tr[1],
                "pretrain_train_reconstruction": tr[2],
                "pretrain_train_alignment": tr[3],
                "pretrain_val_loss": va[0],
                "pretrain_val_contrastive": va[1],
                "pretrain_val_reconstruction": va[2],
                "pretrain_val_alignment": va[3],
                "pretrain_lr": optimizer.param_groups[0]["lr"],
            },
        )

        state = {
            "checkpoint_type": "pretrain_epoch",
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "feature_meta": feature_meta,
            "config": cfg,
            "fold_id": fold_id,
            "pretrain_val_loss": va[0],
            "best_pretrain_val": best_val,
        }
        save_checkpoint(state, last_ckpt)

        if va[0] < best_val:
            best_val = va[0]
            state["best_pretrain_val"] = best_val
            save_checkpoint(state, best_ckpt)
            logger.info(f"New best pretrain epoch={epoch} val_loss={va[0]:.6f}")

    logger.close()
    return str(best_ckpt), str(preproc_path)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    if args.output_dir:
        cfg["experiment"]["output_dir"] = args.output_dir

    seed_everything(int(cfg["experiment"].get("seed", 42)))
    device = resolve_device(cfg["experiment"].get("device", "cuda"))
    output_root = ensure_dir(Path(cfg["experiment"]["output_dir"]) / cfg["experiment"]["name"])
    save_json(cfg, output_root / "resolved_config.json")

    bundle = load_tables(cfg)
    if args.folds is not None and len(args.folds) > 0:
        folds = [int(x) for x in args.folds]
    else:
        folds = [int(x) for x in cfg["training"].get("folds", [0])]

    pipeline_cfg = cfg.get("pipeline", {})
    skip_completed_folds = bool(pipeline_cfg.get("skip_completed_folds", True))

    fold_results = []
    for fold_id in folds:
        fold_dir = output_root / f"fold_{fold_id}"
        result_path = fold_dir / "result.json"
        if skip_completed_folds and result_path.exists():
            try:
                old = load_json(result_path)
                fold_results.append(old)
                print(f"[INFO] skip completed fold={fold_id} (result exists: {result_path})")
                continue
            except Exception:
                pass

        pre_ckpt, pre_preproc = pretrain_one_fold(cfg, bundle, fold_id, output_root, device)
        cfg_ft = copy.deepcopy(cfg)
        cfg_ft.setdefault("training", {})
        if pre_ckpt:
            cfg_ft["training"]["init_model_checkpoint"] = pre_ckpt
            cfg_ft["training"]["init_model_strict"] = True
        if pre_preproc and str(get_model_version(cfg_ft)).lower() == "scalematch":
            cfg_ft["training"]["shared_preprocessor_path"] = pre_preproc
        # Finetune auto-resume from fold local last.pt when resume_checkpoint is not explicitly set.
        resume_ckpt = str(cfg_ft.get("training", {}).get("resume_checkpoint", "") or "").strip()
        auto_resume_ft = bool(cfg_ft.get("training", {}).get("auto_resume", True))
        fold_last_ckpt = fold_dir / "last.pt"
        fold_step_ckpt = fold_dir / "last_step.pt"
        if (not resume_ckpt) and auto_resume_ft:
            candidates = [p for p in [fold_last_ckpt, fold_step_ckpt] if p.exists()]
            if candidates:
                cfg_ft["training"]["resume_checkpoint"] = str(max(candidates, key=lambda p: p.stat().st_mtime))
        r = train_one_fold(cfg_ft, bundle, fold_id=fold_id, output_root=output_root, device=device)
        r["pretrain_checkpoint"] = pre_ckpt
        r["shared_preprocessor_path"] = pre_preproc
        fold_results.append(r)
        save_json(r, output_root / f"fold_{fold_id}" / "result.json")

    summary = aggregate_fold_results(fold_results)
    save_json(summary, output_root / "cv_summary.json")
    save_json({"fold_results": fold_results}, output_root / "cv_results.json")

    print("Pretrain + Finetune finished.")
    print(f"Output directory: {output_root}")
    summary_metrics = summary.get("metrics", {})
    for key in [
        "val_roc_auc_macro",
        "val_pr_auc_macro",
        "val_f1_macro",
        "val_mcc_macro",
        "val_balanced_acc_macro",
        "val_logloss_macro",
        "val_brier_macro",
        "val_ece_macro",
        "val_top_decile_lift_macro",
    ]:
        if key in summary_metrics:
            m = summary_metrics[key]
            print(f"{key} mean={m['mean']:.6f} std={m['std']:.6f}")


if __name__ == "__main__":
    main()
