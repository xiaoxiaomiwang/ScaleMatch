"""Training kernels used by E3, extracted without the historical CLI."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import amp
from torch.utils.data import DataLoader
from utils.seed import seed_everything
from .config import load_config
from .dataset import SyneriseScaleDataset, synerise_collate_fn
from .losses import build_loss
from .model import SyneriseScaleMatch


def _move_batch(batch: Dict, device: torch.device) -> Dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _indices_hash(indices: np.ndarray) -> str:
    values = np.sort(np.asarray(indices, dtype=np.int64).reshape(-1))
    return hashlib.sha256(values.tobytes()).hexdigest()


def _mask_bucket_dense(x: torch.Tensor, probability: float) -> torch.Tensor:
    if probability <= 0:
        return x
    keep = torch.rand(x.shape[:2], device=x.device) >= probability
    return x * keep.unsqueeze(-1).to(x.dtype)


def _mask_bucket_cat(x: torch.Tensor, probability: float) -> torch.Tensor:
    if probability <= 0:
        return x
    drop = torch.rand(x.shape[:2], device=x.device) < probability
    return x.masked_fill(drop.unsqueeze(-1), 0)


def _mask_semantic(
    codes: torch.Tensor,
    source_mask: torch.Tensor,
    probability: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if probability <= 0:
        return codes, source_mask
    valid = source_mask > 0.5
    drop = (torch.rand(source_mask.shape, device=source_mask.device) < probability) & valid
    masked_codes = codes.masked_fill(drop.unsqueeze(-1), 0)
    masked_source = source_mask.masked_fill(drop, 0.0)
    return masked_codes, masked_source


def build_masked_view(batch: Dict[str, torch.Tensor], cfg: Dict) -> Dict:
    """Create one MBD-v15-style stochastic masked view for Synerise inputs."""

    view = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
        if key != "label"
    }
    view["_is_augmented_view"] = True
    p_dense = float(cfg.get("mask_prob_dense", 0.15))
    p_cat = float(cfg.get("mask_prob_cat", 0.15))
    p_time = float(cfg.get("mask_prob_time", 0.15))
    p_sem = float(cfg.get("mask_prob_semantic", 0.15))
    p_modality = float(cfg.get("mask_prob_modality", 0.10))

    view["macro_dense"] = _mask_bucket_dense(view["macro_dense"], p_dense)
    view["meso_dense"] = _mask_bucket_dense(view["meso_dense"], p_dense)
    view["macro_cat"] = _mask_bucket_cat(view["macro_cat"], p_cat)
    view["meso_cat"] = _mask_bucket_cat(view["meso_cat"], p_cat)
    view["macro_semantic"], view["macro_semantic_mask"] = _mask_semantic(
        view["macro_semantic"], view["macro_semantic_mask"], p_sem
    )
    view["meso_semantic"], view["meso_semantic_mask"] = _mask_semantic(
        view["meso_semantic"], view["meso_semantic_mask"], p_sem
    )

    valid_micro = view["micro_mask"] > 0.5
    if p_cat > 0:
        drop_cat = (torch.rand(valid_micro.shape, device=valid_micro.device) < p_cat) & valid_micro
        for key in (
            "micro_event_type",
            "micro_entity_hash",
            "micro_category",
            "micro_price",
        ):
            view[key] = view[key].masked_fill(drop_cat, 0)
    if p_time > 0:
        drop_time = (torch.rand(valid_micro.shape, device=valid_micro.device) < p_time) & valid_micro
        view["micro_delta_hours"] = view["micro_delta_hours"].masked_fill(drop_time, 0.0)
        view["micro_hour"] = view["micro_hour"].masked_fill(drop_time, 0)
        view["micro_day_of_week"] = view["micro_day_of_week"].masked_fill(drop_time, 0)
    view["micro_semantic"], view["micro_semantic_mask"] = _mask_semantic(
        view["micro_semantic"], view["micro_semantic_mask"], p_sem
    )
    if p_modality > 0:
        drop_modality = (
            torch.rand(valid_micro.shape, device=valid_micro.device) < p_modality
        ) & valid_micro
        for key in ("micro_entity_hash", "micro_category", "micro_price"):
            view[key] = view[key].masked_fill(drop_modality, 0)
        view["micro_semantic"] = view["micro_semantic"].masked_fill(
            drop_modality.unsqueeze(-1), 0
        )
        view["micro_semantic_mask"] = view["micro_semantic_mask"].masked_fill(
            drop_modality, 0.0
        )
    return view


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    if z1.size(0) <= 1:
        return z1.new_zeros(())
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    count = z1.size(0)
    joined = torch.cat([z1, z2], dim=0)
    similarity = joined @ joined.transpose(0, 1)
    similarity = similarity / max(float(temperature), 1e-6)
    diagonal = torch.eye(2 * count, device=joined.device, dtype=torch.bool)
    similarity = similarity.masked_fill(diagonal, torch.finfo(similarity.dtype).min)
    target = (torch.arange(2 * count, device=joined.device) + count) % (2 * count)
    return F.cross_entropy(similarity, target)


def hard_negative_ranking_loss(
    logits: torch.Tensor, targets: torch.Tensor, topk: int, margin: float = 0.0
) -> torch.Tensor:
    """Pair each positive label with the highest-scoring negative labels."""
    negative_logits = logits.masked_fill(targets > 0.5, torch.finfo(logits.dtype).min)
    k = min(max(1, int(topk)), max(1, logits.size(1) - 1))
    hard_negatives = negative_logits.topk(k, dim=1).values
    pair_loss = F.softplus(hard_negatives.unsqueeze(1) - logits.unsqueeze(2) + margin)
    positive_mask = (targets > 0.5).unsqueeze(2).expand_as(pair_loss)
    if not bool(positive_mask.any()):
        return logits.new_zeros(())
    return pair_loss.masked_select(positive_mask).mean()


def _build_scheduler(section: Dict, optimizer, loader_len: int):
    scheduler_cfg = section.get("scheduler", {})
    if not bool(scheduler_cfg.get("use", True)):
        return None
    grad_accum = max(1, int(section.get("grad_accum_steps", 1)))
    updates_per_epoch = max(1, math.ceil(max(1, loader_len) / grad_accum))
    total_updates = max(1, int(section.get("epochs", 1)) * updates_per_epoch)
    warmup_updates = max(
        0, int(scheduler_cfg.get("warmup_epochs", 0)) * updates_per_epoch
    )
    base_lr = float(section["lr"])
    min_ratio = min(1.0, float(scheduler_cfg.get("min_lr", 1e-5)) / base_lr)

    def lr_lambda(step: int) -> float:
        if warmup_updates > 0 and step < warmup_updates:
            return max(1e-8, float(step + 1) / float(warmup_updates))
        progress = float(step - warmup_updates) / max(1, total_updates - warmup_updates)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _pretrain_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer,
    scheduler,
    scaler,
    device: torch.device,
    cfg: Dict,
    mixed_precision: bool,
    max_batches: int,
    train: bool,
) -> Dict[str, float]:
    model.train(train)
    running = {"loss": 0.0, "contrastive": 0.0, "reconstruction": 0.0, "alignment": 0.0, "prototype": 0.0}
    steps = 0
    grad_accum = max(1, int(cfg.get("grad_accum_steps", 1)))
    if train:
        optimizer.zero_grad(set_to_none=True)
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for step, raw_batch in enumerate(loader, start=1):
            if max_batches > 0 and step > max_batches:
                break
            batch = _move_batch(raw_batch, device)
            batch.pop("label", None)
            view1 = build_masked_view(batch, cfg)
            view2 = build_masked_view(batch, cfg)
            with amp.autocast(
                device_type="cuda" if device.type == "cuda" else "cpu",
                enabled=mixed_precision and device.type == "cuda",
            ):
                with torch.no_grad():
                    clean = model(batch)["task_repr"].detach()
                output1 = model(view1)
                output2 = model(view2)
                z1, z2 = output1["task_repr"], output2["task_repr"]
                contrastive = nt_xent(z1, z2, float(cfg.get("temperature", 0.2)))
                reconstruction = 0.5 * (
                    F.mse_loss(z1, clean) + F.mse_loss(z2, clean)
                )
                summary1 = output1["task_repr_summary"]
                summary2 = output2["task_repr_summary"]
                alignment = 0.5 * (
                    (1.0 - F.cosine_similarity(z1, summary1, dim=-1)).mean()
                    + (1.0 - F.cosine_similarity(z2, summary2, dim=-1)).mean()
                )
                prototype = z1.new_zeros(())
                if bool(cfg.get("include_model_aux_loss", True)):
                    prototype = 0.5 * (output1["aux_loss"] + output2["aux_loss"])
                loss = (
                    float(cfg.get("weight_contrastive", 1.0)) * contrastive
                    + float(cfg.get("weight_reconstruction", 1.0)) * reconstruction
                    + float(cfg.get("weight_alignment", 0.2)) * alignment
                    + prototype
                )
            if train:
                scaler.scale(loss / grad_accum).backward()
                should_step = (
                    step % grad_accum == 0
                    or step == len(loader)
                    or (max_batches > 0 and step == max_batches)
                )
                if should_step:
                    grad_clip = float(cfg.get("grad_clip_norm", 1.0))
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
            for key, value in (
                ("loss", loss),
                ("contrastive", contrastive),
                ("reconstruction", reconstruction),
                ("alignment", alignment),
                ("prototype", prototype),
            ):
                running[key] += float(value.detach().item())
            steps += 1
    return {key: value / max(1, steps) for key, value in running.items()}


def _finetune_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scheduler,
    scaler,
    device,
    section: Dict,
    mixed_precision: bool,
    max_batches: int,
    epoch: int,
    ema_model,
    ema_start_epoch: int,
) -> Dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "classification": 0.0, "prototype": 0.0, "ranking": 0.0}
    steps = 0
    grad_accum = max(1, int(section.get("grad_accum_steps", 1)))
    optimizer.zero_grad(set_to_none=True)
    for step, raw_batch in enumerate(loader, start=1):
        if max_batches > 0 and step > max_batches:
            break
        batch = _move_batch(raw_batch, device)
        with amp.autocast(
            device_type="cuda" if device.type == "cuda" else "cpu",
            enabled=mixed_precision and device.type == "cuda",
        ):
            output = model(batch)
            classification = criterion(output["logits"], batch["label"])
            prototype = output["aux_loss"]
            ranking_cfg = section.get("ranking_loss", {})
            ranking = output["logits"].new_zeros(())
            ranking_weight = float(ranking_cfg.get("weight", 0.0))
            if bool(ranking_cfg.get("enabled", False)) and ranking_weight > 0:
                ranking = hard_negative_ranking_loss(
                    output["logits"], batch["label"],
                    int(ranking_cfg.get("hard_negative_topk", 10)),
                    float(ranking_cfg.get("margin", 0.0)),
                )
            loss = classification + prototype + ranking_weight * ranking
        scaler.scale(loss / grad_accum).backward()
        should_step = (
            step % grad_accum == 0
            or step == len(loader)
            or (max_batches > 0 and step == max_batches)
        )
        if should_step:
            grad_clip = float(section.get("grad_clip_norm", 1.0))
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if ema_model is not None and epoch >= ema_start_epoch:
                ema_model.update_parameters(model)
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()
        totals["loss"] += float(loss.detach().item())
        totals["classification"] += float(classification.detach().item())
        totals["prototype"] += float(prototype.detach().item())
        totals["ranking"] += float(ranking.detach().item())
        steps += 1
    return {key: value / max(1, steps) for key, value in totals.items()}


def _load_prototype_embeddings(path: Path) -> Dict[str, np.ndarray]:
    pack = np.load(path, allow_pickle=False)
    return {
        scale: np.asarray(pack[scale], dtype=np.float32)
        for scale in ("macro", "meso")
    }
