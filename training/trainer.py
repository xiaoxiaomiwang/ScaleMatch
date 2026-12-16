from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch import amp

from .metrics import compute_multilabel_metrics


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        device: torch.device,
        target_names: List[str],
        mixed_precision: bool,
        grad_clip_norm: float,
        logger,
        log_every_n_steps: int = 50,
        grad_accum_steps: int = 1,
        metrics_config: Optional[Dict[str, Any]] = None,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.target_names = target_names
        self.mixed_precision = mixed_precision and (device.type == "cuda")
        self.grad_clip_norm = grad_clip_norm
        self.logger = logger
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.metrics_config = metrics_config or {}
        self.autocast_device_type = "cuda" if device.type == "cuda" else "cpu"

        self.scaler = amp.GradScaler(self.autocast_device_type, enabled=self.mixed_precision)

    def _move_batch(self, batch: Dict) -> Dict:
        out = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                if (
                    k.endswith("cat")
                    or k.endswith("_input_ids")
                    or k.endswith("_attention_mask")
                    or k.endswith("_token_count")
                ):
                    out[k] = v.to(self.device, non_blocking=True).long()
                else:
                    out[k] = v.to(self.device, non_blocking=True).float()
            else:
                out[k] = v
        return out

    def train_one_epoch(
        self,
        loader,
        epoch: int,
        resume_step: int = 0,
        initial_running_loss: float = 0.0,
        initial_step_count: int = 0,
        step_checkpoint_fn=None,
        step_checkpoint_every_n_steps: int = 0,
    ) -> Dict[str, float]:
        self.model.train()

        all_true, all_prob = [], []
        running_loss = float(initial_running_loss)
        step_count = int(initial_step_count)
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader, start=1):
            if resume_step > 0 and step <= resume_step:
                if step % self.log_every_n_steps == 0:
                    self.logger.info(f"epoch={epoch} resume skip step={step}/{len(loader)}")
                continue
            batch = self._move_batch(batch)
            y = batch["label"]

            with amp.autocast(device_type=self.autocast_device_type, enabled=self.mixed_precision):
                out = self.model(batch)
                logits = out["logits"]
                loss = self.criterion(logits, y)
                aux_loss = out.get("aux_loss")
                if isinstance(aux_loss, torch.Tensor):
                    loss = loss + aux_loss

            loss_for_backward = loss / float(self.grad_accum_steps)
            self.scaler.scale(loss_for_backward).backward()
            should_step = (step % self.grad_accum_steps == 0) or (step == len(loader))
            if should_step:
                if self.grad_clip_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None:
                    self.scheduler.step()

            running_loss += float(loss.item())
            step_count += 1
            prob = torch.sigmoid(logits).detach().cpu().numpy()
            all_prob.append(prob)
            all_true.append(y.detach().cpu().numpy())

            if step % self.log_every_n_steps == 0:
                self.logger.info(f"epoch={epoch} step={step}/{len(loader)} loss={running_loss / max(1, step_count):.6f}")

            if (
                step_checkpoint_fn is not None
                and step_checkpoint_every_n_steps > 0
                and should_step
                and step % int(step_checkpoint_every_n_steps) == 0
            ):
                step_checkpoint_fn(
                    epoch=epoch,
                    step=step,
                    running_loss=float(running_loss),
                    step_count=int(step_count),
                )

        if not all_true:
            self.logger.info(f"epoch={epoch} no new finetune batches after resume_step={resume_step}")
            return {"train_loss": running_loss / max(1, step_count)}

        y_true = np.concatenate(all_true, axis=0)
        y_prob = np.concatenate(all_prob, axis=0)

        metrics = compute_multilabel_metrics(
            y_true,
            y_prob,
            target_names=self.target_names,
            prefix="train_",
            metrics_config=self.metrics_config,
        )
        metrics["train_loss"] = running_loss / max(1, step_count)
        return metrics

    @torch.no_grad()
    def evaluate(self, loader, split: str = "val") -> Dict[str, float]:
        self.model.eval()

        all_true, all_prob = [], []
        running_loss = 0.0

        for batch in loader:
            batch = self._move_batch(batch)
            y = batch["label"]

            with amp.autocast(device_type=self.autocast_device_type, enabled=self.mixed_precision):
                out = self.model(batch)
                logits = out["logits"]
                loss = self.criterion(logits, y)
                aux_loss = out.get("aux_loss")
                if isinstance(aux_loss, torch.Tensor):
                    loss = loss + aux_loss

            running_loss += float(loss.item())
            prob = torch.sigmoid(logits).detach().cpu().numpy()
            all_prob.append(prob)
            all_true.append(y.detach().cpu().numpy())

        y_true = np.concatenate(all_true, axis=0)
        y_prob = np.concatenate(all_prob, axis=0)

        metrics = compute_multilabel_metrics(
            y_true,
            y_prob,
            target_names=self.target_names,
            prefix=f"{split}_",
            metrics_config=self.metrics_config,
        )
        metrics[f"{split}_loss"] = running_loss / max(1, len(loader))
        return metrics
