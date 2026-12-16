from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.engine import build_fold_datasets, create_dataloaders, load_tables
from utils.io import ensure_dir, load_checkpoint, load_yaml, save_json
from utils.logger import ExperimentLogger
from utils.model_factory import build_model


def _portable(value):
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable(item) for item in value]
    if isinstance(value, str):
        prefix = str(PROJECT_ROOT) + "/"
        return value[len(prefix) :] if value.startswith(prefix) else value
    return value


def _demo_config() -> dict:
    return load_yaml(PROJECT_ROOT / "configs" / "demo.yaml")


def _ensure_demo_prototypes() -> None:
    source = PROJECT_ROOT / "artifacts" / "prototypes" / "mbd_mini_5fold" / "fold_0"
    destination = PROJECT_ROOT / "artifacts" / "demo" / "prototypes" / "mbd_mini_5fold" / "fold_0"
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, destination / path.name)


def main() -> None:
    _ensure_demo_prototypes()
    cfg = _demo_config()
    log_dir = ensure_dir(PROJECT_ROOT / "artifacts" / "demo" / "smoke_logs")
    logger = ExperimentLogger(log_dir=log_dir, level="INFO", use_tensorboard=False, use_csv=False)
    bundle = load_tables(cfg)
    train_dir, val_dir, preprocessor, feature_meta, train_df, val_df = build_fold_datasets(
        cfg,
        bundle,
        fold_id=0,
        logger=logger,
    )
    train_loader, _ = create_dataloaders(
        cfg,
        train_dir,
        val_dir,
        preprocessor,
        len(train_df),
        len(val_df),
        logger,
    )
    batch = next(iter(train_loader))
    model = build_model(cfg, feature_meta).eval()
    with torch.no_grad():
        output = model(batch)

    logits = output["logits"]
    if logits.shape != (batch["label"].shape[0], int(cfg["features"]["label_count"])):
        raise RuntimeError(f"Unexpected logits shape: {tuple(logits.shape)}")
    if not torch.isfinite(logits).all() or not math.isfinite(float(output["aux_loss"])):
        raise RuntimeError("ScaleMatch smoke test produced non-finite values.")

    checkpoint = load_checkpoint(PROJECT_ROOT / "checkpoints" / "fold_0" / "best.pt", map_location="cpu")
    checkpoint_model = build_model(cfg, checkpoint["feature_meta"]).eval()
    checkpoint_model.load_state_dict(checkpoint["model_state"], strict=True)

    demo_dir = ensure_dir(PROJECT_ROOT / "artifacts" / "demo")
    portable_meta = _portable(feature_meta)
    torch.save({"batch": batch, "feature_meta": portable_meta}, demo_dir / "sample_batch.pt")
    save_json(portable_meta, demo_dir / "feature_meta.json")
    logger.close()
    print(
        f"ScaleMatch smoke test passed: batch={batch['label'].shape[0]}, "
        f"logits={tuple(logits.shape)}, aux_loss={float(output['aux_loss']):.6f}, checkpoint=passed"
    )


if __name__ == "__main__":
    main()
