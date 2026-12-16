from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.dataset import TransformedFeatureIterableDataset, mbd_collate_fn
from data.feature_builder import FeatureBuilder, TableBundle
from data.preprocess import FoldPreprocessor
from data.split import build_fold_splits, merge_external_fold
from training.engine import _load_event_table_with_client_filter, _sample_targets_for_debug
from training.metrics import compute_multilabel_metrics
from utils.io import load_checkpoint, load_table, load_yaml, resolve_device, save_json
from utils.model_factory import build_model, get_model_version


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = []
    meta_client = []
    meta_date = []
    labels = []

    for batch in loader:
        feed = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                if k.endswith("cat"):
                    feed[k] = v.to(device).long()
                else:
                    feed[k] = v.to(device).float()
            else:
                feed[k] = v

        out = model(feed)
        p = torch.sigmoid(out["logits"]).cpu().numpy()
        probs.append(p)
        labels.append(batch["label"].numpy())
        meta_client.extend(batch["client_id"])
        meta_date.extend(batch["reporting_date"])

    return np.concatenate(probs), np.concatenate(labels), meta_client, meta_date


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a ScaleMatch checkpoint")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent / "configs" / "mbd.yaml"))
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--preprocessor", type=str, default="")
    parser.add_argument("--fold", type=int, default=-1)
    parser.add_argument("--targets-path", type=str, default="")
    parser.add_argument("--output", type=str, default="")
    return parser.parse_args()


def _load_eval_targets(cfg, targets_df: pd.DataFrame, fold: int, targets_path: str) -> pd.DataFrame:
    f_targets = cfg["data"]["fields"]["targets"]
    client_col = f_targets["client_id"]
    report_col = f_targets["reporting_date"]
    fold_col = f_targets.get("fold", "fold")

    if targets_path:
        t = load_table(targets_path, fmt="auto")
        if fold_col not in t.columns and cfg["data"]["tables"].get("folds_path", ""):
            folds = load_table(cfg["data"]["tables"]["folds_path"], fmt="auto")
            t = merge_external_fold(t, folds, client_col, fold_col)
        t[client_col] = t[client_col].astype(str)
        t[report_col] = pd.to_datetime(t[report_col], errors="coerce")
        return t.dropna(subset=[report_col]).reset_index(drop=True)

    if fold < 0:
        raise ValueError("Either --targets-path or valid --fold must be provided.")

    # Keep evaluate split consistent with training when debug target sampling is enabled.
    debug_cfg = cfg["data"].get("debug", {})
    sampled_targets = _sample_targets_for_debug(targets_df, client_col=client_col, fold_col=fold_col, debug_cfg=debug_cfg)

    splits = build_fold_splits(
        targets=sampled_targets,
        client_col=client_col,
        fold_col=fold_col,
        n_folds=int(cfg["data"]["split"]["n_folds"]),
        seed=int(cfg["experiment"]["seed"]),
        official_fold_required=bool(cfg["data"]["split"].get("official_fold_required", True)),
    )
    for s in splits:
        if s.fold_id == fold:
            return sampled_targets.iloc[s.val_idx].reset_index(drop=True)

    raise ValueError(f"Fold {fold} not found.")


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    device = resolve_device(cfg["experiment"].get("device", "cuda"))

    tcfg = cfg["data"]["tables"]
    fcfg = cfg["data"].get("formats", {})
    fields = cfg["data"]["fields"]
    f_targets = fields["targets"]
    f_trx = fields["trx"]
    f_geo = fields["geo"]
    f_dialog = fields["dialog"]

    targets = load_table(tcfg["targets_path"], fmt=fcfg.get("targets", "auto"))
    client_col = f_targets["client_id"]
    report_col = f_targets["reporting_date"]
    fold_col = f_targets.get("fold", "fold")

    if fold_col not in targets.columns and tcfg.get("folds_path", ""):
        folds = load_table(tcfg["folds_path"], fmt=fcfg.get("folds", "auto"))
        targets = merge_external_fold(targets, folds, client_col=client_col, fold_col=fold_col)

    targets[client_col] = targets[client_col].astype(str)
    targets[report_col] = pd.to_datetime(targets[report_col], errors="coerce")
    targets = targets.dropna(subset=[report_col]).reset_index(drop=True)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path(__file__).resolve().parent / checkpoint_path
    ckpt = load_checkpoint(checkpoint_path, map_location=device)
    preproc_path = args.preprocessor or ckpt.get("preprocessor_path", "")
    if not preproc_path:
        raise ValueError("Preprocessor path is required. pass --preprocessor or ensure checkpoint has preprocessor_path")
    preproc_path = Path(preproc_path)
    if not preproc_path.is_absolute():
        preproc_path = Path(__file__).resolve().parent / preproc_path
    preprocessor = FoldPreprocessor.load(preproc_path)
    preprocessor.cfg = cfg

    eval_targets = _load_eval_targets(cfg, targets, fold=args.fold, targets_path=args.targets_path)
    selected_clients = eval_targets[client_col].astype(str).drop_duplicates().tolist()
    debug_cfg = cfg["data"].get("debug", {})
    prefer_parquet_filter = bool(debug_cfg.get("prefer_parquet_filter", True))

    trx = _load_event_table_with_client_filter(
        path=tcfg["trx_path"],
        fmt=fcfg.get("trx", "auto"),
        client_col=f_trx["client_id"],
        selected_clients=selected_clients,
        prefer_parquet_filter=prefer_parquet_filter,
    )
    geo = _load_event_table_with_client_filter(
        path=tcfg["geo_path"],
        fmt=fcfg.get("geo", "auto"),
        client_col=f_geo["client_id"],
        selected_clients=selected_clients,
        prefer_parquet_filter=prefer_parquet_filter,
    )
    dialog = _load_event_table_with_client_filter(
        path=tcfg["dialog_path"],
        fmt=fcfg.get("dialog", "auto"),
        client_col=f_dialog["client_id"],
        selected_clients=selected_clients,
        prefer_parquet_filter=prefer_parquet_filter,
    )

    builder = FeatureBuilder(cfg, TableBundle(targets=eval_targets, trx=trx, geo=geo, dialog=dialog))
    eval_raw = builder.build_samples(eval_targets, show_progress=True)
    loader = DataLoader(
        TransformedFeatureIterableDataset(eval_raw, preprocessor),
        batch_size=int(cfg["inference"].get("batch_size", 128)),
        shuffle=False,
        num_workers=int(cfg["experiment"].get("num_workers", 4)),
        pin_memory=True,
        collate_fn=mbd_collate_fn,
    )

    feature_meta = ckpt.get("feature_meta", preprocessor.feature_meta())
    model = build_model(cfg, feature_meta)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    print(f"[INFO] Using model version: {get_model_version(cfg)}")

    probs, labels, client_ids, dates = predict(model, loader, device)

    target_names = cfg["data"]["fields"]["targets"]["labels"]
    metrics = compute_multilabel_metrics(labels, probs, target_names=target_names, prefix="eval_")

    out_dir = Path(args.output) if args.output else checkpoint_path.resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.DataFrame({"client_id": client_ids, "reporting_date": dates})
    for i, t in enumerate(target_names):
        pred_df[f"prob_{t}"] = probs[:, i]
        pred_df[f"label_{t}"] = labels[:, i]

    pred_df.to_csv(out_dir / "eval_predictions.csv", index=False)
    save_json(metrics, out_dir / "eval_metrics.json")

    print("Evaluation done.")
    print(metrics)


if __name__ == "__main__":
    main()
