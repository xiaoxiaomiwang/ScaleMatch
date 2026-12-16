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
from training.engine import _load_event_table_with_client_filter
from utils.io import load_checkpoint, load_table, load_yaml, resolve_device
from utils.model_factory import build_model, get_model_version


@torch.no_grad()
def infer_probs(model, loader, device):
    model.eval()
    probs = []
    client_ids = []
    dates = []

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
        client_ids.extend(batch["client_id"])
        dates.extend(batch["reporting_date"])

    return np.concatenate(probs), client_ids, dates


def parse_args():
    parser = argparse.ArgumentParser(description="Run ScaleMatch inference")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent / "configs" / "mbd.yaml"))
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--preprocessor", type=str, default="")
    parser.add_argument("--targets-path", type=str, required=True)
    parser.add_argument("--output", type=str, default="predictions.csv")
    return parser.parse_args()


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

    infer_targets = load_table(args.targets_path, fmt="auto")

    infer_targets[f_targets["client_id"]] = infer_targets[f_targets["client_id"]].astype(str)
    infer_targets[f_targets["reporting_date"]] = pd.to_datetime(infer_targets[f_targets["reporting_date"]], errors="coerce")
    infer_targets = infer_targets.dropna(subset=[f_targets["reporting_date"]]).reset_index(drop=True)
    selected_clients = infer_targets[f_targets["client_id"]].astype(str).drop_duplicates().tolist()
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

    builder = FeatureBuilder(cfg, TableBundle(targets=infer_targets, trx=trx, geo=geo, dialog=dialog))
    raw_samples = builder.build_samples(infer_targets, show_progress=True)
    loader = DataLoader(
        TransformedFeatureIterableDataset(raw_samples, preprocessor),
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

    probs, client_ids, dates = infer_probs(model, loader, device)

    target_names = cfg["data"]["fields"]["targets"]["labels"]
    out = pd.DataFrame({"client_id": client_ids, "reporting_date": dates})
    for i, t in enumerate(target_names):
        out[f"prob_{t}"] = probs[:, i]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in {".parquet", ".pq"}:
        out.to_parquet(out_path, index=False)
    else:
        out.to_csv(out_path, index=False)
    print(f"Inference done. Saved to {out_path}")


if __name__ == "__main__":
    main()
