from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from training.engine import aggregate_fold_results, load_tables, train_one_fold
from utils.io import ensure_dir, load_yaml, resolve_device, save_json
from utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ScaleMatch for multi-label user-event prediction")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent / "configs" / "mbd.yaml"))
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    return parser.parse_args()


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

    folds: List[int]
    if args.folds is not None and len(args.folds) > 0:
        folds = [int(x) for x in args.folds]
    else:
        folds = [int(x) for x in cfg["training"].get("folds", [0])]

    fold_results = []
    for fold_id in folds:
        r = train_one_fold(cfg, bundle, fold_id=fold_id, output_root=output_root, device=device)
        fold_results.append(r)
        save_json(r, output_root / f"fold_{fold_id}" / "result.json")

    summary = aggregate_fold_results(fold_results)
    save_json(summary, output_root / "cv_summary.json")
    save_json({"fold_results": fold_results}, output_root / "cv_results.json")

    print("Training finished.")
    print(f"Output directory: {output_root}")
    if "val_roc_auc_macro" in summary.get("metrics", {}):
        m = summary["metrics"]["val_roc_auc_macro"]
        print(f"val_roc_auc_macro mean={m['mean']:.6f} std={m['std']:.6f}")


if __name__ == "__main__":
    main()
