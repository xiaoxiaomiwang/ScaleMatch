from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.engine import build_fold_datasets, load_tables
from utils.io import ensure_dir, load_yaml
from utils.logger import ExperimentLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ScaleMatch macro/meso/micro caches and semantic sidecars.")
    parser.add_argument("--config", default="configs/mbd.yaml")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--rebuild", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    if os.environ.get("SCALEMATCH_REGENERATE_PROTOTYPES", "") == "1":
        proto_cfg = cfg["model"]["semantic_proto"]
        proto_cfg["force_rebuild"] = True
        proto_cfg["force_regenerate_specs"] = True
        proto_cfg["llm_generator"]["enabled"] = True
    if args.rebuild:
        cfg["data"]["cache"]["rebuild"] = True
        cfg["model"]["semantic_proto"]["force_rebuild"] = True

    log_dir = ensure_dir(Path(cfg["experiment"]["output_dir"]) / "prepare_data")
    logger = ExperimentLogger(log_dir=log_dir, level="INFO", use_tensorboard=False, use_csv=False)
    bundle = load_tables(cfg)
    for fold_id in args.folds:
        logger.info(f"Preparing fold={fold_id}")
        train_dir, val_dir, _, feature_meta, train_df, val_df = build_fold_datasets(
            cfg,
            bundle,
            int(fold_id),
            logger,
        )
        logger.info(
            f"Prepared fold={fold_id}: train={len(train_df)} rows at {train_dir}; "
            f"val={len(val_df)} rows at {val_dir}; dense_dims={feature_meta['dense_dims']}"
        )
    logger.close()


if __name__ == "__main__":
    main()
