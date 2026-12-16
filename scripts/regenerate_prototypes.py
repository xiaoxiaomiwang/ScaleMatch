from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_data import main as prepare_main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate train-fold-only ScaleMatch prototype specs.")
    parser.add_argument("--generator-model", required=True)
    parser.add_argument("--embedding-model", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.environ["QWEN3_14B_PATH"] = args.generator_model
    os.environ["QWEN3_EMBEDDING_PATH"] = args.embedding_model
    os.environ["SCALEMATCH_REGENERATE_PROTOTYPES"] = "1"
    sys.argv = ["prepare_data", "--config", "configs/mbd.yaml", "--folds", "0", "1", "2", "3", "4"]
    prepare_main()
