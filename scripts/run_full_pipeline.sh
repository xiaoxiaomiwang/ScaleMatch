#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python scripts/download_mbd.py --variant mini --output-dir data/mbd
python scripts/prepare_data.py --config configs/mbd.yaml --folds 0 1 2 3 4
python pretrain_finetune.py --config configs/mbd.yaml
