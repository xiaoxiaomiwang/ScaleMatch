#!/usr/bin/env bash
#SBATCH --job-name=scalematch-f01234
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=72:00:00
#SBATCH --output=logs/scalematch_%j.out
#SBATCH --error=logs/scalematch_%j.err

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" pretrain_finetune.py --config configs/mbd.yaml --folds 0 1 2 3 4
