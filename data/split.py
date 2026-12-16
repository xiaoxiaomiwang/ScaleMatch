from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


@dataclass
class FoldSplit:
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_clients: set
    val_clients: set


def _build_from_official(
    targets: pd.DataFrame,
    client_col: str,
    fold_col: str,
    n_folds: int,
) -> List[FoldSplit]:
    if fold_col not in targets.columns:
        raise ValueError(f"Fold column '{fold_col}' not found in targets table.")

    splits: List[FoldSplit] = []
    for fold_id in range(n_folds):
        val_mask = targets[fold_col] == fold_id
        train_mask = ~val_mask

        train_idx = np.where(train_mask.values)[0]
        val_idx = np.where(val_mask.values)[0]

        train_clients = set(targets.iloc[train_idx][client_col].astype(str).tolist())
        val_clients = set(targets.iloc[val_idx][client_col].astype(str).tolist())

        overlap = train_clients.intersection(val_clients)
        if overlap:
            raise RuntimeError(
                f"Data leakage detected in official fold {fold_id}: {len(overlap)} overlapping clients."
            )

        splits.append(
            FoldSplit(
                fold_id=fold_id,
                train_idx=train_idx,
                val_idx=val_idx,
                train_clients=train_clients,
                val_clients=val_clients,
            )
        )
    return splits


def _build_groupkfold(
    targets: pd.DataFrame,
    client_col: str,
    n_folds: int,
    seed: int,
) -> List[FoldSplit]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(targets))
    shuffled = targets.iloc[order].reset_index(drop=True)

    gkf = GroupKFold(n_splits=n_folds)
    groups = shuffled[client_col].astype(str).values

    splits: List[FoldSplit] = []
    for fold_id, (train_idx_shuffled, val_idx_shuffled) in enumerate(gkf.split(shuffled, groups=groups)):
        train_idx = order[train_idx_shuffled]
        val_idx = order[val_idx_shuffled]

        train_clients = set(targets.iloc[train_idx][client_col].astype(str).tolist())
        val_clients = set(targets.iloc[val_idx][client_col].astype(str).tolist())
        overlap = train_clients.intersection(val_clients)
        if overlap:
            raise RuntimeError(
                f"Data leakage detected in generated fold {fold_id}: {len(overlap)} overlapping clients."
            )

        splits.append(
            FoldSplit(
                fold_id=fold_id,
                train_idx=np.array(train_idx),
                val_idx=np.array(val_idx),
                train_clients=train_clients,
                val_clients=val_clients,
            )
        )
    return splits


def build_fold_splits(
    targets: pd.DataFrame,
    client_col: str,
    fold_col: str,
    n_folds: int,
    seed: int,
    official_fold_required: bool = True,
) -> List[FoldSplit]:
    if fold_col in targets.columns:
        return _build_from_official(targets, client_col, fold_col, n_folds)

    if official_fold_required:
        raise ValueError(
            "Official fold is required but fold column is missing. "
            "Please provide client-level official fold assignments."
        )

    return _build_groupkfold(targets, client_col, n_folds, seed)


def merge_external_fold(
    targets: pd.DataFrame,
    fold_df: pd.DataFrame,
    client_col: str,
    fold_col: str,
) -> pd.DataFrame:
    if client_col not in fold_df.columns or fold_col not in fold_df.columns:
        raise ValueError("External fold table must contain client and fold columns.")

    fold_map = fold_df[[client_col, fold_col]].drop_duplicates(subset=[client_col])
    out = targets.merge(fold_map, on=client_col, how="left", suffixes=("", "_ext"))

    if out[fold_col].isna().any():
        missing = int(out[fold_col].isna().sum())
        raise ValueError(f"{missing} target rows have no official fold assignment.")

    return out


def summarize_fold_sizes(targets: pd.DataFrame, fold_col: str) -> Dict[int, int]:
    counts = targets[fold_col].value_counts().sort_index()
    return {int(k): int(v) for k, v in counts.items()}
