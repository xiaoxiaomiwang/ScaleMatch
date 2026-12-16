from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def _safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return float("nan")


def _safe_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    try:
        return float(average_precision_score(y_true, y_prob))
    except Exception:
        return float("nan")


def _safe_logloss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    clipped_prob = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    try:
        return float(log_loss(y_true, clipped_prob, labels=[0, 1]))
    except Exception:
        return float("nan")


def _nanmean(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    try:
        return float(np.mean((y_prob.astype(np.float64) - y_true.astype(np.float64)) ** 2))
    except Exception:
        return float("nan")


def _binary_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float, float]:
    yt = y_true.astype(np.int64)
    yp = y_pred.astype(np.int64)
    tp = float(np.sum((yt == 1) & (yp == 1)))
    tn = float(np.sum((yt == 0) & (yp == 0)))
    fp = float(np.sum((yt == 0) & (yp == 1)))
    fn = float(np.sum((yt == 1) & (yp == 0)))
    return tp, tn, fp, fn


def _threshold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tp, tn, fp, fn = _binary_confusion(y_true, y_pred)
    sample_count = tp + tn + fp + fn
    acc = (tp + tn) / sample_count if sample_count > 0 else float("nan")
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    tnr = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    balanced_acc = _nanmean([tpr, tnr])
    denom = float(np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return {
        "acc": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mcc": float(mcc),
        "balanced_acc": float(balanced_acc),
    }


def _ece(y_true: np.ndarray, y_prob: np.ndarray, bins: int) -> float:
    if y_true.size == 0:
        return float("nan")
    n_bins = max(1, int(bins))
    yt = y_true.astype(np.float64)
    yp = np.clip(y_prob.astype(np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = float(len(yp))
    out = 0.0
    for bin_index in range(n_bins):
        left, right = edges[bin_index], edges[bin_index + 1]
        if bin_index == n_bins - 1:
            mask = (yp >= left) & (yp <= right)
        else:
            mask = (yp >= left) & (yp < right)
        count = int(np.sum(mask))
        if count == 0:
            continue
        confidence = float(np.mean(yp[mask]))
        accuracy = float(np.mean(yt[mask]))
        out += (count / total) * abs(accuracy - confidence)
    return float(out)


def _dcg_at_k(labels: np.ndarray, cutoff: int) -> float:
    if cutoff <= 0:
        return float("nan")
    gains = labels[:cutoff].astype(np.float64)
    if gains.size == 0:
        return float("nan")
    discounts = 1.0 / np.log2(np.arange(2, gains.size + 2, dtype=np.float64))
    return float(np.sum(gains * discounts))


def _rank_metrics_at_k(y_true: np.ndarray, y_prob: np.ndarray, cutoff: int) -> Dict[str, float]:
    sample_count = int(len(y_true))
    if sample_count <= 0:
        return {
            "p": float("nan"),
            "r": float("nan"),
            "ndcg": float("nan"),
            "lift": float("nan"),
        }
    resolved_cutoff = max(1, min(int(cutoff), sample_count))
    order = np.argsort(-y_prob.astype(np.float64), kind="mergesort")
    ranked_true = y_true.astype(np.float64)[order]
    top_true = ranked_true[:resolved_cutoff]
    positives_at_k = float(np.sum(top_true))
    total_positives = float(np.sum(y_true))
    base_rate = total_positives / float(sample_count) if sample_count > 0 else float("nan")
    precision = positives_at_k / float(resolved_cutoff)
    recall = positives_at_k / total_positives if total_positives > 0 else float("nan")
    dcg = _dcg_at_k(ranked_true, resolved_cutoff)
    ideal = np.sort(y_true.astype(np.float64))[::-1]
    idcg = _dcg_at_k(ideal, resolved_cutoff)
    ndcg = dcg / idcg if idcg > 0 else float("nan")
    lift = precision / base_rate if base_rate > 0 else float("nan")
    return {
        "p": float(precision),
        "r": float(recall),
        "ndcg": float(ndcg),
        "lift": float(lift),
    }


def _rank_metrics_for_specs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    specs: Sequence[Tuple[str, int]],
) -> Dict[str, Dict[str, float]]:
    sample_count = int(len(y_true))
    if sample_count <= 0:
        return {
            spec_name: {
                "p": float("nan"),
                "r": float("nan"),
                "ndcg": float("nan"),
                "lift": float("nan"),
            }
            for spec_name, _ in specs
        }
    order = np.argsort(-y_prob.astype(np.float64), kind="mergesort")
    ranked_true = y_true.astype(np.float64)[order]
    ideal_true = np.sort(y_true.astype(np.float64))[::-1]
    total_positives = float(np.sum(y_true))
    base_rate = total_positives / float(sample_count) if sample_count > 0 else float("nan")

    out: Dict[str, Dict[str, float]] = {}
    for spec_name, cutoff in specs:
        resolved_cutoff = max(1, min(int(cutoff), sample_count))
        positives_at_k = float(np.sum(ranked_true[:resolved_cutoff]))
        precision = positives_at_k / float(resolved_cutoff)
        recall = positives_at_k / total_positives if total_positives > 0 else float("nan")
        dcg = _dcg_at_k(ranked_true, resolved_cutoff)
        idcg = _dcg_at_k(ideal_true, resolved_cutoff)
        ndcg = dcg / idcg if idcg > 0 else float("nan")
        lift = precision / base_rate if base_rate > 0 else float("nan")
        out[spec_name] = {
            "p": float(precision),
            "r": float(recall),
            "ndcg": float(ndcg),
            "lift": float(lift),
        }
    return out


def _format_fraction_name(value: float) -> str:
    pct = float(value) * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"{int(round(pct))}pct"
    text = f"{pct:.2f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"{text}pct"


def _resolve_rank_specs(sample_count: int, metrics_cfg: Optional[Dict[str, Any]]) -> List[Tuple[str, int]]:
    cfg = metrics_cfg or {}
    specs: List[Tuple[str, int]] = []
    seen = set()
    for raw in cfg.get("topk", []) or []:
        try:
            cutoff = int(raw)
        except Exception:
            continue
        if cutoff <= 0:
            continue
        name = f"{cutoff}"
        if name not in seen:
            specs.append((name, cutoff))
            seen.add(name)
    for raw in cfg.get("topk_fractions", []) or []:
        try:
            frac = float(raw)
        except Exception:
            continue
        if frac <= 0:
            continue
        cutoff = max(1, int(np.ceil(float(sample_count) * frac)))
        name = _format_fraction_name(frac)
        if name not in seen:
            specs.append((name, cutoff))
            seen.add(name)
    return specs


def _extended_enabled(metrics_cfg: Optional[Dict[str, Any]]) -> bool:
    cfg = metrics_cfg or {}
    return bool(cfg.get("extended", False) or cfg.get("enabled", False))


def _add_extended_metrics(
    metrics: Dict[str, float],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_names: List[str],
    prefix: str,
    metrics_cfg: Optional[Dict[str, Any]],
) -> None:
    cfg = metrics_cfg or {}
    threshold = float(cfg.get("threshold", 0.5))
    ece_bins = int(cfg.get("ece_bins", 15))
    y_pred = (y_prob >= threshold).astype(np.int64)

    by_metric: Dict[str, List[float]] = {
        "acc": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "mcc": [],
        "balanced_acc": [],
        "brier": [],
        "ece": [],
    }
    rank_by_metric: Dict[str, Dict[str, List[float]]] = {}

    for target_index, name in enumerate(target_names):
        yt = y_true[:, target_index]
        yp = y_prob[:, target_index]
        pred = y_pred[:, target_index]
        tm = _threshold_metrics(yt, pred)
        tm["brier"] = _brier(yt, yp)
        tm["ece"] = _ece(yt, yp, ece_bins)
        for metric_name, value in tm.items():
            metrics[f"{prefix}{metric_name}_{name}"] = value
            by_metric[metric_name].append(value)

        rank_specs = _resolve_rank_specs(len(yt), cfg)
        for spec_name, rm in _rank_metrics_for_specs(yt, yp, rank_specs).items():
            for metric_name, value in rm.items():
                key = f"{metric_name}_at_{spec_name}"
                metrics[f"{prefix}{key}_{name}"] = value
                rank_by_metric.setdefault(key, {}).setdefault("values", []).append(value)

        top_decile = _rank_metrics_for_specs(
            yt,
            yp,
            [("top_decile", max(1, int(np.ceil(len(yt) * 0.10))))],
        )["top_decile"]["lift"]
        metrics[f"{prefix}top_decile_lift_{name}"] = top_decile
        rank_by_metric.setdefault("top_decile_lift", {}).setdefault("values", []).append(top_decile)

    for metric_name, values in by_metric.items():
        metrics[f"{prefix}{metric_name}_macro"] = _nanmean(values)

    micro_true = y_true.reshape(-1)
    micro_prob = y_prob.reshape(-1)
    micro_pred = y_pred.reshape(-1)
    micro_tm = _threshold_metrics(micro_true, micro_pred)
    micro_tm["brier"] = _brier(micro_true, micro_prob)
    micro_tm["ece"] = _ece(micro_true, micro_prob, ece_bins)
    for metric_name, value in micro_tm.items():
        metrics[f"{prefix}{metric_name}_micro"] = value

    micro_rank_specs = _resolve_rank_specs(len(micro_true), cfg)
    for spec_name, rm in _rank_metrics_for_specs(micro_true, micro_prob, micro_rank_specs).items():
        for metric_name, value in rm.items():
            metrics[f"{prefix}{metric_name}_at_{spec_name}_micro"] = value
    metrics[f"{prefix}top_decile_lift_micro"] = _rank_metrics_for_specs(
        micro_true,
        micro_prob,
        [("top_decile", max(1, int(np.ceil(len(micro_true) * 0.10))))],
    )["top_decile"]["lift"]

    for key, data in rank_by_metric.items():
        metrics[f"{prefix}{key}_macro"] = _nanmean(data.get("values", []))


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_names: Optional[List[str]] = None,
    prefix: str = "",
    metrics_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    if y_true.ndim != 2 or y_prob.ndim != 2:
        raise ValueError("y_true and y_prob must be 2D arrays [N, C]")
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob shape mismatch")

    n_targets = y_true.shape[1]
    if target_names is None:
        target_names = [f"target_{target_index + 1}" for target_index in range(n_targets)]

    metrics: Dict[str, float] = {}
    roc_list, pr_list, ll_list = [], [], []

    for target_index, name in enumerate(target_names):
        yt = y_true[:, target_index]
        yp = y_prob[:, target_index]

        roc = _safe_roc_auc(yt, yp)
        pr = _safe_pr_auc(yt, yp)
        ll = _safe_logloss(yt, yp)

        metrics[f"{prefix}roc_auc_{name}"] = roc
        metrics[f"{prefix}pr_auc_{name}"] = pr
        metrics[f"{prefix}logloss_{name}"] = ll

        roc_list.append(roc)
        pr_list.append(pr)
        ll_list.append(ll)

    metrics[f"{prefix}roc_auc_macro"] = _nanmean(roc_list)
    metrics[f"{prefix}pr_auc_macro"] = _nanmean(pr_list)
    metrics[f"{prefix}logloss_macro"] = _nanmean(ll_list)

    metrics[f"{prefix}roc_auc_micro"] = _safe_roc_auc(y_true.reshape(-1), y_prob.reshape(-1))
    metrics[f"{prefix}pr_auc_micro"] = _safe_pr_auc(y_true.reshape(-1), y_prob.reshape(-1))
    metrics[f"{prefix}logloss_micro"] = _safe_logloss(y_true.reshape(-1), y_prob.reshape(-1))

    if _extended_enabled(metrics_config):
        _add_extended_metrics(metrics, y_true, y_prob, target_names, prefix, metrics_config)

    return metrics
