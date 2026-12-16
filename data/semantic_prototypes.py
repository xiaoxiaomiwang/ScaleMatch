from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


EPS = 1e-6
QUANTILES = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90)


def _as_float(values: List[Any], idx: int, default: float = 0.0) -> float:
    try:
        if idx >= len(values):
            return float(default)
        value = float(values[idx])
        if not np.isfinite(value):
            return float(default)
        return value
    except Exception:
        return float(default)


def _sum(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(sum(vals)) if vals else 0.0


def _mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else 0.0


def _max(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(max(vals)) if vals else 0.0


def _min(values: Iterable[float], default: float = 0.0) -> float:
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(min(vals)) if vals else float(default)


def _trend(values: List[float]) -> float:
    if not values:
        return 0.0
    mid = max(1, len(values) // 2)
    old = float(sum(values[:mid]))
    recent = float(sum(values[mid:]))
    return float((recent - old) / (abs(old) + 1.0))


def _counter_update(dst: Counter, src: Any) -> None:
    if not isinstance(src, dict):
        return
    for key, value in src.items():
        try:
            fv = float(value)
        except Exception:
            fv = 0.0
        if fv > 0:
            dst[str(key)] += fv


def _normalize_counter(counter: Counter) -> Dict[str, float]:
    total = float(sum(counter.values()))
    if total <= 0:
        return {}
    return {str(k): float(v) / total for k, v in counter.items() if float(v) > 0}


def _js_divergence(p: Dict[str, float], q: Dict[str, float]) -> float:
    keys = set(p.keys()).union(q.keys())
    if not keys:
        return 0.0
    pv = np.asarray([float(p.get(k, 0.0)) for k in keys], dtype=np.float64)
    qv = np.asarray([float(q.get(k, 0.0)) for k in keys], dtype=np.float64)
    ps = pv.sum()
    qs = qv.sum()
    if ps <= 0 or qs <= 0:
        return 0.0
    pv = pv / ps
    qv = qv / qs
    mv = 0.5 * (pv + qv)
    kl_pm = np.sum(np.where(pv > 0, pv * np.log((pv + EPS) / (mv + EPS)), 0.0))
    kl_qm = np.sum(np.where(qv > 0, qv * np.log((qv + EPS) / (mv + EPS)), 0.0))
    return float(0.5 * (kl_pm + kl_qm))


def _aggregate_macro(tokens: List[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    dense_rows = [list(t.get("dense", [])) for t in tokens]
    counts = [_as_float(d, 0) for d in dense_rows]
    active = [_as_float(d, 1) for d in dense_rows]
    amount_mean = [_as_float(d, 2) for d in dense_rows]
    amount_std = [_as_float(d, 3) for d in dense_rows]
    amount_max = [_as_float(d, 5) for d in dense_rows]
    amount_sum = [_as_float(d, 9) for d in dense_rows]
    event_entropy = [_as_float(d, 10) for d in dense_rows]
    geo_unique = [_as_float(d, 17) for d in dense_rows]
    geo_switches = [_as_float(d, 21) for d in dense_rows]
    geo_entropy = [_as_float(d, 22) for d in dense_rows]
    dialog_count = [_as_float(d, 24) for d in dense_rows]
    dialog_gap = [_as_float(d, 26, 999.0) for d in dense_rows]

    dist = {name: Counter() for name in ["event_type", "currency"]}
    for token in tokens:
        token_dist = token.get("dist", {})
        for name in dist:
            _counter_update(dist[name], token_dist.get(name, {}))

    total_count = _sum(counts)
    total_amount = _sum(amount_sum)
    weighted_mean = 0.0
    if total_count > 0:
        weighted_mean = float(sum(c * m for c, m in zip(counts, amount_mean)) / total_count)

    stats = {
        "macro_trx_count": total_count,
        "macro_active_days": _sum(active),
        "macro_amount_sum": total_amount,
        "macro_amount_mean": weighted_mean,
        "macro_amount_std": _mean(amount_std),
        "macro_amount_max": _max(amount_max),
        "macro_event_entropy": _mean(event_entropy),
        "macro_geo_unique": _max(geo_unique),
        "macro_geo_switches": _sum(geo_switches),
        "macro_geo_entropy": _mean(geo_entropy),
        "macro_dialog_count": _sum(dialog_count),
        "macro_dialog_latest_gap": _min(dialog_gap, default=999.0),
        "macro_amount_trend_recent_vs_old": _trend(amount_sum),
        "macro_count_trend_recent_vs_old": _trend(counts),
    }
    return stats, {k: _normalize_counter(v) for k, v in dist.items()}


def _aggregate_meso(tokens: List[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    dense_rows = [list(t.get("dense", [])) for t in tokens]
    counts = [_as_float(d, 0) for d in dense_rows]
    active = [_as_float(d, 1) for d in dense_rows]
    amount_mean = [_as_float(d, 2) for d in dense_rows]
    amount_std = [_as_float(d, 3) for d in dense_rows]
    amount_max = [_as_float(d, 4) for d in dense_rows]
    amount_sum = [_as_float(d, 5) for d in dense_rows]
    amount_vol = [_as_float(d, 7) for d in dense_rows]
    density = [_as_float(d, 8) for d in dense_rows]
    geo_switches = [_as_float(d, 10) for d in dense_rows]
    geo_active = [_as_float(d, 11) for d in dense_rows]
    geo_entropy = [_as_float(d, 13) for d in dense_rows]
    dialog_count = [_as_float(d, 14) for d in dense_rows]
    dialog_gap = [_as_float(d, 16, 999.0) for d in dense_rows]

    dist = {name: Counter() for name in ["event_type", "currency"]}
    for token in tokens:
        token_dist = token.get("dist", {})
        for name in dist:
            _counter_update(dist[name], token_dist.get(name, {}))

    total_count = _sum(counts)
    weighted_mean = 0.0
    if total_count > 0:
        weighted_mean = float(sum(c * m for c, m in zip(counts, amount_mean)) / total_count)

    stats = {
        "meso_trx_count": total_count,
        "meso_active_days": _sum(active),
        "meso_amount_sum": _sum(amount_sum),
        "meso_amount_mean": weighted_mean,
        "meso_amount_std": _mean(amount_std),
        "meso_amount_max": _max(amount_max),
        "meso_amount_volatility": _mean(amount_vol),
        "meso_density_change": _mean(density),
        "meso_geo_switches": _sum(geo_switches),
        "meso_geo_active": _max(geo_active),
        "meso_geo_entropy": _mean(geo_entropy),
        "meso_dialog_count": _sum(dialog_count),
        "meso_dialog_latest_gap": _min(dialog_gap, default=999.0),
        "meso_count_trend_recent_vs_old": _trend(counts),
    }
    return stats, {k: _normalize_counter(v) for k, v in dist.items()}


def extract_proto_stats(sample: Dict[str, Any]) -> Dict[str, float]:
    macro_stats, macro_dist = _aggregate_macro(list(sample.get("macro_tokens", [])))
    meso_stats, meso_dist = _aggregate_meso(list(sample.get("meso_tokens", [])))
    stats: Dict[str, float] = {}
    stats.update(macro_stats)
    stats.update(meso_stats)

    macro_month_count = stats["macro_trx_count"] / 6.0
    macro_month_amount = stats["macro_amount_sum"] / 6.0
    macro_month_geo_switches = stats["macro_geo_switches"] / 6.0
    stats["meso_macro_count_ratio"] = stats["meso_trx_count"] / (macro_month_count + EPS)
    stats["meso_macro_amount_ratio"] = stats["meso_amount_sum"] / (macro_month_amount + EPS)
    stats["meso_macro_geo_switch_ratio"] = stats["meso_geo_switches"] / (macro_month_geo_switches + EPS)
    stats["event_type_js_meso_macro"] = _js_divergence(meso_dist.get("event_type", {}), macro_dist.get("event_type", {}))
    stats["currency_js_meso_macro"] = _js_divergence(meso_dist.get("currency", {}), macro_dist.get("currency", {}))
    stats["abs_macro_amount_trend_recent_vs_old"] = abs(stats["macro_amount_trend_recent_vs_old"])
    stats["abs_macro_count_trend_recent_vs_old"] = abs(stats["macro_count_trend_recent_vs_old"])
    return stats


def fit_thresholds(stats_iter: Iterable[Dict[str, float]]) -> Dict[str, Any]:
    values: Dict[str, List[float]] = {}
    count = 0
    for stats in stats_iter:
        count += 1
        for key, value in stats.items():
            if np.isfinite(float(value)):
                values.setdefault(key, []).append(float(value))

    thresholds: Dict[str, Any] = {"num_samples": int(count), "quantiles": {}}
    for key, vals in values.items():
        arr = np.asarray(vals, dtype=np.float64)
        qmap = {}
        for q in QUANTILES:
            qmap[f"q{int(round(q * 100)):02d}"] = float(np.nanquantile(arr, q)) if arr.size else 0.0
        thresholds["quantiles"][key] = qmap
    return thresholds


def _q(thresholds: Dict[str, Any], key: str, qname: str) -> float:
    return float(thresholds.get("quantiles", {}).get(key, {}).get(qname, 0.0))


def _scale(thresholds: Dict[str, Any], key: str) -> float:
    q90 = _q(thresholds, key, "q90")
    q10 = _q(thresholds, key, "q10")
    return max(abs(q90 - q10) * 0.15, 1e-3)


def _sigmoid(x: float) -> float:
    if x >= 40:
        return 1.0
    if x <= -40:
        return 0.0
    return float(1.0 / (1.0 + math.exp(-x)))


def _high(stats: Dict[str, float], thresholds: Dict[str, Any], key: str, qname: str) -> float:
    return _sigmoid((float(stats.get(key, 0.0)) - _q(thresholds, key, qname)) / _scale(thresholds, key))


def _low(stats: Dict[str, float], thresholds: Dict[str, Any], key: str, qname: str) -> float:
    return _sigmoid((_q(thresholds, key, qname) - float(stats.get(key, 0.0))) / _scale(thresholds, key))


def decode_json_field(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return default
    return value


def raw_sample_from_row(row: Any) -> Dict[str, Any]:
    return {
        "client_id": row.get("client_id", ""),
        "reporting_date": row.get("reporting_date", ""),
        "label": decode_json_field(row.get("label"), []),
        "macro_tokens": decode_json_field(row.get("macro_tokens"), []),
        "meso_tokens": decode_json_field(row.get("meso_tokens"), []),
    }
