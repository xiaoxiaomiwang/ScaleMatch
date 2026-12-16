from __future__ import annotations

import ast
import json
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


MISSING_CAT = "__MISSING__"


@dataclass
class TableBundle:
    targets: pd.DataFrame
    trx: pd.DataFrame
    geo: pd.DataFrame
    dialog: pd.DataFrame


def _safe_to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=False)


def _entropy(counter: Dict[str, int]) -> float:
    total = float(sum(counter.values()))
    if total <= 0:
        return 0.0
    p = np.array([v / total for v in counter.values()], dtype=np.float64)
    return float(-(p * np.log(p + 1e-12)).sum())


def _mode_or_default(series: pd.Series, default: str = MISSING_CAT) -> str:
    if series.empty:
        return default
    vc = series.astype(str).value_counts(dropna=False)
    if vc.empty:
        return default
    return str(vc.index[0])


def _amount_stats(values: np.ndarray) -> List[float]:
    if values.size == 0:
        return [0.0] * 8
    return [
        float(np.mean(values)),
        float(np.std(values)),
        float(np.min(values)),
        float(np.max(values)),
        float(np.median(values)),
        float(np.quantile(values, 0.25)),
        float(np.quantile(values, 0.75)),
        float(np.sum(values)),
    ]


def _day_gap_stats(ts: pd.Series) -> List[float]:
    if ts.empty:
        return [0.0, 0.0]
    days = pd.to_datetime(ts).dt.floor("D").dropna().drop_duplicates().sort_values()
    if len(days) < 2:
        return [0.0, 0.0]
    diffs = days.diff().dropna().dt.days.astype(float).values
    return [float(np.mean(diffs)), float(np.std(diffs))]


def _weekend_daynight_ratio(ts: pd.Series) -> Tuple[float, float]:
    if ts.empty:
        return 0.0, 0.0
    dt = pd.to_datetime(ts).dropna()
    if dt.empty:
        return 0.0, 0.0
    weekend = (dt.dt.weekday >= 5).astype(float)
    hour = dt.dt.hour
    is_night = ((hour < 6) | (hour >= 22)).astype(float)
    return float(weekend.mean()), float(1.0 - is_night.mean())


def _space_switch_count(series: pd.Series) -> int:
    if series.empty:
        return 0
    x = series.astype(str).values
    if len(x) <= 1:
        return 0
    return int(np.sum(x[1:] != x[:-1]))


def _daily_density_change(ts: pd.Series) -> float:
    if ts.empty:
        return 0.0
    d = pd.to_datetime(ts).dt.floor("D")
    cnt = d.value_counts().values.astype(float)
    if cnt.size <= 1:
        return 0.0
    return float(np.std(cnt))


def _counter(series: pd.Series) -> Dict[str, int]:
    if series.empty:
        return {}
    vc = series.astype(str).value_counts(dropna=False)
    return {str(k): int(v) for k, v in vc.items()}


def _parse_embedding_cell(x: Any, dim: int) -> np.ndarray:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.zeros(dim, dtype=np.float32)
    if isinstance(x, (list, tuple, np.ndarray)):
        arr = np.asarray(x, dtype=np.float32)
    elif isinstance(x, str):
        x = x.strip()
        if not x:
            return np.zeros(dim, dtype=np.float32)
        try:
            arr = np.asarray(json.loads(x), dtype=np.float32)
        except Exception:
            try:
                arr = np.asarray(ast.literal_eval(x), dtype=np.float32)
            except Exception:
                return np.zeros(dim, dtype=np.float32)
    else:
        return np.zeros(dim, dtype=np.float32)

    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size >= dim:
        return arr[:dim].astype(np.float32)
    out = np.zeros(dim, dtype=np.float32)
    out[: arr.size] = arr
    return out.astype(np.float32)


class FeatureBuilder:
    """
    以 reporting_date 作为锚点，仅构造此前历史特征。
    不读取 targets 除 client/time/labels 外的任何辅助列作为输入。
    """

    def __init__(self, cfg: Dict[str, Any], bundle: TableBundle):
        self.cfg = cfg
        self.bundle = bundle

        fields = cfg["data"]["fields"]
        self.f_targets = fields["targets"]
        self.f_trx = fields["trx"]
        self.f_geo = fields["geo"]
        self.f_dialog = fields["dialog"]

        self.client_col = self.f_targets["client_id"]
        self.report_col = self.f_targets["reporting_date"]
        self.label_cols = list(self.f_targets["labels"])

        self.dialog_dim = int(cfg["features"].get("dialog_embedding_dim", 768))
        self.use_dialog_attn_pool = bool(cfg["features"]["dialog_pooling"].get("use_attention_pooling", False))

        self.windows = cfg["features"]["windows"]
        self.end_at_reporting_date = bool(self.windows.get("end_at_reporting_date", False))
        self.micro_days = int(self.windows["micro_alt_days"]) if bool(self.windows.get("micro_use_alt", False)) else int(self.windows["micro_days"])
        self.micro_max_events = int(self.windows.get("micro_max_events", 256))

        self.trx = self._prepare_trx(bundle.trx.copy())
        self.geo = self._prepare_geo(bundle.geo.copy())
        self.dialog = self._prepare_dialog(bundle.dialog.copy())

        self.trx_grouped = self.trx.groupby(self.f_trx["client_id"], sort=False) if not self.trx.empty else None
        self.geo_grouped = self.geo.groupby(self.f_geo["client_id"], sort=False) if not self.geo.empty else None
        self.dialog_grouped = self.dialog.groupby(self.f_dialog["client_id"], sort=False) if not self.dialog.empty else None

    def _prepare_trx(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        for c in [
            self.f_trx["client_id"],
            self.f_trx.get("event_type"),
            self.f_trx.get("event_subtype"),
            self.f_trx.get("currency"),
            self.f_trx.get("src_type"),
            self.f_trx.get("dst_type"),
        ]:
            if c and c in df.columns:
                df[c] = df[c].astype(str).fillna(MISSING_CAT)

        tcol = self.f_trx["time"]
        df[tcol] = _safe_to_datetime(df[tcol])
        df = df.dropna(subset=[tcol])

        amount_col = self.f_trx.get("amount")
        if amount_col and amount_col in df.columns:
            df[amount_col] = pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0)
        else:
            df[amount_col] = 0.0

        return df.sort_values(tcol).reset_index(drop=True)

    def _prepare_geo(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        for c in [
            self.f_geo["client_id"],
            self.f_geo.get("geohash_4"),
            self.f_geo.get("geohash_5"),
            self.f_geo.get("geohash_6"),
        ]:
            if c and c in df.columns:
                df[c] = df[c].astype(str).fillna(MISSING_CAT)

        tcol = self.f_geo["time"]
        df[tcol] = _safe_to_datetime(df[tcol])
        df = df.dropna(subset=[tcol])
        return df.sort_values(tcol).reset_index(drop=True)

    def _prepare_dialog(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        df[self.f_dialog["client_id"]] = df[self.f_dialog["client_id"]].astype(str)
        tcol = self.f_dialog["time"]
        df[tcol] = _safe_to_datetime(df[tcol])
        df = df.dropna(subset=[tcol])

        embed_cols = list(self.f_dialog.get("embedding_columns", []))
        embed_col = self.f_dialog.get("embedding_column")
        embed_prefix = self.f_dialog.get("embedding_prefix", "emb_")

        if embed_cols and all(c in df.columns for c in embed_cols):
            arr = df[embed_cols].to_numpy(dtype=np.float32)
            if arr.shape[1] < self.dialog_dim:
                padded = np.zeros((arr.shape[0], self.dialog_dim), dtype=np.float32)
                padded[:, : arr.shape[1]] = arr
                arr = padded
            df["_embedding"] = list(arr[:, : self.dialog_dim])
        elif embed_col in df.columns:
            df["_embedding"] = df[embed_col].map(lambda x: _parse_embedding_cell(x, self.dialog_dim))
        else:
            pref = [c for c in df.columns if str(c).startswith(embed_prefix)]
            if pref:
                arr = df[pref].to_numpy(dtype=np.float32)
                if arr.shape[1] < self.dialog_dim:
                    padded = np.zeros((arr.shape[0], self.dialog_dim), dtype=np.float32)
                    padded[:, : arr.shape[1]] = arr
                    arr = padded
                df["_embedding"] = list(arr[:, : self.dialog_dim])
            else:
                df["_embedding"] = [np.zeros(self.dialog_dim, dtype=np.float32) for _ in range(len(df))]

        return df.sort_values(tcol).reset_index(drop=True)

    def _get_client_df(self, grouped: Optional[pd.core.groupby.generic.DataFrameGroupBy], client_id: str) -> pd.DataFrame:
        if grouped is None:
            return pd.DataFrame()
        try:
            return grouped.get_group(client_id)
        except KeyError:
            return pd.DataFrame(columns=grouped.obj.columns)

    def _slice_window(
        self,
        df: pd.DataFrame,
        time_col: str,
        report_ts: pd.Timestamp,
        older_days: int,
        newer_days: int,
    ) -> pd.DataFrame:
        if df.empty:
            return df
        start_ts = report_ts - pd.Timedelta(days=older_days)
        end_ts = report_ts - pd.Timedelta(days=newer_days)
        m = (df[time_col] >= start_ts) & (df[time_col] < end_ts)
        return df.loc[m]

    def _build_buckets(self, start_days: int, end_days: int, bucket_days: int) -> List[Tuple[int, int]]:
        # 返回 (older, newer)，如 (30,23) 表示 [t-30d, t-23d)
        buckets: List[Tuple[int, int]] = []
        cur = start_days
        while cur > end_days:
            nxt = max(end_days, cur - bucket_days)
            buckets.append((cur, nxt))
            cur = nxt
        return buckets

    def _effective_end_days(self, key: str, legacy_default: int) -> int:
        if self.end_at_reporting_date:
            return 0
        return int(self.windows.get(key, legacy_default))

    def _dialog_pool(self, ddf: pd.DataFrame, report_ts: pd.Timestamp) -> Dict[str, Any]:
        if ddf.empty:
            zeros = np.zeros(self.dialog_dim, dtype=np.float32)
            return {
                "count": 0.0,
                "has": 0.0,
                "latest_gap": 999.0,
                "mean": zeros,
                "max": zeros,
                "latest": zeros,
                "attn": zeros,
            }

        embs = np.stack(ddf["_embedding"].values, axis=0).astype(np.float32)
        ts = pd.to_datetime(ddf[self.f_dialog["time"]])
        delta = (report_ts - ts).dt.total_seconds().values / 86400.0

        mean_emb = embs.mean(axis=0)
        max_emb = embs.max(axis=0)
        latest_idx = int(np.argmin(delta))
        latest_emb = embs[latest_idx]

        if self.use_dialog_attn_pool:
            w = np.exp(-np.clip(delta, 0, 3650) / 7.0)
            w = w / (w.sum() + 1e-12)
            attn_emb = (embs * w[:, None]).sum(axis=0)
        else:
            attn_emb = np.zeros(self.dialog_dim, dtype=np.float32)

        return {
            "count": float(len(ddf)),
            "has": 1.0,
            "latest_gap": float(np.min(delta)) if len(delta) > 0 else 999.0,
            "mean": mean_emb.astype(np.float32),
            "max": max_emb.astype(np.float32),
            "latest": latest_emb.astype(np.float32),
            "attn": attn_emb.astype(np.float32),
        }

    def _macro_token(
        self,
        trx_b: pd.DataFrame,
        geo_b: pd.DataFrame,
        dialog_b: pd.DataFrame,
        report_ts: pd.Timestamp,
        older: int,
        newer: int,
        pos: int,
        total: int,
    ) -> Dict[str, Any]:
        tcol = self.f_trx["time"]
        gcol = self.f_geo["time"]

        amount_col = self.f_trx.get("amount")
        evt = self.f_trx.get("event_type")
        subevt = self.f_trx.get("event_subtype")
        cur = self.f_trx.get("currency")
        src = self.f_trx.get("src_type")
        dst = self.f_trx.get("dst_type")

        g4 = self.f_geo.get("geohash_4")
        g5 = self.f_geo.get("geohash_5")
        g6 = self.f_geo.get("geohash_6")

        trx_count = float(len(trx_b))
        trx_active_days = float(pd.to_datetime(trx_b[tcol]).dt.floor("D").nunique()) if not trx_b.empty else 0.0
        amounts = trx_b[amount_col].to_numpy(dtype=np.float32) if amount_col in trx_b.columns else np.zeros((0,), dtype=np.float32)
        amount_stats = _amount_stats(amounts)

        event_counter = _counter(trx_b[evt]) if evt in trx_b.columns else {}
        subtype_counter = _counter(trx_b[subevt]) if subevt in trx_b.columns else {}
        currency_counter = _counter(trx_b[cur]) if cur in trx_b.columns else {}
        src_counter = _counter(trx_b[src]) if src in trx_b.columns else {}
        dst_counter = _counter(trx_b[dst]) if dst in trx_b.columns else {}

        evt_entropy = _entropy(event_counter)
        gap_mean, gap_std = _day_gap_stats(trx_b[tcol]) if tcol in trx_b.columns else (0.0, 0.0)
        weekend_ratio, daytime_ratio = _weekend_daynight_ratio(trx_b[tcol]) if tcol in trx_b.columns else (0.0, 0.0)

        geo_count = float(len(geo_b))
        geo_active_days = float(pd.to_datetime(geo_b[gcol]).dt.floor("D").nunique()) if not geo_b.empty else 0.0
        uniq_g4 = float(geo_b[g4].astype(str).nunique()) if g4 in geo_b.columns else 0.0
        uniq_g5 = float(geo_b[g5].astype(str).nunique()) if g5 in geo_b.columns else 0.0
        uniq_g6 = float(geo_b[g6].astype(str).nunique()) if g6 in geo_b.columns else 0.0

        geo_counter = _counter(geo_b[g4]) if g4 in geo_b.columns else {}
        main_geo_ratio = (max(geo_counter.values()) / geo_count) if geo_count > 0 else 0.0
        geo_switches = float(_space_switch_count(geo_b[g4]) if g4 in geo_b.columns else 0)
        geo_entropy = _entropy(geo_counter)

        if gcol in geo_b.columns and not geo_b.empty:
            dt = pd.to_datetime(geo_b[gcol])
            weekend = (dt.dt.weekday >= 5).sum()
            weekday = max(1, (dt.dt.weekday < 5).sum())
            weekend_weekday_diff = float(weekend / max(1, len(dt)) - weekday / max(1, len(dt)))
        else:
            weekend_weekday_diff = 0.0

        dpool = self._dialog_pool(dialog_b, report_ts)

        mid = (older + newer) / 2.0
        dense = [
            trx_count,
            trx_active_days,
            *amount_stats,
            evt_entropy,
            gap_mean,
            gap_std,
            weekend_ratio,
            daytime_ratio,
            geo_count,
            geo_active_days,
            uniq_g4,
            uniq_g5,
            uniq_g6,
            float(main_geo_ratio),
            geo_switches,
            geo_entropy,
            weekend_weekday_diff,
            dpool["count"],
            dpool["has"],
            dpool["latest_gap"],
            *dpool["mean"].tolist(),
            *dpool["max"].tolist(),
        ]
        if self.use_dialog_attn_pool:
            dense.extend(dpool["attn"].tolist())

        dense.extend([
            mid / 30.0,
            float(pos) / max(1, total - 1),
            float(np.log1p(mid)),
        ])

        cat = {
            "event_type_mode": _mode_or_default(trx_b[evt]) if evt in trx_b.columns else MISSING_CAT,
            "event_subtype_mode": _mode_or_default(trx_b[subevt]) if subevt in trx_b.columns else MISSING_CAT,
            "currency_mode": _mode_or_default(trx_b[cur]) if cur in trx_b.columns else MISSING_CAT,
            "src_type_mode": _mode_or_default(trx_b[src]) if src in trx_b.columns else MISSING_CAT,
            "dst_type_mode": _mode_or_default(trx_b[dst]) if dst in trx_b.columns else MISSING_CAT,
            "geo4_mode": _mode_or_default(geo_b[g4]) if g4 in geo_b.columns else MISSING_CAT,
        }
        dist = {
            "event_type": event_counter,
            "event_subtype": subtype_counter,
            "currency": currency_counter,
            "src_type": src_counter,
            "dst_type": dst_counter,
        }
        return {
            "dense": dense,
            "cat": cat,
            "dist": dist,
            "delta_t": float(mid),
            "mask": 1.0,
        }

    def _meso_token(
        self,
        trx_b: pd.DataFrame,
        geo_b: pd.DataFrame,
        dialog_b: pd.DataFrame,
        report_ts: pd.Timestamp,
        older: int,
        newer: int,
        pos: int,
        total: int,
    ) -> Dict[str, Any]:
        tcol = self.f_trx["time"]
        gcol = self.f_geo["time"]

        amount_col = self.f_trx.get("amount")
        evt = self.f_trx.get("event_type")
        subevt = self.f_trx.get("event_subtype")
        cur = self.f_trx.get("currency")
        g4 = self.f_geo.get("geohash_4")

        trx_count = float(len(trx_b))
        trx_active_days = float(pd.to_datetime(trx_b[tcol]).dt.floor("D").nunique()) if not trx_b.empty else 0.0
        amounts = trx_b[amount_col].to_numpy(dtype=np.float32) if amount_col in trx_b.columns else np.zeros((0,), dtype=np.float32)

        if amounts.size == 0:
            amount_mean, amount_std, amount_max, amount_sum = 0.0, 0.0, 0.0, 0.0
        else:
            amount_mean = float(np.mean(amounts))
            amount_std = float(np.std(amounts))
            amount_max = float(np.max(amounts))
            amount_sum = float(np.sum(amounts))

        event_counter = _counter(trx_b[evt]) if evt in trx_b.columns else {}
        subtype_counter = _counter(trx_b[subevt]) if subevt in trx_b.columns else {}
        currency_counter = _counter(trx_b[cur]) if cur in trx_b.columns else {}
        evt_entropy = _entropy(event_counter)

        amount_vol = float(amount_std / (abs(amount_mean) + 1e-6)) if trx_count > 0 else 0.0
        density_change = _daily_density_change(trx_b[tcol]) if tcol in trx_b.columns else 0.0

        geo_count = float(len(geo_b))
        geo_counter = _counter(geo_b[g4]) if g4 in geo_b.columns else {}
        geo_switches = float(_space_switch_count(geo_b[g4]) if g4 in geo_b.columns else 0)
        geo_active = float(geo_b[g4].astype(str).nunique()) if g4 in geo_b.columns else 0.0
        geo_main_ratio = max(geo_counter.values()) / geo_count if geo_count > 0 else 0.0
        geo_entropy = _entropy(geo_counter)

        dpool = self._dialog_pool(dialog_b, report_ts)

        mid = (older + newer) / 2.0
        dense = [
            trx_count,
            trx_active_days,
            amount_mean,
            amount_std,
            amount_max,
            amount_sum,
            evt_entropy,
            amount_vol,
            density_change,
            geo_count,
            geo_switches,
            geo_active,
            float(geo_main_ratio),
            geo_entropy,
            dpool["count"],
            dpool["has"],
            dpool["latest_gap"],
            *dpool["latest"].tolist(),
            *dpool["mean"].tolist(),
            mid / 7.0,
            float(pos) / max(1, total - 1),
            float(np.log1p(mid)),
        ]

        cat = {
            "event_type_mode": _mode_or_default(trx_b[evt]) if evt in trx_b.columns else MISSING_CAT,
            "event_subtype_mode": _mode_or_default(trx_b[subevt]) if subevt in trx_b.columns else MISSING_CAT,
            "currency_mode": _mode_or_default(trx_b[cur]) if cur in trx_b.columns else MISSING_CAT,
            "geo4_mode": _mode_or_default(geo_b[g4]) if g4 in geo_b.columns else MISSING_CAT,
        }
        dist = {
            "event_type": event_counter,
            "event_subtype": subtype_counter,
            "currency": currency_counter,
            "geohash_4": geo_counter,
        }

        return {
            "dense": dense,
            "cat": cat,
            "dist": dist,
            "delta_t": float(mid),
            "mask": 1.0,
        }

    def _micro_events(
        self,
        trx_m: pd.DataFrame,
        geo_m: pd.DataFrame,
        report_ts: pd.Timestamp,
    ) -> List[Dict[str, Any]]:
        events: List[Tuple[pd.Timestamp, Dict[str, Any]]] = []

        tcol = self.f_trx["time"]
        amount_col = self.f_trx.get("amount")
        evt = self.f_trx.get("event_type")
        subevt = self.f_trx.get("event_subtype")
        cur = self.f_trx.get("currency")
        src = self.f_trx.get("src_type")
        dst = self.f_trx.get("dst_type")

        for _, row in trx_m.iterrows():
            ts = row[tcol]
            delta = (report_ts - ts).total_seconds() / 86400.0
            hour = float(ts.hour)
            dow = float(ts.weekday())
            is_weekend = 1.0 if ts.weekday() >= 5 else 0.0
            is_night = 1.0 if (ts.hour < 6 or ts.hour >= 22) else 0.0
            time_bucket = float(min(int(delta), self.micro_days))

            amount = float(row.get(amount_col, 0.0))
            trx_dense = [amount, float(np.log1p(abs(amount)))]
            trx_cat = {
                "event_type": str(row.get(evt, MISSING_CAT)) if evt else MISSING_CAT,
                "event_subtype": str(row.get(subevt, MISSING_CAT)) if subevt else MISSING_CAT,
                "currency": str(row.get(cur, MISSING_CAT)) if cur else MISSING_CAT,
                "src_type": str(row.get(src, MISSING_CAT)) if src else MISSING_CAT,
                "dst_type": str(row.get(dst, MISSING_CAT)) if dst else MISSING_CAT,
            }
            geo_cat = {"geohash_4": MISSING_CAT, "geohash_5": MISSING_CAT, "geohash_6": MISSING_CAT}
            time_feat = [delta, dow, hour, is_weekend, is_night, time_bucket]

            events.append(
                (
                    ts,
                    {
                        "trx_dense": trx_dense,
                        "trx_cat": trx_cat,
                        "geo_cat": geo_cat,
                        "time_feat": time_feat,
                        "delta_t": float(delta),
                        "modality_id": 1.0,
                        "mask": 1.0,
                    },
                )
            )

        gcol = self.f_geo["time"]
        g4 = self.f_geo.get("geohash_4")
        g5 = self.f_geo.get("geohash_5")
        g6 = self.f_geo.get("geohash_6")

        for _, row in geo_m.iterrows():
            ts = row[gcol]
            delta = (report_ts - ts).total_seconds() / 86400.0
            hour = float(ts.hour)
            dow = float(ts.weekday())
            is_weekend = 1.0 if ts.weekday() >= 5 else 0.0
            is_night = 1.0 if (ts.hour < 6 or ts.hour >= 22) else 0.0
            time_bucket = float(min(int(delta), self.micro_days))

            trx_dense = [0.0, 0.0]
            trx_cat = {
                "event_type": MISSING_CAT,
                "event_subtype": MISSING_CAT,
                "currency": MISSING_CAT,
                "src_type": MISSING_CAT,
                "dst_type": MISSING_CAT,
            }
            geo_cat = {
                "geohash_4": str(row.get(g4, MISSING_CAT)) if g4 else MISSING_CAT,
                "geohash_5": str(row.get(g5, MISSING_CAT)) if g5 else MISSING_CAT,
                "geohash_6": str(row.get(g6, MISSING_CAT)) if g6 else MISSING_CAT,
            }
            time_feat = [delta, dow, hour, is_weekend, is_night, time_bucket]
            events.append(
                (
                    ts,
                    {
                        "trx_dense": trx_dense,
                        "trx_cat": trx_cat,
                        "geo_cat": geo_cat,
                        "time_feat": time_feat,
                        "delta_t": float(delta),
                        "modality_id": 2.0,
                        "mask": 1.0,
                    },
                )
            )

        if not events:
            return [
                {
                    "trx_dense": [0.0, 0.0],
                    "trx_cat": {
                        "event_type": MISSING_CAT,
                        "event_subtype": MISSING_CAT,
                        "currency": MISSING_CAT,
                        "src_type": MISSING_CAT,
                        "dst_type": MISSING_CAT,
                    },
                    "geo_cat": {"geohash_4": MISSING_CAT, "geohash_5": MISSING_CAT, "geohash_6": MISSING_CAT},
                    "time_feat": [float(self.micro_days), 0.0, 0.0, 0.0, 0.0, float(self.micro_days)],
                    "delta_t": float(self.micro_days),
                    "modality_id": 0.0,
                    "mask": 0.0,
                }
            ]

        events = sorted(events, key=lambda x: x[0])
        if len(events) > self.micro_max_events:
            events = events[-self.micro_max_events :]
        return [e[1] for e in events]

    def build_sample(self, row: pd.Series) -> Dict[str, Any]:
        client_id = str(row[self.client_col])
        report_ts = pd.to_datetime(row[self.report_col], errors="coerce")
        if pd.isna(report_ts):
            raise ValueError(f"Invalid reporting date: {row[self.report_col]}")

        trx_c = self._get_client_df(self.trx_grouped, client_id)
        geo_c = self._get_client_df(self.geo_grouped, client_id)
        dlg_c = self._get_client_df(self.dialog_grouped, client_id)

        # 严格防泄漏：任何用于构造输入的事件必须早于 reporting_date
        trx_c = trx_c[trx_c[self.f_trx["time"]] < report_ts]
        geo_c = geo_c[geo_c[self.f_geo["time"]] < report_ts]
        dlg_c = dlg_c[dlg_c[self.f_dialog["time"]] < report_ts]

        macro_buckets = self._build_buckets(
            int(self.windows["macro_start_days"]),
            self._effective_end_days("macro_end_days", 30),
            int(self.windows["macro_bucket_days"]),
        )
        meso_buckets = self._build_buckets(
            int(self.windows["meso_start_days"]),
            self._effective_end_days("meso_end_days", 8),
            int(self.windows["meso_bucket_days"]),
        )

        macro_tokens = []
        for i, (older, newer) in enumerate(macro_buckets):
            trx_b = self._slice_window(trx_c, self.f_trx["time"], report_ts, older, newer)
            geo_b = self._slice_window(geo_c, self.f_geo["time"], report_ts, older, newer)
            dlg_b = self._slice_window(dlg_c, self.f_dialog["time"], report_ts, older, newer)
            macro_tokens.append(self._macro_token(trx_b, geo_b, dlg_b, report_ts, older, newer, i, len(macro_buckets)))

        meso_tokens = []
        for i, (older, newer) in enumerate(meso_buckets):
            trx_b = self._slice_window(trx_c, self.f_trx["time"], report_ts, older, newer)
            geo_b = self._slice_window(geo_c, self.f_geo["time"], report_ts, older, newer)
            dlg_b = self._slice_window(dlg_c, self.f_dialog["time"], report_ts, older, newer)
            meso_tokens.append(self._meso_token(trx_b, geo_b, dlg_b, report_ts, older, newer, i, len(meso_buckets)))

        micro_trx = self._slice_window(trx_c, self.f_trx["time"], report_ts, self.micro_days, 0)
        micro_geo = self._slice_window(geo_c, self.f_geo["time"], report_ts, self.micro_days, 0)
        micro_events = self._micro_events(micro_trx, micro_geo, report_ts)

        labels = []
        for c in self.label_cols:
            v = row[c] if c in row.index else 0.0
            if pd.isna(v):
                v = 0.0
            labels.append(float(v))

        return {
            "client_id": client_id,
            "reporting_date": str(report_ts.date()),
            "label": np.asarray(labels, dtype=np.float32),
            "macro_tokens": macro_tokens,
            "meso_tokens": meso_tokens,
            "micro_events": micro_events,
        }

    def build_samples(self, targets_df: pd.DataFrame, show_progress: bool = True) -> List[Dict[str, Any]]:
        iterator = targets_df.iterrows()
        if show_progress:
            iterator = tqdm(iterator, total=len(targets_df), desc="Build features")

        samples: List[Dict[str, Any]] = []
        for _, row in iterator:
            samples.append(self.build_sample(row))
        return samples
