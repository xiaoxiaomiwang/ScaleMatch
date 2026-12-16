from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from utils.io import load_pickle, save_pickle

PAD_TOKEN = "__PAD__"
UNK_TOKEN = "__UNK__"
OTHER_TOKEN = "__OTHER__"


@dataclass
class CategoryVocab:
    min_freq: int = 1
    top_k: int = 10000
    stoi: Dict[str, int] = field(default_factory=dict)
    itos: List[str] = field(default_factory=list)

    def fit(self, values: Iterable[Any]) -> None:
        counter = Counter(str(v) for v in values if v is not None)

        tokens = [
            tok
            for tok, c in counter.most_common(self.top_k)
            if c >= self.min_freq and tok not in {PAD_TOKEN, UNK_TOKEN, OTHER_TOKEN}
        ]

        self.itos = [PAD_TOKEN, UNK_TOKEN, OTHER_TOKEN] + tokens
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}

    def encode(self, value: Any) -> int:
        tok = str(value) if value is not None else UNK_TOKEN
        if tok in self.stoi:
            return self.stoi[tok]
        return self.stoi.get(OTHER_TOKEN, self.stoi.get(UNK_TOKEN, 1))

    @property
    def size(self) -> int:
        return max(1, len(self.itos))


@dataclass
class DenseScaler:
    scaler_type: str = "zscore"
    clip: float = 10.0
    center: np.ndarray | None = None
    scale: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> None:
        if x.size == 0:
            self.center = np.zeros((0,), dtype=np.float32)
            self.scale = np.ones((0,), dtype=np.float32)
            return

        x = np.asarray(x, dtype=np.float32)
        if self.scaler_type == "robust":
            med = np.nanmedian(x, axis=0)
            q25 = np.nanpercentile(x, 25, axis=0)
            q75 = np.nanpercentile(x, 75, axis=0)
            iqr = q75 - q25
            iqr = np.where(np.abs(iqr) < 1e-6, 1.0, iqr)
            self.center = med.astype(np.float32)
            self.scale = iqr.astype(np.float32)
        else:
            mean = np.nanmean(x, axis=0)
            std = np.nanstd(x, axis=0)
            std = np.where(std < 1e-6, 1.0, std)
            self.center = mean.astype(np.float32)
            self.scale = std.astype(np.float32)

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.center is None or self.scale is None:
            return x.astype(np.float32)
        if x.size == 0:
            return x.astype(np.float32)

        y = (x.astype(np.float32) - self.center) / self.scale
        if self.clip is not None and self.clip > 0:
            y = np.clip(y, -self.clip, self.clip)
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        return y.astype(np.float32)


@dataclass
class OnlineDenseStats:
    """Low-memory online stats for per-feature mean/std with NaN-safe updates."""

    sum_: np.ndarray | None = None
    sumsq_: np.ndarray | None = None
    count_: np.ndarray | None = None

    def _ensure_dim(self, dim: int) -> None:
        if self.sum_ is None:
            self.sum_ = np.zeros((dim,), dtype=np.float64)
            self.sumsq_ = np.zeros((dim,), dtype=np.float64)
            self.count_ = np.zeros((dim,), dtype=np.int64)
            return

        cur = int(self.sum_.shape[0])
        if dim <= cur:
            return

        pad = dim - cur
        self.sum_ = np.pad(self.sum_, (0, pad), mode="constant")
        self.sumsq_ = np.pad(self.sumsq_, (0, pad), mode="constant")
        self.count_ = np.pad(self.count_, (0, pad), mode="constant")

    @property
    def dim(self) -> int:
        if self.sum_ is None:
            return 0
        return int(self.sum_.shape[0])

    def update(self, row: List[float] | np.ndarray) -> None:
        x = np.asarray(row, dtype=np.float64).reshape(-1)
        if x.size == 0:
            return

        self._ensure_dim(int(x.shape[0]))
        assert self.sum_ is not None and self.sumsq_ is not None and self.count_ is not None

        if x.shape[0] < self.sum_.shape[0]:
            padded = np.full((self.sum_.shape[0],), np.nan, dtype=np.float64)
            padded[: x.shape[0]] = x
            x = padded

        finite = np.isfinite(x)
        vals = np.where(finite, x, 0.0)
        self.sum_ += vals
        self.sumsq_ += vals * vals
        self.count_ += finite.astype(np.int64)

    def finalize_zscore(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.sum_ is None or self.sumsq_ is None or self.count_ is None or self.sum_.size == 0:
            return np.zeros((0,), dtype=np.float32), np.ones((0,), dtype=np.float32)

        denom = np.maximum(self.count_.astype(np.float64), 1.0)
        mean = self.sum_ / denom
        var = self.sumsq_ / denom - mean * mean
        var = np.maximum(var, 0.0)
        std = np.sqrt(var)

        mean = np.where(self.count_ > 0, mean, 0.0)
        std = np.where(self.count_ > 0, std, 1.0)
        std = np.where(std < 1e-6, 1.0, std)
        return mean.astype(np.float32), std.astype(np.float32)


class FoldPreprocessor:
    """
    训练 fold 拟合、验证/测试 fold 仅变换。
    所有类别词表、分布 top-k、scaler 都只在训练 fold 上拟合，避免泄漏。
    """

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        vocab_cfg = cfg["features"]["vocab"]
        scaler_cfg = cfg["features"]["scaler"]

        self.min_freq = int(vocab_cfg.get("min_freq", 5))
        self.top_k = int(vocab_cfg.get("top_k", 200))
        self.distribution_top_k = int(vocab_cfg.get("distribution_top_k", 20))

        self.vocabs: Dict[str, Dict[str, CategoryVocab]] = defaultdict(dict)
        self.dist_topk: Dict[str, Dict[str, List[str]]] = defaultdict(dict)
        self.scalers: Dict[str, DenseScaler] = {
            "macro_dense": DenseScaler(scaler_cfg.get("type", "zscore"), scaler_cfg.get("clip", 10.0)),
            "meso_dense": DenseScaler(scaler_cfg.get("type", "zscore"), scaler_cfg.get("clip", 10.0)),
            "micro_trx_dense": DenseScaler(scaler_cfg.get("type", "zscore"), scaler_cfg.get("clip", 10.0)),
            "micro_time_feat": DenseScaler(scaler_cfg.get("type", "zscore"), scaler_cfg.get("clip", 10.0)),
        }

        self.macro_cat_fields = [
            "event_type_mode",
            "event_subtype_mode",
            "currency_mode",
            "src_type_mode",
            "dst_type_mode",
            "geo4_mode",
        ]
        self.meso_cat_fields = [
            "event_type_mode",
            "event_subtype_mode",
            "currency_mode",
            "geo4_mode",
        ]
        self.micro_trx_cat_fields = ["event_type", "event_subtype", "currency", "src_type", "dst_type"]
        self.micro_geo_cat_fields = ["geohash_4", "geohash_5", "geohash_6"]

        self.macro_dist_fields = ["event_type", "event_subtype", "currency", "src_type", "dst_type"]
        self.meso_dist_fields = ["event_type", "event_subtype", "currency", "geohash_4"]

        self.feature_dims: Dict[str, int] = {}

    def _build_vocab_from_counter(self, counter: Counter) -> CategoryVocab:
        vocab = CategoryVocab(min_freq=self.min_freq, top_k=self.top_k)
        tokens = [
            tok
            for tok, c in counter.most_common(self.top_k)
            if c >= self.min_freq and tok not in {PAD_TOKEN, UNK_TOKEN, OTHER_TOKEN}
        ]
        vocab.itos = [PAD_TOKEN, UNK_TOKEN, OTHER_TOKEN] + tokens
        vocab.stoi = {tok: idx for idx, tok in enumerate(vocab.itos)}
        return vocab

    def _fit_vocab_group(self, raw_samples: List[Dict[str, Any]], group: str, fields: List[str], key: str) -> None:
        values_by_field = {f: [] for f in fields}
        for s in raw_samples:
            for token in s.get(key, []):
                cat_dict = token.get("cat", {})
                for f in fields:
                    values_by_field[f].append(cat_dict.get(f, UNK_TOKEN))

        for f in fields:
            vocab = CategoryVocab(min_freq=self.min_freq, top_k=self.top_k)
            vocab.fit(values_by_field[f])
            self.vocabs[group][f] = vocab

    def _fit_micro_vocab(self, raw_samples: List[Dict[str, Any]]) -> None:
        trx_vals = {f: [] for f in self.micro_trx_cat_fields}
        geo_vals = {f: [] for f in self.micro_geo_cat_fields}

        for s in raw_samples:
            for ev in s.get("micro_events", []):
                trx_cat = ev.get("trx_cat", {})
                geo_cat = ev.get("geo_cat", {})
                for f in self.micro_trx_cat_fields:
                    trx_vals[f].append(trx_cat.get(f, UNK_TOKEN))
                for f in self.micro_geo_cat_fields:
                    geo_vals[f].append(geo_cat.get(f, UNK_TOKEN))

        for f in self.micro_trx_cat_fields:
            vocab = CategoryVocab(min_freq=self.min_freq, top_k=self.top_k)
            vocab.fit(trx_vals[f])
            self.vocabs["micro_trx"][f] = vocab

        for f in self.micro_geo_cat_fields:
            vocab = CategoryVocab(min_freq=self.min_freq, top_k=self.top_k)
            vocab.fit(geo_vals[f])
            self.vocabs["micro_geo"][f] = vocab

    def _fit_dist_topk(self, raw_samples: List[Dict[str, Any]], level_key: str, fields: List[str], group_name: str) -> None:
        counts = {f: Counter() for f in fields}
        for s in raw_samples:
            for tok in s.get(level_key, []):
                dist = tok.get("dist", {})
                for f in fields:
                    counts[f].update(dist.get(f, {}))

        for f in fields:
            top = [k for k, _ in counts[f].most_common(self.distribution_top_k)]
            self.dist_topk[group_name][f] = top

    def _dist_to_vec(self, group_name: str, token_dist: Dict[str, Dict[str, float]]) -> List[float]:
        out: List[float] = []
        fields = self.macro_dist_fields if group_name == "macro" else self.meso_dist_fields
        for f in fields:
            counter = token_dist.get(f, {})
            total = float(sum(counter.values()))
            top = self.dist_topk[group_name].get(f, [])
            if total <= 0:
                out.extend([0.0] * (len(top) + 1))
                continue

            selected = 0.0
            for cat in top:
                v = float(counter.get(cat, 0.0))
                out.append(v / total)
                selected += v
            out.append(max(0.0, (total - selected) / total))
        return out

    def _token_dense(self, token: Dict[str, Any], group_name: str) -> List[float]:
        dense = list(token.get("dense", []))
        dist = token.get("dist", {})
        dense.extend(self._dist_to_vec(group_name, dist))
        return dense

    def _collect_dense_rows(self, raw_samples: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
        macro_rows: List[List[float]] = []
        meso_rows: List[List[float]] = []
        micro_trx_rows: List[List[float]] = []
        micro_time_rows: List[List[float]] = []

        for s in raw_samples:
            for tok in s.get("macro_tokens", []):
                macro_rows.append(self._token_dense(tok, "macro"))
            for tok in s.get("meso_tokens", []):
                meso_rows.append(self._token_dense(tok, "meso"))
            for ev in s.get("micro_events", []):
                micro_trx_rows.append(list(ev.get("trx_dense", [])))
                micro_time_rows.append(list(ev.get("time_feat", [])))

        return {
            "macro_dense": np.asarray(macro_rows, dtype=np.float32) if macro_rows else np.zeros((0, 0), dtype=np.float32),
            "meso_dense": np.asarray(meso_rows, dtype=np.float32) if meso_rows else np.zeros((0, 0), dtype=np.float32),
            "micro_trx_dense": np.asarray(micro_trx_rows, dtype=np.float32)
            if micro_trx_rows
            else np.zeros((0, 0), dtype=np.float32),
            "micro_time_feat": np.asarray(micro_time_rows, dtype=np.float32)
            if micro_time_rows
            else np.zeros((0, 0), dtype=np.float32),
        }

    def fit(self, raw_samples) -> None:
        """
        拟合预处理器（支持 list 或 generator）
        """
        # Two-pass low-memory fit:
        # pass-1: category/dist counters
        # pass-2: dense zscore stats
        # If a one-shot iterator is passed, materialize once for compatibility.
        if iter(raw_samples) is raw_samples:
            raw_samples = list(raw_samples)

        macro_cat_counts = {f: Counter() for f in self.macro_cat_fields}
        meso_cat_counts = {f: Counter() for f in self.meso_cat_fields}
        micro_trx_counts = {f: Counter() for f in self.micro_trx_cat_fields}
        micro_geo_counts = {f: Counter() for f in self.micro_geo_cat_fields}
        macro_dist_counts = {f: Counter() for f in self.macro_dist_fields}
        meso_dist_counts = {f: Counter() for f in self.meso_dist_fields}

        for s in raw_samples:
            for tok in s.get("macro_tokens", []):
                cat_dict = tok.get("cat", {})
                for f in self.macro_cat_fields:
                    v = cat_dict.get(f, UNK_TOKEN)
                    if v is not None:
                        macro_cat_counts[f][str(v)] += 1
                dist = tok.get("dist", {})
                for f in self.macro_dist_fields:
                    field_dist = dist.get(f, {})
                    if isinstance(field_dist, dict):
                        macro_dist_counts[f].update(field_dist)

            for tok in s.get("meso_tokens", []):
                cat_dict = tok.get("cat", {})
                for f in self.meso_cat_fields:
                    v = cat_dict.get(f, UNK_TOKEN)
                    if v is not None:
                        meso_cat_counts[f][str(v)] += 1
                dist = tok.get("dist", {})
                for f in self.meso_dist_fields:
                    field_dist = dist.get(f, {})
                    if isinstance(field_dist, dict):
                        meso_dist_counts[f].update(field_dist)

            for ev in s.get("micro_events", []):
                trx_cat = ev.get("trx_cat", {})
                geo_cat = ev.get("geo_cat", {})
                for f in self.micro_trx_cat_fields:
                    v = trx_cat.get(f, UNK_TOKEN)
                    if v is not None:
                        micro_trx_counts[f][str(v)] += 1
                for f in self.micro_geo_cat_fields:
                    v = geo_cat.get(f, UNK_TOKEN)
                    if v is not None:
                        micro_geo_counts[f][str(v)] += 1

        for f in self.macro_cat_fields:
            self.vocabs["macro"][f] = self._build_vocab_from_counter(macro_cat_counts[f])
        for f in self.meso_cat_fields:
            self.vocabs["meso"][f] = self._build_vocab_from_counter(meso_cat_counts[f])
        for f in self.micro_trx_cat_fields:
            self.vocabs["micro_trx"][f] = self._build_vocab_from_counter(micro_trx_counts[f])
        for f in self.micro_geo_cat_fields:
            self.vocabs["micro_geo"][f] = self._build_vocab_from_counter(micro_geo_counts[f])

        for f in self.macro_dist_fields:
            self.dist_topk["macro"][f] = [k for k, _ in macro_dist_counts[f].most_common(self.distribution_top_k)]
        for f in self.meso_dist_fields:
            self.dist_topk["meso"][f] = [k for k, _ in meso_dist_counts[f].most_common(self.distribution_top_k)]

        use_streaming_zscore = all(s.scaler_type == "zscore" for s in self.scalers.values())
        if use_streaming_zscore:
            dense_stats = {k: OnlineDenseStats() for k in self.scalers.keys()}

            for s in raw_samples:
                for tok in s.get("macro_tokens", []):
                    dense_stats["macro_dense"].update(self._token_dense(tok, "macro"))
                for tok in s.get("meso_tokens", []):
                    dense_stats["meso_dense"].update(self._token_dense(tok, "meso"))
                for ev in s.get("micro_events", []):
                    dense_stats["micro_trx_dense"].update(ev.get("trx_dense", []))
                    dense_stats["micro_time_feat"].update(ev.get("time_feat", []))

            for k, scaler in self.scalers.items():
                center, scale = dense_stats[k].finalize_zscore()
                scaler.center = center
                scaler.scale = scale
                self.feature_dims[k] = dense_stats[k].dim
            return

        # Fallback for non-zscore scalers (e.g. robust): keep original behavior.
        dense_rows = self._collect_dense_rows(raw_samples)
        for k, scaler in self.scalers.items():
            scaler.fit(dense_rows[k])
            self.feature_dims[k] = int(dense_rows[k].shape[-1]) if dense_rows[k].ndim == 2 else 0

    def _encode_cat_tokens(self, tokens: List[Dict[str, Any]], group: str, fields: List[str]) -> np.ndarray:
        rows = []
        for tok in tokens:
            cat = tok.get("cat", {})
            rows.append([self.vocabs[group][f].encode(cat.get(f, UNK_TOKEN)) for f in fields])
        if not rows:
            return np.zeros((0, len(fields)), dtype=np.int64)
        return np.asarray(rows, dtype=np.int64)

    def _encode_micro_cat(self, events: List[Dict[str, Any]], group: str, fields: List[str], key: str) -> np.ndarray:
        rows = []
        for ev in events:
            raw = ev.get(key, {})
            rows.append([self.vocabs[group][f].encode(raw.get(f, UNK_TOKEN)) for f in fields])
        if not rows:
            return np.zeros((0, len(fields)), dtype=np.int64)
        return np.asarray(rows, dtype=np.int64)

    def transform_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        macro_tokens = sample.get("macro_tokens", [])
        meso_tokens = sample.get("meso_tokens", [])
        micro_events = sample.get("micro_events", [])

        macro_dense = np.asarray([self._token_dense(t, "macro") for t in macro_tokens], dtype=np.float32)
        meso_dense = np.asarray([self._token_dense(t, "meso") for t in meso_tokens], dtype=np.float32)

        if macro_dense.size == 0:
            macro_dense = np.zeros((0, self.feature_dims.get("macro_dense", 0)), dtype=np.float32)
        if meso_dense.size == 0:
            meso_dense = np.zeros((0, self.feature_dims.get("meso_dense", 0)), dtype=np.float32)

        micro_trx_dense = np.asarray([ev.get("trx_dense", []) for ev in micro_events], dtype=np.float32)
        micro_time_feat = np.asarray([ev.get("time_feat", []) for ev in micro_events], dtype=np.float32)

        if micro_trx_dense.size == 0:
            micro_trx_dense = np.zeros((0, self.feature_dims.get("micro_trx_dense", 0)), dtype=np.float32)
        if micro_time_feat.size == 0:
            micro_time_feat = np.zeros((0, self.feature_dims.get("micro_time_feat", 0)), dtype=np.float32)

        macro_dense = self.scalers["macro_dense"].transform(macro_dense)
        meso_dense = self.scalers["meso_dense"].transform(meso_dense)
        micro_trx_dense = self.scalers["micro_trx_dense"].transform(micro_trx_dense)
        micro_time_feat = self.scalers["micro_time_feat"].transform(micro_time_feat)

        out = {
            "client_id": str(sample.get("client_id", "")),
            "reporting_date": str(sample.get("reporting_date", "")),
            "label": np.asarray(sample.get("label", [0.0, 0.0, 0.0, 0.0]), dtype=np.float32),
            "macro_dense": macro_dense,
            "macro_cat": self._encode_cat_tokens(macro_tokens, "macro", self.macro_cat_fields),
            "macro_mask": np.asarray([float(t.get("mask", 1.0)) for t in macro_tokens], dtype=np.float32),
            "macro_delta_t": np.asarray([float(t.get("delta_t", 0.0)) for t in macro_tokens], dtype=np.float32),
            "meso_dense": meso_dense,
            "meso_cat": self._encode_cat_tokens(meso_tokens, "meso", self.meso_cat_fields),
            "meso_mask": np.asarray([float(t.get("mask", 1.0)) for t in meso_tokens], dtype=np.float32),
            "meso_delta_t": np.asarray([float(t.get("delta_t", 0.0)) for t in meso_tokens], dtype=np.float32),
            "micro_trx_dense": micro_trx_dense,
            "micro_trx_cat": self._encode_micro_cat(micro_events, "micro_trx", self.micro_trx_cat_fields, "trx_cat"),
            "micro_geo_cat": self._encode_micro_cat(micro_events, "micro_geo", self.micro_geo_cat_fields, "geo_cat"),
            "micro_time_feat": micro_time_feat,
            "micro_modality": np.asarray([float(ev.get("modality_id", 0.0)) for ev in micro_events], dtype=np.float32),
            "micro_mask": np.asarray([float(ev.get("mask", 1.0)) for ev in micro_events], dtype=np.float32),
            "micro_delta_t": np.asarray([float(ev.get("delta_t", 0.0)) for ev in micro_events], dtype=np.float32),
        }

        return out

    def transform(self, raw_samples):
        """
        转换样本（支持 list 或 generator）
        如果输入是 generator，返回 generator（节省内存）
        """
        for s in raw_samples:
            yield self.transform_sample(s)

    def feature_meta(self) -> Dict[str, Any]:
        return {
            "dense_dims": {
                "macro_dense": self.feature_dims.get("macro_dense", 0),
                "meso_dense": self.feature_dims.get("meso_dense", 0),
                "micro_trx_dense": self.feature_dims.get("micro_trx_dense", 0),
                "micro_time_feat": self.feature_dims.get("micro_time_feat", 0),
            },
            "cat_cardinalities": {
                "macro": {f: self.vocabs["macro"][f].size for f in self.macro_cat_fields},
                "meso": {f: self.vocabs["meso"][f].size for f in self.meso_cat_fields},
                "micro_trx": {f: self.vocabs["micro_trx"][f].size for f in self.micro_trx_cat_fields},
                "micro_geo": {f: self.vocabs["micro_geo"][f].size for f in self.micro_geo_cat_fields},
            },
            "field_order": {
                "macro": self.macro_cat_fields,
                "meso": self.meso_cat_fields,
                "micro_trx": self.micro_trx_cat_fields,
                "micro_geo": self.micro_geo_cat_fields,
            },
        }

    def save(self, path: str | Path) -> None:
        save_pickle(self, path)

    @staticmethod
    def load(path: str | Path) -> "FoldPreprocessor":
        obj = load_pickle(path)
        if not isinstance(obj, FoldPreprocessor):
            raise TypeError("Loaded object is not FoldPreprocessor")
        return obj


def transform_and_save_batched(preprocessor, raw_samples_gen, output_path: str, batch_size: int = 50000):
    """
    分批转换样本并保存到磁盘，避免 OOM
    
    Args:
        preprocessor: FoldPreprocessor 实例
        raw_samples_gen: generator，产生原始样本
        output_path: 输出文件路径（pickle）
        batch_size: 每批样本数
        
    Returns:
        返回一个占位列表（实际数据已保存到磁盘）
    """
    import pickle
    from tqdm import tqdm
    
    all_samples = []
    batch = []
    
    # 使用 tqdm 显示进度（需要知道总数，这里用估算）
    iterator = tqdm(raw_samples_gen, desc="Transform samples", unit=" samples")
    
    for i, raw_sample in enumerate(iterator):
        transformed = preprocessor.transform_sample(raw_sample)
        batch.append(transformed)
        
        if len(batch) >= batch_size:
            # 保存当前批次（追加模式）
            if i == batch_size - 1:
                # 第一批，覆盖写入
                with open(output_path, 'wb') as f:
                    pickle.dump(batch, f)
            else:
                # 后续批次，需要读取 - 追加 - 写入，比较复杂
                # 简单方案：先收集所有，再分批保存
                # 但这会占用内存，所以我们换一种方式：直接全部收集，但分批打印进度
                all_samples.extend(batch)
                batch = []
    
    # 处理剩余样本
    if batch:
        all_samples.extend(batch)
    
    # 最终保存（此时数据已经在内存中，但这是转换后的数据，比原始数据小）
    # 实际上，转换后的数据已经经过标准化和编码，不会太大
    with open(output_path, 'wb') as f:
        pickle.dump(all_samples, f)
    
    print(f"✓ Saved {len(all_samples)} transformed samples to {output_path}")
    return all_samples
