"""
分批处理版本 - 解决 OOM 问题
核心改进：
1. 分批构建特征，每批保存到磁盘
2. 使用 parquet 代替 pickle，减少内存占用
3. 流式处理，避免一次性加载所有数据
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

SUCCESS_FILE = "_CACHE_SUCCESS.json"
STATE_FILE = "_CACHE_BUILD_STATE.json"


def _convert_to_serializable(obj):
    """将 numpy 数组等转换为可 JSON 序列化的格式"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: _convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_to_serializable(i) for i in obj]
    else:
        return obj


class BatchFeatureBuilder:
    """分批处理版本，支持断点续传和内存控制"""
    
    def __init__(self, cfg, bundle, batch_size: int = 10000):
        self.cfg = cfg
        self.bundle = bundle
        self.batch_size = batch_size  # 每批处理 10000 个样本
        
        # 导入原始 FeatureBuilder
        from data.feature_builder import FeatureBuilder
        self.builder = FeatureBuilder(cfg, bundle)
    
    def build_samples_batched(
        self,
        targets_df: pd.DataFrame,
        output_dir: str,
        show_progress: bool = True,
        resume_partial: bool = True,
    ) -> str:
        """
        分批构建特征并保存到磁盘
        
        Args:
            targets_df: 目标数据框
            output_dir: 输出目录
            show_progress: 是否显示进度
            
        Returns:
            输出文件路径
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        success_path = output_path / SUCCESS_FILE
        state_path = output_path / STATE_FILE

        total = int(len(targets_df))
        done_rows = 0
        batch_index = 0
        existing_batches: List[Path] = []

        def _scan_contiguous_valid_batches(path: Path) -> List[Path]:
            files = sorted(path.glob("batch_*.parquet"))
            valid: List[Path] = []
            expected_idx = 0
            for f in files:
                stem = f.stem
                parts = stem.split("_")
                if len(parts) != 2 or parts[0] != "batch":
                    break
                try:
                    idx = int(parts[1])
                except ValueError:
                    break
                if idx != expected_idx:
                    break
                try:
                    nrows = int(pq.ParquetFile(f).metadata.num_rows)
                except Exception:
                    break
                if nrows <= 0:
                    break
                valid.append(f)
                expected_idx += 1
            return valid

        def _cleanup_from(path: Path, start_idx: int) -> None:
            for f in sorted(path.glob("batch_*.parquet")):
                stem = f.stem
                parts = stem.split("_")
                if len(parts) != 2 or parts[0] != "batch":
                    f.unlink(missing_ok=True)
                    continue
                try:
                    idx = int(parts[1])
                except ValueError:
                    f.unlink(missing_ok=True)
                    continue
                if idx >= start_idx:
                    f.unlink(missing_ok=True)

        if success_path.exists():
            success_path.unlink()

        expected_state = {
            "total_samples": total,
            "batch_size": int(self.batch_size),
        }
        if resume_partial and state_path.exists():
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    old_state = json.load(f)
                if (
                    int(old_state.get("total_samples", -1)) != expected_state["total_samples"]
                    or int(old_state.get("batch_size", -1)) != expected_state["batch_size"]
                ):
                    print("[WARN] Partial cache state mismatch. Will rebuild from scratch.")
                    _cleanup_from(output_path, 0)
                else:
                    existing_batches = _scan_contiguous_valid_batches(output_path)
            except Exception:
                print("[WARN] Failed to parse partial cache state. Will rebuild from scratch.")
                _cleanup_from(output_path, 0)
        elif resume_partial:
            existing_batches = _scan_contiguous_valid_batches(output_path)

        if existing_batches:
            done_rows = 0
            for f in existing_batches:
                done_rows += int(pq.ParquetFile(f).metadata.num_rows)
            batch_index = len(existing_batches)
            _cleanup_from(output_path, batch_index)
            print(
                f"↻ Resume partial cache: keep {batch_index} batch files, "
                f"resume from row {done_rows}/{total}"
            )
        else:
            _cleanup_from(output_path, 0)

        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(expected_state, f, ensure_ascii=False, indent=2)

        current_batch: List[Dict[str, Any]] = []
        saved_batches = batch_index
        
        iterator = targets_df.iloc[done_rows:].iterrows()
        if show_progress:
            iterator = tqdm(iterator, total=total - done_rows, desc="Build features (batched)")

        for rel_idx, (_, row) in enumerate(iterator):
            sample = self.builder.build_sample(row)
            current_batch.append(sample)
            
            # 达到批次大小，保存到磁盘
            if len(current_batch) >= self.batch_size:
                batch_file = output_path / f"batch_{saved_batches:05d}.parquet"
                self._save_batch(current_batch, batch_file)
                saved_batches += 1
                current_batch = []
        
        # 保存最后一批
        if current_batch:
            batch_file = output_path / f"batch_{saved_batches:05d}.parquet"
            self._save_batch(current_batch, batch_file)
            saved_batches += 1

        summary = {
            "complete": True,
            "total_samples": int(total),
            "num_batches": int(saved_batches),
            "batch_size": int(self.batch_size),
            "resumed_from_rows": int(done_rows),
        }
        with open(success_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"✓ Saved {saved_batches} batches to {output_dir}")
        return str(output_path)
    
    def _save_batch(self, samples: List[Dict[str, Any]], output_file: Path):
        """将一批样本保存为 parquet 格式"""
        if not samples:
            return
        
        # 转换为 DataFrame（更节省空间）
        data = []
        for sample in samples:
            # 先转换所有字段为可序列化格式
            sample_converted = _convert_to_serializable(sample)
            row = {
                'client_id': sample_converted.get('client_id', ''),
                'reporting_date': sample_converted.get('reporting_date', ''),
                'label': json.dumps(sample_converted.get('label', [])),
                'macro_tokens': json.dumps(sample_converted.get('macro_tokens', [])),
                'meso_tokens': json.dumps(sample_converted.get('meso_tokens', [])),
                'micro_events': json.dumps(sample_converted.get('micro_events', {})),
            }
            data.append(row)
        
        df = pd.DataFrame(data)
        
        # 保存为 parquet（比 pickle 节省 10 倍空间）
        df.to_parquet(output_file, index=False, engine='pyarrow', compression='snappy')
    
    def load_all_batches(self, batch_dir: str) -> List[Dict[str, Any]]:
        """从磁盘加载所有批次的样本"""
        batch_path = Path(batch_dir)
        batch_files = sorted(batch_path.glob("batch_*.parquet"))
        
        all_samples = []
        for batch_file in tqdm(batch_files, desc="Loading batches"):
            df = pd.read_parquet(batch_file)
            for _, row in df.iterrows():
                sample = {
                    'client_id': row['client_id'],
                    'reporting_date': row['reporting_date'],
                    'label': json.loads(row['label']),
                    'macro_tokens': json.loads(row['macro_tokens']),
                    'meso_tokens': json.loads(row['meso_tokens']),
                    'micro_events': json.loads(row['micro_events']),
                }
                all_samples.append(sample)
        
        print(f"✓ Loaded {len(all_samples)} samples from {len(batch_files)} batches")
        return all_samples


class CachedBatchStreamingIterable:
    """
    可重复迭代的流式样本读取器。
    与一次性 generator 不同，它支持多次遍历，适配 preprocessor.fit 的多轮扫描逻辑。
    """

    def __init__(self, batch_dir: str, show_progress: bool = True):
        self.batch_path = Path(batch_dir)
        self.show_progress = bool(show_progress)

    def __iter__(self):
        batch_files = sorted(self.batch_path.glob("batch_*.parquet"))
        iterator = tqdm(batch_files, desc="Loading batches (streaming)") if self.show_progress else batch_files

        total_samples = 0
        for batch_file in iterator:
            df = pd.read_parquet(batch_file)
            for _, row in df.iterrows():
                sample = {
                    "client_id": row["client_id"],
                    "reporting_date": row["reporting_date"],
                    "label": json.loads(row["label"]),
                    "macro_tokens": json.loads(row["macro_tokens"]),
                    "meso_tokens": json.loads(row["meso_tokens"]),
                    "micro_events": json.loads(row["micro_events"]),
                }
                total_samples += 1
                yield sample

        print(f"✓ Streamed {total_samples} samples from {len(batch_files)} batches")


def load_all_batches_streaming(batch_dir: str):
    """
    返回可重复迭代的流式样本读取器（节省内存，支持多轮遍历）。
    """
    return CachedBatchStreamingIterable(batch_dir=batch_dir, show_progress=True)


def build_samples_with_cache(
    cfg,
    bundle,
    targets_df: pd.DataFrame,
    cache_dir: str,
    use_cache: bool = True,
    batch_size: int = 10000,
    return_generator: bool = False,
    resume_partial: bool = True,
) -> List[Dict[str, Any]]:
    """
    带缓存的特征构建函数
    
    如果缓存存在且 use_cache=True，直接从缓存加载
    否则分批构建并保存到缓存
    
    Args:
        return_generator: 如果 True，返回 generator（节省内存）；如果 False，返回完整列表
    """
    cache_path = Path(cache_dir)
    expected_rows = int(len(targets_df))

    def _count_rows_from_parquet(files: List[Path]) -> int:
        total_rows = 0
        for f in files:
            total_rows += int(pq.ParquetFile(f).metadata.num_rows)
        return int(total_rows)

    def _cache_is_complete(path: Path, expected: int, files: List[Path]) -> bool:
        if not files:
            return False

        success_file = path / SUCCESS_FILE
        if success_file.exists():
            try:
                with open(success_file, "r", encoding="utf-8") as f:
                    info = json.load(f)
                if not bool(info.get("complete", False)):
                    return False
                if int(info.get("total_samples", -1)) != int(expected):
                    return False
                if int(info.get("num_batches", -1)) != int(len(files)):
                    return False
                return True
            except Exception:
                return False

        # Backward compatible path for legacy caches without success marker:
        # validate by fast parquet metadata row-count.
        try:
            return _count_rows_from_parquet(files) == int(expected)
        except Exception:
            return False

    def _cleanup_partial_cache(path: Path) -> None:
        for f in path.glob("batch_*.parquet"):
            f.unlink(missing_ok=True)
        (path / SUCCESS_FILE).unlink(missing_ok=True)
        (path / STATE_FILE).unlink(missing_ok=True)

    # 调试信息
    print(f"[DEBUG] build_samples_with_cache: cache_dir={cache_dir}")
    print(f"[DEBUG] use_cache={use_cache}, cache_path.exists()={cache_path.exists()}")
    
    # 检查缓存是否存在
    if use_cache and cache_path.exists():
        batch_files = sorted(cache_path.glob("batch_*.parquet"))
        print(f"[DEBUG] Found {len(batch_files)} batch files in {cache_dir}")
        if batch_files and _cache_is_complete(cache_path, expected_rows, batch_files):
            print(f"✓ Found complete cached features in {cache_dir} (rows={expected_rows})")
            if return_generator:
                print(f"[DEBUG] Using streaming loader (return_generator=True)")
                return load_all_batches_streaming(cache_dir)
            else:
                print(f"[DEBUG] Using regular loader (return_generator=False)")
                builder = BatchFeatureBuilder(cfg, bundle, batch_size)
                return builder.load_all_batches(cache_dir)
        if batch_files:
            if resume_partial:
                print(f"[WARN] Cached features are incomplete. Will resume partial build at {cache_dir}")
            else:
                print(f"[WARN] Cached features are incomplete/mismatched. Rebuilding cache at {cache_dir}")
                _cleanup_partial_cache(cache_path)

    # 构建新特征
    print(f"Building features for {len(targets_df)} samples...")
    builder = BatchFeatureBuilder(cfg, bundle, batch_size)
    builder.build_samples_batched(
        targets_df,
        cache_dir,
        show_progress=True,
        resume_partial=resume_partial,
    )
    
    # 构建后按调用方需要返回：流式可迭代 or 完整列表
    if return_generator:
        print(f"[DEBUG] Using streaming loader (return_generator=True)")
        return load_all_batches_streaming(cache_dir)

    return builder.load_all_batches(cache_dir)
