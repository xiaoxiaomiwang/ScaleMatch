# 数据构建说明

## 1. 原始输入表

| 表 | 关键字段 | 用途 |
| --- | --- | --- |
| targets | `client_id`, `mon`, `target_1..4`, `fold` | 报告时点、标签和官方五折 |
| trx | `client_id`, `event_time`, `amount`, 交易类别字段 | 交易活动 |
| geo | `client_id`, `event_time`, `geohash_4..6` | 地理活动 |
| dialog | `client_id`, `event_time`, `embedding` | 对话语义向量 |

构建样本时首先过滤 `event_time < reporting_date`，避免任何未来信息进入特征。五折按 client 划分，train/validation client 不重叠。

## 2. 三个时间尺度

| 尺度 | 时间范围 | 基本单元 | 模型含义 |
| --- | --- | --- | --- |
| macro | `[T-180d, T)` | 6 个 30 天统计桶 | 长期稳定用户画像 |
| meso | `[T-30d, T)` | 5 个不超过 7 天的统计桶 | 近期状态变化 |
| micro | `[T-7d, T)` | 最多 256 个事件 | 即时触发证据 |

`data/feature_builder.py` 完成所有窗口切片与特征聚合；`data/feature_builder_batch.py` 将结果按 parquet shard 流式写入缓存并支持断点续建。

## 3. Macro 数据

每个 30 天桶聚合交易次数、活跃天数、金额均值/方差/极值/总和、交易类别分布与熵、地理唯一值/切换/熵、对话次数和最近间隔等统计量。模型不对六个桶做事件级 Transformer，而是：

- 根据 train-fold 分位数规则生成宏观 prototype soft labels；
- 对 LLM profile embeddings 加权形成语义画像；
- 从六个桶计算连续 numeric sketch，补充幅度、波动、趋势与覆盖率。

## 4. Meso 数据

每个 7 天桶包含近期交易、地理和对话统计，并构造密度变化、金额波动、近期/长期比例、类别分布变化等转移特征。它既保留 token 顺序供 Transformer 建模，也用于计算中观 transition prototype soft labels。

## 5. Micro 数据

交易与地理事件按时间排序并合并。每个事件保存：

- 交易连续值与交易类别；
- 地理类别；
- 时间周期特征和距报告日的 `delta_t`；
- modality id 与有效 mask。

只保留距离报告时点最近的 256 个事件。Micro 不生成语义原型标签。

## 6. Train-fold 预处理

`data/preprocess.py` 只在 train fold 拟合：

- dense z-score 与 clip；
- categorical vocabulary 与 OOV id；
- 固定字段顺序和 cardinality metadata。

`data/preprocess_semantic.py` 为缓存训练读取 semantic sidecar；在独立评估/推理时，它直接使用同一 fold 的 thresholds 和 prototype rules 计算 soft labels。

## 7. 构建命令

```bash
python scripts/download_mbd.py --variant mini --output-dir data/mbd
python scripts/prepare_data.py --config configs/mbd.yaml --folds 0 1 2 3 4
```

生成目录：

```text
artifacts/cache/mbd_mini_5fold/fold_<k>/
├── feature_cache/train/batch_*.parquet
├── feature_cache/val/batch_*.parquet
├── preprocessor.pkl
└── feature_meta.json
```

仓库内 `data/demo/raw` 与 `artifacts/demo/cache` 分别给出可直接检查的原始表和三尺度生成结果。
