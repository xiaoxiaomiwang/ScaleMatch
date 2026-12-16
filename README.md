# ScaleMatch 实验代码说明

本目录是论文 ScaleMatch 的正式实现，面向稀疏多标签用户事件预测。项目通过不同时间尺度的表示粒度匹配不同类型的预测证据：

- Macro-Profile：从长期历史中提取稳定用户画像。
- Meso-Transition：从中期历史中建模阶段性状态变化。
- Micro-Trigger：保留预测时点附近的细粒度事件动态。
- Scale alignment：通过时间衰减、可学习尺度权重和跨尺度融合整合三类表示。

## 快速开始

推荐使用 Python 3.10。克隆仓库并进入项目根目录后，安装依赖并运行 CPU 示例。下文所有命令都在该目录执行。

```bash
git clone https://github.com/xiaoxiaomiwang/ScaleMatch.git
cd ScaleMatch
python -m pip install -r requirements.txt
python scripts/build_manifest.py --verify
python scripts/smoke_test.py
```

示例使用项目中的小型数据集。正式实验使用 [MBD-mini](https://huggingface.co/datasets/ai-lab/MBD-mini)，数据下载与训练步骤见第 5 至 7 节。

## 1. 从数据到预测的完整流程

```text
MBD 原始表格
    ↓
五折划分与训练集预处理
    ↓
Macro / Meso / Micro 特征构造
    ↓
宏观和中观语义原型 sidecar
    ↓
三尺度编码器
    ↓
时间衰减、尺度权重和跨尺度交互
    ↓
多标签预测
    ↓
Macro PR-AUC、Macro ROC-AUC 等评价指标
```

训练和推理都不需要在线调用大语言模型。原型规格和原型嵌入在数据准备阶段生成或读取，训练阶段直接使用缓存结果。

## 2. 代码结构

```text
ScaleMatch/
├── configs/
│   ├── mbd.yaml                         MBD-mini 五折正式配置
│   └── demo.yaml                        小规模 demo 配置
├── data/
│   ├── dataset.py                        MBDDataset 和缓存数据集
│   ├── feature_builder.py                Macro/Meso/Micro 特征构造
│   ├── feature_builder_batch.py          批量特征构造
│   ├── preprocess.py                     数值缩放、类别词表和 fold 预处理
│   ├── preprocess_semantic.py            加载语义原型 sidecar
│   ├── split.py                          五折划分
│   ├── semantic_prototypes.py            统计特征和规则阈值
│   ├── llm_semantic_prototypes.py        候选原型、文本生成和嵌入
│   └── llm_semantic_proto_cache.py       原型缓存和 sidecar 构建
├── model/
│   └── scalematch.py                     ScaleMatch 主模型
├── model_components/                     编码器、嵌入、投影器和预测头
├── training/
│   ├── engine.py                         数据集构建和五折训练引擎
│   ├── trainer.py                        训练循环
│   ├── losses.py                         任务损失和辅助损失
│   └── metrics.py                        PR-AUC、ROC-AUC 等评价指标
├── scripts/
│   ├── download_mbd.py                   下载并解压 MBD
│   ├── prepare_data.py                   构造特征缓存和语义 sidecar
│   ├── regenerate_prototypes.py          重新生成五折原型
│   ├── smoke_test.py                     demo 冒烟测试
│   └── run_full_pipeline.sh              一键运行完整流程
├── slurm/train_5fold.slurm               Slurm 五折训练脚本
├── pretrain_finetune.py                  预训练和微调入口
├── train.py                              单阶段训练入口
├── evaluate.py                           评估入口
└── infer.py                              推理入口
```

## 3. 模型实现

模型主体：

```text
model/scalematch.py
```

三个时间尺度的处理逻辑为：

1. Macro 分支读取长期聚合统计、数值概况和宏观语义原型。
2. Meso 分支读取阶段性序列，并结合中观语义原型建模状态转移。
3. Micro 分支直接编码原始事件序列、时间间隔、金额和地理信息。
4. 三个分支经过时间衰减和尺度权重调整后进行跨尺度交互。
5. 融合表示输入多标签预测头，输出每个未来事件标签的概率。

## 4. 语义原型

五折原型目录：

```text
artifacts/prototypes/mbd_mini_5fold/
├── fold_0/
├── fold_1/
├── fold_2/
├── fold_3/
└── fold_4/
```

每个 fold 通常包含：

```text
prototype_specs.json
prototype_embeddings.npz
thresholds.json
thresholds_pretrain_internal.json
llm_proto_specs.json
llm_proto_embeddings.npz
```

配置文件通过下面的路径读取原型：

```yaml
data:
  cache:
    semantic_proto_dir: ${PROJECT_ROOT}/artifacts/prototypes
```

原型相关代码：

```text
data/semantic_prototypes.py            统计特征、阈值拟合和软标签
data/llm_semantic_prototypes.py        候选原型、文本生成和嵌入
data/llm_semantic_proto_cache.py       五折原型缓存和 sidecar
scripts/regenerate_prototypes.py       原型重新生成入口
```

如需重新生成原型，需要提供本地 Qwen 模型路径：

```bash
python -m pip install -r requirements-llm.txt
python scripts/regenerate_prototypes.py \
  --generator-model /path/to/Qwen3-14B \
  --embedding-model /path/to/Qwen3-Embedding-0.6B
```

## 5. 下载 MBD-mini 数据

MBD 数据下载入口：

```text
scripts/download_mbd.py
```

下载 MBD-mini：

```bash
python scripts/download_mbd.py \
  --variant mini \
  --output-dir data/mbd
```

下载后，配置文件读取以下数据目录：

```text
data/mbd/extracted/targets
data/mbd/extracted/detail/trx
data/mbd/extracted/detail/geo
data/mbd/extracted/detail/dialog
```

数据读取和处理代码：

```text
data/dataset.py
data/feature_builder.py
data/feature_builder_batch.py
data/preprocess.py
data/preprocess_semantic.py
data/split.py
training/engine.py
```

## 6. 构造特征缓存

下载数据后，先构造五折特征缓存：

```bash
python scripts/prepare_data.py \
  --config configs/mbd.yaml \
  --folds 0 1 2 3 4
```

该步骤负责：

1. 读取 MBD 的 targets、交易、地理和对话表。
2. 根据官方 fold 划分训练集和验证集。
3. 仅使用训练 fold 拟合数值 scaler 和类别词表。
4. 构造 Macro、Meso、Micro 三尺度特征。
5. 生成语义原型 sidecar。
6. 将结果写入缓存目录。

主要输出目录：

```text
artifacts/cache/mbd_mini_5fold/
artifacts/prototypes/mbd_mini_5fold/
```

需要强制重建时：

```bash
python scripts/prepare_data.py \
  --config configs/mbd.yaml \
  --folds 0 1 2 3 4 \
  --rebuild
```

## 7. 五折预训练和微调

训练入口：

```text
pretrain_finetune.py
```

运行五折训练：

```bash
python pretrain_finetune.py \
  --config configs/mbd.yaml \
  --folds 0 1 2 3 4
```

一键运行完整流程：

```bash
bash scripts/run_full_pipeline.sh
```

一键脚本依次执行数据下载、缓存构造和五折训练。使用 Slurm 时，请先准备数据和缓存，按集群要求调整分区、资源和脚本工作目录，再提交训练任务。

```bash
sbatch slurm/train_5fold.slurm
```

## 8. 评估和推理

使用第 0 折模型在 demo 数据上评估，结果仅用于检查运行流程。

```bash
python evaluate.py \
  --config configs/demo.yaml \
  --checkpoint checkpoints/fold_0/best.pt \
  --fold 0 \
  --output artifacts/demo/eval
```

使用 demo 数据推理：

```bash
python infer.py \
  --config configs/demo.yaml \
  --checkpoint checkpoints/fold_0/best.pt \
  --targets-path data/demo/raw/targets.parquet \
  --output artifacts/demo/predictions.parquet
```

新训练的结果保存在 `outputs/scalematch/` 下。仓库提供的五折模型保存在 `checkpoints/` 下。

```text
checkpoints/fold_0/
checkpoints/fold_1/
checkpoints/fold_2/
checkpoints/fold_3/
checkpoints/fold_4/
outputs/scalematch/
```

每个 fold 的结果通常包括：

```text
best.pt              最佳模型参数
preprocessor.pkl     训练 fold 拟合的预处理器
result.json          fold 级评价结果
```

## 9. 最小化检查

正式实验前可以先运行 demo 冒烟测试：

```bash
python scripts/smoke_test.py
```

该测试检查数据读取、三尺度前向传播、语义原型 sidecar 和 checkpoint 加载，不需要运行完整 MBD 五折训练。

## 10. 相关文档

```text
docs/MODEL.md              模型结构、损失和训练阶段
docs/DATA.md               MBD 数据格式和三尺度特征
docs/PROTOTYPES.md         原型发现、伪标签和嵌入
docs/REPRODUCIBILITY.md    复现实验和大文件管理
```
