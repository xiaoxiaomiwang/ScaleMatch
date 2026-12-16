# ScaleMatch 模型说明

## 1. 任务

给定用户在报告时点 `T` 之前的交易、地理和对话历史，预测 `T` 之后一个月内四类产品事件是否发生。输出为四维 logits，训练目标为稀疏多标签分类。

## 2. 前向链路

1. **宏观画像建模**：读取 `[T-180d, T)` 的六个 30 天统计桶。规则根据 train-fold 分位数计算十个宏观 prototype soft labels；soft labels 对十个 LLM prototype embeddings 加权得到文本画像。连续强度、波动、极值、近期均值、分段趋势、类别非空率与切换率组成 numeric sketch。文本画像与 numeric sketch 通过门控残差得到 `z_macro`，不使用宏观事件级 Transformer。
2. **中观转移建模**：读取 `[T-30d, T)` 的五个 7 天统计 token。两层 Transformer 编码序列，learnable-query projector 压缩为四个 token；统计上下文生成两个 transition semantic tokens。序列 token 与语义 token 经一层 Transformer 融合后，与八个中观 prototype embeddings 匹配，再通过门控残差形成 `z_meso`。
3. **微观触发建模**：读取 `[T-7d, T)` 最多 256 个交易/地理事件。事件包含连续值、类别、时间、模态和 `delta_t`；两层 Transformer 编码后压缩为八个 token，并通过纯序列 horizon block 得到 `z_micro`。微观分支没有 LLM prototype head 或语义辅助损失。
4. **尺度影响对齐**：中观和微观 token projector 使用 `exp(-delta_t/tau)`，其中 `tau_meso=30`、`tau_micro=7`；宏观 numeric sketch 使用 `tau_macro=120` 的衰减统计。三个尺度的可学习正权重被参数化为严格有序的 `w_macro <= w_meso <= w_micro`。
5. **跨尺度融合**：`[root, z_macro, z_meso, z_micro]` 加尺度类型 embedding 后送入两层 Transformer。其 root 输出为 `horizon_core`；有序权重形成 `weighted_horizon`，门控残差产生最终表示并由多标签 MLP head 输出 logits。

核心实现位于 `model/scalematch.py`。

## 3. 主要超参数

| 模块 | 配置 |
| --- | --- |
| shared hidden size | 128 |
| meso encoder | 2-layer Transformer, 4 heads, FFN 256 |
| micro encoder | 2-layer Transformer, 4 heads, FFN 256 |
| meso projected tokens | 4 |
| micro projected tokens | 8 |
| meso semantic tokens | 2 |
| horizon fusion | 1-layer Transformer, 4 heads |
| cross-horizon fusion | 2-layer Transformer, 4 heads |
| dropout | 0.1 |
| decay constants | macro 120, meso 30, micro 7 days |
| initial scale strengths | macro 0.7, meso 1.0, micro 1.3 |

所有参数均集中在 `configs/mbd.yaml`。

## 4. 微调损失

主任务损失是带 train-fold `sqrt(pos_weight)` 的多标签 BCE。模型同时计算宏观和中观语义原型辅助损失：

```text
L_finetune = L_BCE
           + 0.05 * L_macro_proto
           + 0.03 * L_meso_proto
           + 0.02 * L_text_CE
```

`L_macro_proto` 与 `L_meso_proto` 用 soft BCE 约束尺度表示预测规则产生的 prototype soft labels；`L_text_CE` 约束 prototype 相对分布。prototype embedding 是 LLM 文本语义坐标，投影层、温度和小幅 text delta 可训练。

## 5. 预训练与微调

每个外层 fold 内独立执行：

1. 仅从外层 train fold 划出 10% internal validation；不接触外层 validation。
2. 对同一输入构造两种随机掩码视图，掩码覆盖 dense、categorical、time 和 modality。
3. 用 NT-Xent 保持增强视图一致，用 MSE 重建未扰动任务表示，用 cosine loss 对齐融合表示与多尺度 summary，并可同时保留 prototype auxiliary loss。
4. 选择 internal validation loss 最低的预训练 checkpoint。
5. 载入该 checkpoint，在原外层 train/validation 上进行有监督微调；按 validation macro ROC-AUC 保存最佳模型。

预训练总目标为：

```text
L_pretrain = L_contrastive + L_reconstruction + 0.2 * L_alignment + L_proto_aux
```

实现位于 `pretrain_finetune.py`；有监督循环位于 `training/trainer.py`。
