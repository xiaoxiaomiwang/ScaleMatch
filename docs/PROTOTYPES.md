# 语义原型构建与对齐

## 1. Prototype discovery

每个 fold 仅使用 train 数据完成以下步骤：

1. 从 macro/meso 统计量拟合 `q10...q90` 分位数。
2. 枚举单变量与双变量候选规则，计算覆盖率、目标标签率和 lift。
3. 将候选摘要交给 Qwen3-14B，归纳固定数量的可计算 prototype spec：macro 10 个、meso 8 个。
4. 每个 spec 包含名称、语义描述、正负规则、特征、方向、分位数和权重。
5. 用 Qwen3-Embedding-0.6B 编码完整 prototype 文本，得到 1024 维语义向量。

Qwen3-14B 不读取逐用户原始事件，也不在线参与训练或推理。

## 2. Soft pseudo labels

对样本统计值 `x` 和 train-fold 阈值 `q`，每条 high/low 规则用平滑 sigmoid 得分；同一 prototype 的多条规则按加权几何平均组合为 `[0,1]` soft label。这样语义规则、样本统计与训练监督一一对应。

## 3. 对齐方式

- **Macro representation:** soft labels直接作为 prototype mixture 权重，形成用户长期文本画像；`z_macro` 再预测同一 prototype 分布。
- **Meso representation:** 时序表示先与 prototype embeddings 做匹配，匹配分布重构语义转移表示，并以 gate 残差注入；`z_meso` 同时接受 prototype loss。
- **Micro representation:** 不使用 prototype embedding、pseudo label 或 prototype loss，保持纯事件序列建模。

这不是把 LLM embedding 与所有时间序列简单拼接，而是让 LLM 定义 macro profile 与 meso transition 的语义坐标系。

## 4. 仓库制品

每个 `artifacts/prototypes/mbd_mini_5fold/fold_<k>` 包含：

| 文件 | 含义 |
| --- | --- |
| `prototype_specs.json` | 清理后的 macro/meso 语义、规则和来源 |
| `prototype_generation_raw.json` | LLM 原始生成记录与重试信息 |
| `prototype_embeddings.npz` | macro `[10,1024]`、meso `[8,1024]` |
| `thresholds.json` | 外层 train-fold 分位数 |
| `thresholds_pretrain_internal.json` | 预训练内部 train 分位数 |
| `prototype_candidates_pretrain.json` | 数据挖掘候选及 coverage/lift |

`llm_proto_*` 文件名是运行时兼容副本，内容与上述 publication 文件一致。
