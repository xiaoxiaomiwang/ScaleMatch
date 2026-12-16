# ScaleMatch 模型架构梳理与框架图绘制说明

本文档依据论文《Range Is Not Resolution: Matching Representation Granularity to Temporal Scale for Sparse Multi-Label Event Prediction》及仓库中的实际实现整理。目标是让绘图人员或绘图大模型能够准确画出 ScaleMatch 的整体架构、模块连接、输入输出、训练旁路和论文术语。

## 1. 模型的中心 claim

ScaleMatch 的核心不是简单地把同一种序列编码器应用到三个不同长度的时间窗口，而是显式区分：

- **Temporal range（时间范围）**：模型能看到多远的历史。
- **Representation resolution / granularity（表示分辨率或粒度）**：编码后保留哪些行为差异。

论文将三种时间范围与三种不同的表示粒度一一匹配：

| 时间尺度 | 论文模块名 | 表示层级 | 主要保留的信息 |
| --- | --- | --- | --- |
| Long-range | **Macro-Profile Modeling** | Profile level | 长期稳定、重复出现的用户特征 |
| Mid-range | **Meso-Transition Modeling** | Transition level | 当前阶段相对长期背景的变化 |
| Short-range | **Micro-Trigger Modeling** | Event level | 临近预测时点的类别、数值、模态与时间触发细节 |

一句话概括整条主链路：

> 历史行为先按时间尺度切成 long/mid/short 三个视图，分别经过画像压缩、转移建模和事件细节建模，得到 `z_macro`、`z_meso`、`z_micro`；三者先通过 Cross-Scale Transformer 交互，再通过 Scale-Semantic Re-injection 恢复各尺度的专门语义，最后输出多标签事件概率。

## 2. 建议的总图布局

建议把主图画成从左到右的五个阶段，并在主图上方和下方各放一条辅助路径。

### 2.1 在线前向主干

```text
Historical Behavior H_u(t)
        │
        ▼
Temporal Windowing W_L / W_M / W_S
        │
        ├──────── Long range [T-180d,T) ───────► Macro-Profile ───► z_macro [B,128]
        │
        ├──────── Mid range  [T-30d,T) ────────► Meso-Transition ─► z_meso  [B,128]
        │
        └──────── Short range[T-7d,T) ─────────► Micro-Trigger ───► z_micro [B,128]
                                                                  │
                          [ROOT, z_macro, z_meso, z_micro] + Scale-Type Embeddings
                                                                  │
                                                                  ▼
                                                    Cross-Scale Transformer
                                                                  │
                                                                  ▼
                                                       Shared state h_u
                                                                  │
             z_macro,z_meso,z_micro ── Adaptive Scale Aggregation ─► r_u
                                                                  │
                                         h_u,r_u ── Gated Re-injection
                                                                  │
                                                                  ▼
                                                        Final representation z_u
                                                                  │
                                                                  ▼
                                                Multi-Label MLP Head + Sigmoid
                                                                  │
                                                                  ▼
                                              y_hat_u in [0,1]^L; MBD 中 L=4
```

### 2.2 图上方：离线语义原型路径

用虚线框表示 **Offline, train-fold only, no LLM at inference**：

```text
Train-fold behavioral summaries and labels
        │
        ▼
Quantile fitting + candidate rule mining
        │
        ▼
Qwen3-14B prototype distillation
        │
        ├── 10 Macro profile prototype specifications
        └──  8 Meso transition prototype specifications
                    │
                    ▼
        Qwen3-Embedding-0.6B, 1024-d
                    │
                    ├── P_macro [10,1024] ──► Macro-Profile
                    └── P_meso   [8,1024] ──► Meso-Transition
```

Micro 分支没有 prototype，图中不能从离线 LLM 路径连接到 Micro。

### 2.3 图下方：两阶段学习路径

用点划线表示只在训练期使用的损失：

1. **Masked contrastive pretraining**
   - 同一样本生成两个独立 masked views；
   - 两个最终表示之间计算 NT-Xent；
   - masked-view 表示向 clean-view 表示做 MSE recovery；
   - 最终表示与三尺度聚合 summary 做 cosine alignment；
   - Macro/Meso prototype supervision 同时保留。
2. **Supervised fine-tuning**
   - 主损失为 class-imbalance weighted multi-label BCE；
   - Macro/Meso prototype supervision 继续保留。

这条路径对应论文的 **Cross-Stage Learning**。

## 3. 输入、时间切片与基本符号

### 3.1 任务输入输出

对用户 `u` 和报告时点 `t`：

```text
H_u(t) = {e_i | t_i < t}
e_i = (x_i, c_i, m_i, delta_i)
delta_i = t - t_i
```

- `x_i`：连续属性或语义属性；
- `c_i`：类别属性；
- `m_i`：事件/模态类型；
- `delta_i`：事件距报告时点的时间差；
- 输出：未来一个月内 `L` 个低频事件是否发生的概率；
- MBD-mini 中 `L=4`。

原始数据含三类历史：

- transaction：金额及交易类别；
- geo：地理位置类别；
- dialog：预计算对话 embedding。

所有输入事件必须满足 `event_time < reporting_date`。

### 3.2 三个时间视图

| 视图 | 实际窗口 | 基本单元 | 数量 |
| --- | --- | --- | --- |
| Macro | `[T-180d,T)` | 30 天统计桶 | 6 |
| Meso | `[T-30d,T)` | 不超过 7 天的统计桶 | 5，最后一个桶约 2 天 |
| Micro | `[T-7d,T)` | 合并并按时间排序的 transaction/geo 原始事件 | 最多 256 |

Macro 和 Meso 都包含 transaction、geo、dialog 的桶级聚合。Micro 只包含 transaction 和 geo 事件，不包含 dialog 事件流。

预处理只在 train fold 上拟合：

- dense 特征：z-score，之后 clip 到 `[-10,10]`；
- categorical 特征：train-fold vocabulary，含 PAD/UNK/OTHER；
- 分布统计：每个字段的 top-k 类别比例加 other 比例。

仓库 demo 元数据中的维度是：

```text
macro_dense:      [B,6,1615]
macro_cat:        [B,6,6]
meso_dense:       [B,5,1609]
meso_cat:         [B,5,4]
micro_trx_dense:  [B,N,2]
micro_time_feat:  [B,N,6]
micro_trx_cat:    [B,N,5]
micro_geo_cat:    [B,N,3]
micro_modality:   [B,N]
micro_delta_t:    [B,N]
```

其中 `N <= 256`，dense 维度会随数据配置和类别分布向量略有变化，所以正式图中可以写成 `D_L`、`D_M`，把上述数字放在图注。

## 4. Macro-Profile Modeling：长期画像压缩

### 4.1 论文角色

对应论文：

- `E_prof(X_u^L)`；
- `s_u^L = Stat(X_u^L)`；
- `p_u^L = sum_k q_uk^L p_k^L`；
- `z_u^L = LN(phi_p(p_u^L) + g_u^L ⊙ phi_a(s_u^L))`。

Macro 的目标是回答“这个用户长期来看是什么样的人”，而不是重建 180 天的逐事件顺序。

### 4.2 Macro 的两个并行输入分支

#### A. Semantic Profile 分支

输入：

- `macro_proto_soft = q_u^L`，形状 `[B,10]`；
- 离线 Macro prototype embeddings `P_macro`，形状 `[10,1024]`。

实现：

1. 根据 train-fold 分位数规则为每个用户计算 10 个 prototype soft scores。
2. 对有效分数做非负化和归一化，得到 mixture weights。
3. 对 10 个 1024 维文本原型做加权和：

   ```text
   p_macro = normalized(q_macro) @ P_macro
   ```

4. 经 `Linear(1024→128) + GELU + Dropout + LayerNorm` 得到：

   ```text
   text_repr [B,128]
   ```

默认配置下，构造 Macro 用户画像时使用固定的 base prototype vectors；可训练的 text delta 主要由 prototype matching head 使用。

#### B. Numeric Profile Sketch 分支

输入为 6 个 Macro 统计桶的 dense、categorical、mask 和 `delta_t`。

对每个 dense channel 计算九组长期统计：

1. 绝对值均值；
2. 标准差；
3. 最大值；
4. `exp(-delta_t/120)` 加权近期均值；
5. 旧三分之一均值；
6. 中间三分之一均值；
7. 新三分之一均值；
8. `tanh(new-old)` 趋势；
9. `tanh(recent-global)` 近期偏移。

对每个 categorical field 计算三组摘要：

1. 非空率；
2. 相邻桶类别切换率；
3. 归一化类别 id 均值。

另加四个 global statistics：

1. 有效桶比例；
2. 活动密度；
3. 平均时间差的缩放值；
4. 平均 recency weight。

因此 sketch 维度为：

```text
D_sketch = 9 * D_macro_dense + 3 * C_macro_cat + 4
```

经两层 MLP：

```text
Linear(D_sketch→128) + GELU + Dropout
Linear(128→128) + GELU + Dropout + LayerNorm
```

得到 `numeric_repr [B,128]`。

### 4.3 Macro 门控融合与输出

```text
g_macro = sigmoid(Linear([text_repr ; numeric_repr]))
z_macro = LayerNorm(text_repr + g_macro ⊙ numeric_repr)
```

之后乘以可学习的 Macro scale strength `m_macro`。

图中必须表现：

- Macro 是“语义画像 + 数值画像”的门控残差；
- Macro 没有事件级 Transformer；
- Macro 没有 learnable-query token projector；
- 输出只有一个 profile-level vector `z_macro [B,128]`。

## 5. Meso-Transition Modeling：中期状态转移

### 5.1 论文角色

对应论文：

- `H_u^M = E_b(b_u,1:B)`；
- `c_u = Change(X_u^L,X_u^M,X_u^S)`；
- `T_u^M = C([Pool(H_u^M);c_u])`；
- `h_u^M = F_M([H_u^M;T_u^M])`；
- `z_u^M = h_u^M + g_u^M ⊙ phi_p(sum_k q_uk^M p_k^M)`。

Meso 的目标是回答“用户当前阶段相对长期背景发生了什么变化”。

### 5.2 Bucket Sequence Encoder

输入：

```text
meso_dense   [B,5,D_M]
meso_cat     [B,5,4]
meso_mask    [B,5]
meso_delta_t [B,5]
```

每个 7 天桶含：

- transaction：次数、活跃天数、金额均值/标准差/最大值/总和、事件熵、波动率、密度变化；
- geo：次数、切换数、活跃位置数、主位置比例、熵；
- dialog：次数、是否存在、最近间隔、latest/mean embedding；
- 类别众数和类别分布；
- 桶位置及时间跨度信息。

编码过程：

```text
dense embedding = DenseProjector(D_M→128)
category embedding = 4 fields × 16-d → concat → Linear → 128
position embedding = learned bucket-position embedding

bucket embedding = dense embedding + category embedding + position embedding
```

然后经过：

```text
2-layer Transformer Encoder
4 attention heads
FFN dimension 256
dropout 0.1
```

输出：

```text
H_meso   [B,5,128]
meso_pool[B,128]     # mask-aware mean pooling
```

### 5.3 Recency-Aware Token Projector

使用 4 个可学习 query，把 5 个桶表示压缩成 4 个固定 token：

```text
score(q,j) = q_q^T H_meso,j / sqrt(128) - delta_t,j / tau_meso
tau_meso = 30 days
```

对有效位置 softmax 后加权求和，得到：

```text
meso_tokens [B,4,128]
```

随后 `meso_tokens` 和 `meso_pool` 均乘以可学习的 `m_meso`。

### 5.4 Scale-Aware Change Context

代码实现会从 Macro/Meso/Micro 三个输入视图计算一个 `31-d scale_context`，这对应论文的：

```text
c_u = Change(X_u^L, X_u^M, X_u^S)
```

31 维上下文由三组特征构成：

- 8 个基础总量/计数特征；
- 11 个带 `tau_macro=120`、`tau_meso=30`、`tau_micro=7` 指数衰减并乘尺度强度的特征；
- 12 个变化特征，包括 recent/history ratio、Meso-Macro gap、Micro-Meso gap、模态比例、density shift、burst shift 和平均时间差。

正式图中可画一个小模块：

```text
Macro/Meso/Micro statistics
        │
        ▼
Change Statistics Compiler
ratios + gaps + bursts + density shifts + modality shifts
        │
        ▼
c_u [B,31]
```

然后用三条细虚线从三个输入视图连到该模块，再把 `c_u` 送到 Meso 的 Transition Semantic Token Compiler。

### 5.5 Transition Semantic Token Compiler

注意：这里的 **transition semantic tokens** 与后面的 **LLM prototype residual** 是两个不同模块。

输入：

```text
meso_pool    [B,128]
scale_context[B,31]
```

实现：

1. 拼接为 `[B,159]`；
2. 经 `MLP(159→256→2×128)` 生成两个样本自适应 proto tokens；
3. 同时维护两个 learnable anchor tokens `[2,128]`；
4. anchor 作为 query、生成 token 作为 key/value 做 multi-head cross-attention；
5. 将 generated token、attended token、anchor 三者相加并 LayerNorm。

输出：

```text
transition_semantic_tokens T_meso [B,2,128]
```

### 5.6 Meso Horizon Fusion

先由 `meso_pool` 经 MLP 产生一个 Meso `[CLS]` token，再拼接：

```text
[Meso-CLS; 4 sequence tokens; 2 transition semantic tokens]
```

共 7 个 token，送入：

```text
1-layer Transformer Encoder
4 attention heads
FFN dimension 256
```

取第一个 token 作为：

```text
meso_seq_repr = h_meso [B,128]
```

同时把 4 个 sequence tokens 的均值与 2 个 semantic tokens 的均值拼接，经 `Linear(256→128)` 得到 `meso_summary [B,128]`，供预训练 alignment 使用。

### 5.7 Meso LLM Prototype Residual

离线保存 8 个 Meso prototype embeddings：

```text
P_meso [8,1024]
```

`meso_seq_repr` 先通过 prototype head：

```text
128→1024 projection
L2 normalize
cosine similarity with 8 normalized prototype embeddings
× learnable exp(logit_scale)
```

得到：

```text
meso_proto_logits [B,8]
```

再做：

```text
q_meso = softmax(meso_proto_logits)
llm_repr = Projection(q_meso @ P_meso)       # [B,128]
g_meso = sigmoid(Linear([meso_seq_repr;llm_repr]))
z_meso = meso_seq_repr + g_meso ⊙ llm_repr
```

这一步是论文 Eq. 8 的 gated prototype residual，用语义原型把时序表示锚定在可复用的 transition concepts 上。

## 6. Micro-Trigger Modeling：短期事件级触发

### 6.1 论文角色

对应论文：

- `h_ui^S = phi_x(x_i)+E_c(c_i)+E_m(m_i)+phi_t(delta_i)`；
- `z_u^S = F_S(h_u,1:n^S)`。

Micro 的目标是回答“预测时点附近发生了哪些可能直接触发目标的具体事件”。

### 6.2 事件构建

从 `[T-7d,T)` 取 transaction 和 geo 事件：

1. 两种模态按真实时间合并；
2. 按时间从早到晚排序；
3. 超过 256 条时只保留最近 256 条；
4. transaction 的 `modality_id=1`，geo 的 `modality_id=2`；
5. 空序列用一个 mask 为 0 的占位事件表示。

每个事件输入包含：

- transaction dense：`amount`、`log1p(|amount|)`；
- transaction categorical：event type、subtype、currency、source type、destination type；
- geo categorical：geohash 4/5/6；
- time features：`delta_t`、day-of-week、hour、is-weekend、is-night、time bucket；
- modality id；
- mask。

### 6.3 Event Embedding

六路投影结果直接相加：

```text
trx dense projector:       2→128
trx categorical embedding: 5 fields × 16-d → Linear→128
geo categorical embedding: 3 fields × 16-d → Linear→128
time feature projector:    6→128
delta-time encoder:        log1p(delta_t)→MLP(1→64→128)
modality embedding:        id→16→Linear→128
```

得到每个事件的 `h_ui^S [128]`。

代码不额外添加离散位置 embedding；时间顺序的信息通过已排序的事件流以及显式的 `delta_t`、星期、小时等时间特征进入模型。

### 6.4 Event Sequence Encoder 与紧凑池化

事件表示经过：

```text
2-layer Transformer Encoder
4 attention heads
FFN dimension 256
dropout 0.1
```

输出：

```text
H_micro    [B,N,128]
micro_pool [B,128]       # mask-aware mean
```

再使用 8 个 learnable queries 进行时间衰减 cross-attention：

```text
score(q,i) = q_q^T H_micro,i / sqrt(128) - delta_t,i / tau_micro
tau_micro = 7 days
```

输出 8 个紧凑事件 token：

```text
micro_tokens [B,8,128]
```

`micro_tokens` 和 `micro_pool` 均乘以 `m_micro`。

### 6.5 Micro Horizon Fusion

由 `micro_pool` 生成 `[Micro-CLS]`，拼接：

```text
[Micro-CLS; 8 compact event tokens]
```

共 9 个 token，经过 1 层 Transformer，取第一个 token：

```text
z_micro [B,128]
```

图中必须表现：

- Micro 是纯事件序列分支；
- 没有 LLM prototype embedding；
- 没有 prototype pseudo label；
- 没有 prototype auxiliary loss；
- 没有 transition semantic token compiler。

这种刻意的不对称设计用于避免粗粒度语义目标抹掉短期触发细节。

## 7. Scale Influence Alignment

代码中有三种全局可学习的正尺度强度：

```text
m_macro, m_meso, m_micro
```

用 softplus 增量参数化，严格保证：

```text
0 < m_macro <= m_meso <= m_micro
```

初始值：

```text
m_macro=0.7, m_meso=1.0, m_micro=1.3
```

它们在两处发挥作用：

1. 分支内部：缩放 Macro 输出、Meso token/pool、Micro token/pool，并参与 31 维 scale context 的衰减统计；
2. 跨尺度重注入：

   ```text
   alpha = softmax([m_macro,m_meso,m_micro])
   r_u = alpha_L z_macro + alpha_M z_meso + alpha_S z_micro
   ```

这些权重是全局可学习参数，不是逐用户重新预测的三维 gate；逐用户自适应性由后面的向量门控 `g_reinject` 提供。

## 8. Cross-Scale Interaction 与 Scale-Semantic Re-injection

### 8.1 Cross-Scale Transformer

准备四个 token：

```text
[ROOT; z_macro; z_meso; z_micro] [B,4,128]
```

分别加入四种 learned scale-type embeddings，然后送入：

```text
2-layer Transformer Encoder
4 attention heads
FFN dimension 256
dropout 0.1
```

取 ROOT 输出并 LayerNorm：

```text
horizon_core = h_u [B,128]
```

`h_u` 负责建模三种尺度之间的依赖关系。

### 8.2 Scale-Semantic Re-injection

仅使用 Cross-Scale Transformer 的 shared state 可能使三种表示趋同，因此保留一条从三个专门分支直达输出端的残差路径：

```text
alpha = softmax([m_macro,m_meso,m_micro])
weighted_horizon = r_u
                 = alpha_L z_macro
                 + alpha_M z_meso
                 + alpha_S z_micro

g_reinject = sigmoid(Linear([horizon_core;weighted_horizon]))
final_repr = z_u = horizon_core + g_reinject ⊙ weighted_horizon
```

这里 `g_reinject [B,128]` 是逐样本、逐通道的门控。它决定哪些 profile、transition 和 event-level 信息需要重新写回 shared state。

框架图中建议把 Cross-Scale Transformer 画成主干，把 `z_macro/z_meso/z_micro → weighted sum → gated residual` 画成绕过 Transformer 的明显弧形 skip path。这条路径是论文第二个核心 claim，不能画成普通 concat fusion。

## 9. Prediction Head

```text
final_repr [B,128]
    │
    ▼
Linear(128→128)
GELU
Dropout(0.1)
Linear(128→L)
    │
    ▼
logits [B,L]
    │
    ▼
Sigmoid
    │
    ▼
y_hat [B,L]
```

MBD-mini 中 `L=4`，输出未来一个月内四类银行产品事件的独立发生概率。

## 10. 离线 Semantic Prototype Construction

该部分建议放在主图顶部的灰色虚线框内。

### 10.1 Train-fold 统计与阈值

只使用当前外层 train fold：

1. 从 6 个 Macro 桶抽取长期总量、均值、方差、最大值、熵、地理变化、对话活跃度、recent-vs-old trend；
2. 从 5 个 Meso 桶抽取近期总量、波动、密度变化、地理变化和趋势；
3. 计算 Meso/Macro count ratio、amount ratio、geo-switch ratio，以及类别分布的 JS divergence；
4. 对每个统计量拟合 `q10...q90`。

### 10.2 Task-relevant candidate mining

构造：

- 单变量 high/low 分位数规则；
- 两变量组合规则。

候选规则根据 coverage、目标标签率和 lift 排序。候选挖掘使用 train-fold endpoint labels，因此原型是 task-relevant 的；外层 validation fold 不参与该过程。

### 10.3 Qwen3-14B 归纳 prototype specs

Qwen3-14B 只接收数据挖掘后的候选摘要，不读取逐用户原始事件。它把候选归纳为：

- 10 个 Macro profile prototype specs；
- 8 个 Meso transition prototype specs。

每个 spec 包含：

```text
name
description
positive_rules
negative_rules
feature
high/low direction
quantile
rule weight
```

### 10.4 Qwen3-Embedding-0.6B 编码

把 prototype 的 scale、name、description、positive evidence 和 negative evidence 拼成文本，用 Qwen3-Embedding-0.6B 编码，mean pooling 后 L2 normalize：

```text
P_macro [10,1024]
P_meso  [8,1024]
```

### 10.5 Instance-level soft targets

对样本统计值 `x` 和 train-fold 阈值 `q`：

```text
high score = sigmoid((x-q)/s)
low score  = sigmoid((q-x)/s)
s = 0.15 * |q90-q10|, lower-bounded by 1e-3
```

同一 prototype 的多个正负规则用 weighted geometric mean 合并为 `[0,1]` soft target。

这些 soft targets：

- Macro：直接作为 prototype mixture weights，并监督 `z_macro`；
- Meso：监督 `z_meso` 的 prototype matching；
- Micro：不生成。

LLM 只在可选的离线原型重建阶段运行。训练和推理加载固定 spec、阈值和 embedding，不在线调用 LLM。

## 11. Cross-Stage Learning

### 11.1 Masked contrastive pretraining

对同一个无标签历史构造两个独立增强视图。实际 mask 概率：

```text
dense fields:       0.15
categorical fields: 0.15
time fields:        0.15
micro modality id:  0.10
```

每个 view 都走完整 ScaleMatch 前向，得到 `z_1`、`z_2`。

#### A. Cross-view contrastive loss

```text
L_con = NT-Xent(z_1,z_2), temperature=0.2
```

同一用户的两个 masked views 为正样本，batch 内其他用户为负样本。

#### B. Representation recovery loss

先对未掩码 clean input 做一次无梯度前向，得到 `z_clean`：

```text
L_rec = 0.5*MSE(z_1,z_clean) + 0.5*MSE(z_2,z_clean)
```

这是“恢复干净任务表示”，不是逐字段 reconstruction decoder。

#### C. Multi-scale summary alignment

模型构造：

```text
summary_proj = Projection([macro_summary;meso_summary;micro_summary])
weighted_summary = alpha_L macro_summary
                 + alpha_M meso_summary
                 + alpha_S micro_summary
task_repr_summary = 0.5*summary_proj + 0.5*weighted_summary
```

然后：

```text
L_align = mean(1-cos(z_view, task_repr_summary_view))
```

#### D. Pretraining 总目标

```text
L_SSL = 1.0*L_con + 1.0*L_rec + 0.2*L_align
L_PT  = L_SSL + L_proto
```

### 11.2 Persistent prototype supervision

对 `s ∈ {Macro,Meso}`：

1. `z_s` 经 `128→1024` 投影并 L2 normalize；
2. 与该尺度的 normalized prototype embeddings 做 cosine matching；
3. 用 train-fold rules 生成的 instance-level soft target 做 masked soft BCE；
4. 另加一个约束相对 prototype 分布的 soft cross-entropy。

实际权重：

```text
L_proto =
    0.05 * L_macro_proto
  + 0.03 * L_meso_proto
  + 0.02 * L_text_distribution_CE
```

该监督同时出现在 pretraining 和 fine-tuning，作用是防止进入下游阶段后 Macro/Meso 偏离各自的 profile/transition 语义角色。

### 11.3 Supervised fine-tuning

主任务使用多标签 BCE：

```text
pos_weight_l = sqrt(N_negative_l / N_positive_l)
pos_weight_l <= 20

L_FT = BCEWithLogits(logits,y;pos_weight) + L_proto
```

预训练只从当前外层 train fold 再划 10% internal validation；外层 validation 不参与预训练模型选择、prototype discovery、阈值拟合或预处理器拟合。

## 12. 论文名称与代码名称对照

| 论文名称/符号 | 代码实现 | 图中推荐标签 |
| --- | --- | --- |
| `H_u(t)` | 原始 transaction/geo/dialog history | Historical Behavior |
| `W_L,W_M,W_S` | `FeatureBuilder` 的 window slicing | Temporal Windowing |
| `X_u^L` | `macro_dense/cat/mask/delta_t` + soft targets | Long-range View |
| `X_u^M` | `meso_dense/cat/mask/delta_t` | Mid-range View |
| `X_u^S` | `micro_*` tensors | Short-range View |
| `E_prof` | `_macro_profile_repr` | Macro-Profile Modeling |
| `Stat(X_u^L)` | `_macro_numeric_sketch` | Numeric Profile Sketch |
| `p_u^L` | `_macro_profile_weights` + weighted prototype embedding | Semantic Profile Mixture |
| `g_u^L` | `macro_profile_gate` | Macro Profile Gate |
| `z_u^L` | `macro_repr`, output key `z_macro` | `z_macro` |
| `E_b` / `H_u^M` | `meso_encoder` | Bucket Sequence Encoder |
| `c_u=Change(...)` | `_build_scale_context_features` | Change Statistics `[B,31]` |
| `C` / `T_u^M` | `semantic_meso` | Transition Semantic Token Compiler |
| `F_M` / `h_u^M` | `fuse_meso`, `meso_seq_repr` | Meso Horizon Fusion |
| Meso prototype residual | `proto_meso` + `_meso_llm_repr` + `_meso_route` | Gated Transition Prototype Residual |
| `z_u^M` | `meso_repr`, output key `z_meso` | `z_meso` |
| event embedding `h_ui^S` | `micro_encoder` embedding sum | Multimodal Event Embedding |
| `F_S` | `micro_encoder` + `micro_projector` + `fuse_micro` | Micro Event Sequence Encoder |
| `z_u^S` | `micro_repr`, output key `z_micro` | `z_micro` |
| `Tr_cross` | `cross_horizon_encoder` | Cross-Scale Transformer |
| `h_u` | `horizon_core` | Shared Interaction State |
| `alpha` | `softmax(modality_scales)` | Adaptive Scale Calibration |
| `r_u` | `weighted_horizon` | Scale-Semantic Residual |
| `W_g` | `weight_gate` | Re-injection Gate |
| `z_u` | `final_repr` / `task_repr` | Final Task Representation |
| `MLP` | `MultiLabelHead` | Multi-Label Prediction Head |
| `L_proto` | `_semantic_proto_loss` | Persistent Prototype Supervision |
| `L_SSL` | `_nt_xent` + MSE recovery + cosine alignment | Masked Contrastive Pretraining |

## 13. 可直接交给绘图大模型的提示词

请绘制一张横向、论文风格、信息密度较高但层级清晰的深度学习模型框架图，标题为：

```text
ScaleMatch: Matching Representation Granularity to Temporal Scale
```

主图从左到右分五列：

1. **Historical Behavior and Temporal Windowing**
   - 输入包含 transaction、geo、dialog histories，均位于 prediction time `T` 之前。
   - 切成三个视图：
     - Long range `[T-180d,T)`: 6×30-day statistical buckets；
     - Mid range `[T-30d,T)`: 5×≤7-day statistical buckets；
     - Short range `[T-7d,T)`: chronological transaction/geo events, at most 256。

2. **Three asymmetric scale-matched branches**
   - 上路蓝色：**Macro-Profile Modeling**
     - Semantic Profile Mixture：`q_macro [10] × P_macro [10,1024] → text_repr [128]`；
     - Numeric Profile Sketch：level, variability, max, recency, old/mid/new trend, category activity/switch, coverage；
     - Gated Residual + LayerNorm；
     - 输出 `z_macro [128]`；
     - 不画 sequence Transformer。
   - 中路橙色：**Meso-Transition Modeling**
     - 5 bucket embeddings；
     - 2-layer Bucket Transformer；
     - 4-query recency-aware token projector，`tau=30d`；
     - Change Statistics `[31]`，由 long/mid/short ratios, gaps, bursts, density and modality shifts 构成；
     - 2 Transition Semantic Tokens；
     - `[Meso-CLS + 4 temporal tokens + 2 semantic tokens] → 1-layer Transformer`；
     - 与 8 个 1024-d Meso LLM prototypes 做 cosine matching，softmax mixture 后 gated prototype residual；
     - 输出 `z_meso [128]`。
   - 下路红色：**Micro-Trigger Modeling**
     - 每个事件由 continuous value、transaction categories、geo categories、calendar time、`delta_t`、modality embedding 相加；
     - 2-layer Event Transformer；
     - 8-query recency-aware projector，`tau=7d`；
     - `[Micro-CLS + 8 event tokens] → 1-layer Transformer`；
     - 输出 `z_micro [128]`；
     - 明确标注 `No semantic prototype / preserve event-level details`。

3. **Cross-Scale Interaction**
   - 将 `[ROOT,z_macro,z_meso,z_micro]` 加 scale-type embeddings；
   - 送入 2-layer Cross-Scale Transformer；
   - ROOT 输出为 `h_u: shared interaction state [128]`。

4. **Scale-Semantic Re-injection**
   - 三个有序可学习正尺度强度满足 `m_macro≤m_meso≤m_micro`，初始值 `0.7,1.0,1.3`；
   - `alpha=softmax(m)`；
   - 绘制绕过 Cross-Scale Transformer 的 skip path：
     `r_u=alpha_L z_macro+alpha_M z_meso+alpha_S z_micro`；
   - `z_u=h_u+sigmoid(W_g[h_u;r_u])⊙r_u`；
   - 突出其作用是 restore scale-specific profile/transition/event evidence after interaction。

5. **Prediction**
   - `MLP 128→128→L`；
   - Sigmoid；
   - 输出未来窗口内的 `L` 个稀疏多标签事件概率，MBD 中 `L=4`。

在主图顶部增加灰色虚线框 **Offline Semantic Prototype Construction, train-fold only**：

```text
Train-fold statistics and labels
→ q10...q90 thresholds
→ single/pair rule mining with coverage and lift
→ Qwen3-14B distillation
→ 10 Macro specs + 8 Meso specs
→ Qwen3-Embedding-0.6B
→ P_macro [10,1024], P_meso [8,1024]
```

只用虚线把 `P_macro` 接到 Macro，把 `P_meso` 接到 Meso；不要连接 Micro。标注 `No LLM during training/inference forward`。

在主图底部增加训练框 **Cross-Stage Learning**：

```text
Stage 1: two independently masked views
→ NT-Xent consistency
→ MSE recovery to clean representation
→ cosine alignment to aggregated scale summary
+ Macro/Meso prototype loss

Stage 2: weighted multi-label BCE
+ the same persistent Macro/Meso prototype loss
```

图例：

- 实线：online neural forward；
- 灰色虚线：offline artifacts；
- 红色点划线：training-only supervision；
- 蓝/橙/红分别代表 Macro/Meso/Micro；
- 输出张量统一为 128 维，原型文本向量为 1024 维。

视觉上必须突出三个关键词：

```text
Compress long-range
Model mid-range transitions
Preserve short-range details
```

## 14. 绘图时最容易出现的错误

1. 把三路画成三个相同的 Transformer encoder。正确结构是 profile / transition / event 三种不对称分支。
2. 给 Macro 画事件级序列 Transformer。实际实现没有。
3. 把 Meso 的两个 transition semantic tokens 与 8 个 LLM prototype embeddings 画成同一个模块。前者由 `[meso_pool;31-d change context]` 动态生成，后者是离线文本原型并通过 cosine matching 形成 residual。
4. 给 Micro 连接 LLM prototype、pseudo label 或 prototype loss。实际均不存在。
5. 把 Scale-Semantic Re-injection 画成普通 concat。实际是 `weighted sum + vector gate + residual add`，并且绕过 Cross-Scale Transformer。
6. 把预训练 recovery 画成输入特征重建解码器。实际是 masked-view 最终表示向 clean-view 最终表示做 MSE。
7. 把 Qwen 画进在线推理路径。Qwen3-14B 和 Qwen3-Embedding-0.6B 只用于可选的离线 prototype 构建；训练和推理只加载保存好的规则与向量。

