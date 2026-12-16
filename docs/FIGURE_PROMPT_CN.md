# ScaleMatch 论文框架图完整绘制提示词

请绘制一张可用于 ACL/NeurIPS/AAAI 论文正文的横向矢量模型框架图，标题为：

**ScaleMatch: Matching Representation Granularity to Temporal Scale**

图的核心叙事是：**Range Is Not Resolution**。不要把模型画成对三个时间窗口使用三个相同编码器；必须突出长、中、短三个时间尺度分别采用 profile-level compression、transition-level modeling 和 event-level detail preservation。

整张图采用白色背景、扁平化矢量风格、清晰的圆角矩形和细箭头，比例约为 16:9。所有模块名称和公式使用英文，解释性小字可以使用简短英文。Macro、Meso、Micro 分别固定使用蓝色、橙色、红色；Cross-Scale 与 Re-injection 使用紫色；离线模块使用灰色；训练损失使用绿色或深红色虚线。不要画写实人物、服务器或复杂神经元图案。

## 一、总布局

将图分为三个区域：

1. 中部最大区域：**Online ScaleMatch Forward Path**，从左到右排列。
2. 上方灰色虚线区域：**Offline Behavioral Prototype Construction**。
3. 下方浅色区域：**Cross-Stage Learning**，分 Pretraining 和 Fine-tuning 两个阶段。

中部在线主干严格按照以下顺序：

```text
Historical Behavior H_u(t)
→ Temporal Windowing
→ Three Asymmetric Scale-Matched Encoders
→ Cross-Scale Interaction
→ Scale-Semantic Re-injection
→ Multi-Label Prediction
```

## 二、中部在线前向主干

### 1. Historical Behavior

最左侧画输入模块：

```text
Historical Behavior 𝓗_u(t)
e_i = (x_i, c_i, m_i, δ_i),  t_i < t
```

在框内用三种小图标或三行短文本表示：

```text
Transactions
Geo Events
Dialog Semantics
```

从该输入框画一条粗实线箭头指向 **Temporal Windowing**。

### 2. Temporal Windowing

画一个竖向分流模块：

```text
Temporal Windowing 𝓦_s
```

从该模块发出三条颜色不同的实线箭头：

```text
Long-range  [T−180d,T) → X_u^L
Mid-range   [T−30d,T)  → X_u^M
Short-range [T−7d,T)   → X_u^S
```

分别连接到上、中、下三条不对称分支：

```text
X_u^L → Macro-Profile Modeling
X_u^M → Meso-Transition Modeling
X_u^S → Micro-Trigger Modeling
```

在三条分支左侧加一个简短总标注：

```text
Same history, different ranges,
different representation resolutions
```

## 三、三条不对称 Scale-Semantic Matching 分支

### A. 上路：Macro-Profile Modeling

整个 Macro 大模块使用蓝色，标题写：

```text
Macro-Profile Modeling  E_prof
Long range → Profile-level compression
```

输入 `X_u^L` 是 6 个 30-day statistical buckets。进入 Macro 大框后分成两个并行子路径。

#### A1. Numeric Profile

第一条箭头：

```text
X_u^L
→ Stat(·)
→ Numerical Profile s_u^L
```

`Stat(·)` 框内只列论文 claim 对应的五类摘要，不展开所有代码统计量：

```text
Stable level
Variability
Trend
Activity composition
Recency
```

可以在框底部用一行小字概括实现：

```text
6 long-range buckets → compact numeric sketch → MLP
```

#### A2. Semantic Profile

第二条箭头：

```text
X_u^L
→ Prototype-rule matching
→ Soft membership q_u^L
```

同时从上方离线模块中的 `Macro Prototypes P^L={p_k^L}` 画一条灰色虚线箭头进入 **Prototype-weighted Mixture**。

连接关系必须画成：

```text
Soft membership q_u^L ─┐
                       ├→  p̄_u^L = Σ_k q_uk^L p_k^L
Macro Prototypes P^L ──┘
```

把该输出标为：

```text
Semantic Profile p̄_u^L
```

其中分位数阈值不是直接权重；它们只用于将用户统计量转换成 soft membership，soft membership 才用于加权离线原型。

#### A3. Macro gated fusion

让 `Numerical Profile s_u^L` 和 `Semantic Profile p̄_u^L` 两条实线共同进入一个蓝色融合框：

```text
Gated Profile Fusion
z_u^L = LN(φ_p(p̄_u^L) + g_u^L ⊙ φ_a(s_u^L))
```

从该框输出：

```text
z_u^L
Profile-level representation
```

在 Macro 大框右下角明确标注：

```text
No long event-sequence Transformer
Compress redundant long histories
```

### B. 中路：Meso-Transition Modeling

整个 Meso 大模块使用橙色，标题写：

```text
Meso-Transition Modeling  E_trans
Mid range → Transition-level modeling
```

Meso 需要画两条输入路径：有序桶轨迹和跨尺度变化上下文。

#### B1. Ordered bucket trajectory

从 `X_u^M` 画实线：

```text
X_u^M
→ Ordered Bucket Descriptors b_u,1:B
→ Bucket Sequence Encoder E_b
→ H_u^M
```

在 `Bucket Sequence Encoder` 内部用小字写：

```text
5 ordered ≤7-day buckets
temporal Transformer + compact attention tokens
```

不需要把 dense projector、category embedding、learnable queries分别画成独立大模块。

`H_u^M` 分成两条箭头：

```text
H_u^M → Pool(H_u^M)
H_u^M → Meso Temporal-Semantic Fusion F_M
```

#### B2. Scale-aware change context

从三个尺度输入 `X_u^L`、`X_u^M`、`X_u^S` 分别画三条细实线或细虚线，共同进入：

```text
Change( X_u^L, X_u^M, X_u^S )
```

该框内部只写论文 claim 对应的变化类型：

```text
Recent-to-history ratios
Density shifts
Bursts
Modality shifts
```

输出：

```text
c_u
Scale-aware Change Context
```

#### B3. Transition token compiler

将以下两个输入汇合：

```text
Pool(H_u^M) ─┐
             ├→ Transition Token Compiler C
c_u ─────────┘
```

输出：

```text
T_u^M
Transition Semantic Tokens
```

代码实现中生成 2 个 transition tokens；可以写成小注释：

```text
context-conditioned transition tokens
```

#### B4. Temporal-semantic fusion

连接必须画成：

```text
H_u^M ──┐
        ├→ Meso Temporal-Semantic Fusion F_M → h_u^M
T_u^M ──┘
```

融合框内小字写：

```text
[temporal trajectory; transition tokens]
→ Transformer fusion
```

#### B5. Meso prototype residual

从 `h_u^M` 画一条实线进入：

```text
Prototype Matching
```

同时从上方离线模块中的 `Meso Prototypes P^M={p_k^M}` 画灰色虚线进入同一模块。模块内部用小字写：

```text
cosine matching → soft prototype mixture
```

输出：

```text
φ_p(Σ_k q_uk^M p_k^M)
Transition Concept Residual
```

然后把 `h_u^M` 和该 residual 共同接入：

```text
Gated Prototype Residual
z_u^M = h_u^M + g_u^M ⊙ φ_p(Σ_k q_uk^M p_k^M)
```

输出：

```text
z_u^M
Transition-level representation
```

必须区分：

- `T_u^M` 是由 `[Pool(H_u^M);c_u]` 动态生成的 transition semantic tokens；
- `P^M` 是离线文本 prototype，用于产生 gated semantic residual；
- 两者不能画成同一个模块。

### C. 下路：Micro-Trigger Modeling

整个 Micro 大模块使用红色，标题写：

```text
Micro-Trigger Modeling  E_event
Short range → Event-level detail preservation
```

连接关系：

```text
X_u^S
→ Chronologically Ordered Events
→ Multimodal Event Embedding
→ Time-Aware Sequence Encoder F_S
→ Compact Attention Pooling
→ z_u^S
```

在 **Multimodal Event Embedding** 中写论文公式：

```text
h_ui^S = φ_x(x_i) + E_c(c_i) + E_m(m_i) + φ_t(δ_i)
```

框内用四个短标签表示需要保留的细节：

```text
Value
Category
Modality
Timing/order
```

在 `Time-Aware Sequence Encoder + Compact Attention Pooling` 内用小字写：

```text
event Transformer, recency-aware compact tokens
```

输出标注：

```text
z_u^S
Event-level representation
```

在 Micro 大框内醒目标注：

```text
No semantic-prototype branch
Preserve local triggering details
```

不要从上方离线 prototype 模块向 Micro 画任何箭头。

## 四、Cross-Scale Interaction

在三条分支右侧画一个紫色汇合模块。

让三条分支输出分别以实线进入 token stack：

```text
z_u^L ─┐
z_u^M ─┼→ [z_cls; z_u^L; z_u^M; z_u^S]
z_u^S ─┘
```

该 token stack 指向：

```text
Cross-Scale Transformer  Tr_cross
```

Transformer 内部小字：

```text
Exchange complementary evidence across scales
```

从 CLS 位置输出：

```text
h_u
Shared Interaction State
```

这一主路径表示跨尺度依赖交互。

## 五、Scale-Semantic Re-injection

必须画一条明显绕过 Cross-Scale Transformer 的并行 skip path，这是框架图最重要的连接之一。

让 `z_u^L`、`z_u^M`、`z_u^S` 除了进入 Cross-Scale Transformer 外，再分别分叉一条实线进入：

```text
Adaptive Scale Aggregation
α = softmax(ω)
r_u = α_L z_u^L + α_M z_u^M + α_S z_u^S
```

代码中 learned scale strengths 使用有序正参数化，可以只在框底部用小字标注：

```text
learned scale calibration
```

不要为 softplus、有序约束或时间衰减单独画大模块。

然后将两条路径汇合：

```text
h_u ─┐
     ├→ Re-injection Gate
r_u ─┘
```

Gate 框内写：

```text
g_u = σ(W_g[h_u;r_u])
```

Gate 输出控制 `r_u`，与 `h_u` 做 residual addition：

```text
z_u = h_u + g_u ⊙ r_u
```

把最终输出框命名为：

```text
Scale-Semantic Re-injection
Final Task Representation z_u
```

在旁边用一句很短的说明：

```text
Restore profile-, transition-, and event-level evidence after interaction
```

不要把 Re-injection 画成普通 concat，也不要只画在 Cross-Scale Transformer 内部；必须表现为一条独立的 direct scale-semantic residual path。

## 六、多标签预测

从 `z_u` 画实线箭头指向：

```text
Multi-Label MLP
```

再指向：

```text
Sigmoid
```

最后输出：

```text
ŷ_u ∈ [0,1]^L
Future sparse multi-label events
```

可在小字中标注：

```text
MBD-mini: L=4, future one-month window
```

## 七、上方离线 Behavioral Prototype Construction

在主图上方画一个完整的灰色虚线大框：

```text
Offline Behavioral Prototype Construction
Train split only; no language model at inference
```

内部从左到右画：

```text
Train-Split Behavioral Summaries + Endpoint Labels
→ Statistical Aggregation and q10…q90 Thresholds
→ Single/Pair Rule Mining
→ Coverage and Label-Lift Ranking
→ Qwen3-14B Prototype Distillation
→ Prototype Specifications
→ Qwen3-Embedding-0.6B
```

最终产生两个输出：

```text
Macro Prototypes P^L,  K_L=10
Meso Prototypes  P^M,  K_M=8
```

同时保留：

```text
Quantile Rules and Thresholds
```

箭头连接要求：

1. `Macro Prototypes P^L` 灰色虚线连接 Macro 的 `Prototype-weighted Mixture`。
2. `Macro Quantile Rules` 灰色虚线连接 Macro 的 `Prototype-rule matching`，用于产生 `q_u^L`。
3. `Meso Prototypes P^M` 灰色虚线连接 Meso 的 `Prototype Matching / Gated Prototype Residual`。
4. Macro/Meso rules 还以训练虚线连接下方的 `Prototype Supervision`。
5. 不向 Micro 连接任何 prototype。

在该区域底部用一句话解释：

```text
Prototypes define semantic concepts;
quantile rules convert each user's statistics into soft memberships.
```

## 八、下方 Cross-Stage Learning

将下方面板分成左右两个阶段，中间画一条箭头表示从预训练 checkpoint 转入微调。

### Stage 1: Masked Contrastive Pretraining

画同一个历史输入产生三路：

```text
History H_u
├→ Masked View 1 → Shared ScaleMatch Encoder → z_u^(1)
├→ Masked View 2 → Shared ScaleMatch Encoder → z_u^(2)
└→ Clean View    → Shared ScaleMatch Encoder → stop-gradient z_u^clean
```

注意三个 Encoder 画成同一个共享权重模块的三个调用，不要画成三个独立模型。

损失连接：

```text
z_u^(1) ↔ z_u^(2)
→ NT-Xent Consistency  L_con

z_u^(1), z_u^(2) → stop-gradient z_u^clean
→ Representation Recovery  L_rec

z_u^(1), z_u^(2) → Aggregated Scale Summary
→ Summary Alignment  L_align
```

从两路前向中的 `z_u^L` 和 `z_u^M` 画训练期虚线到：

```text
Persistent Prototype Supervision L_proto
```

再汇总：

```text
L_SSL = λ_c L_con + λ_r L_rec + λ_a L_align
L_PT = L_SSL + L_proto
```

不要画输入字段 reconstruction decoder；`L_rec` 是 masked-view 最终表示向 clean-view 最终表示恢复。

### Stage 2: Supervised Fine-Tuning

画：

```text
Pretrained ScaleMatch
→ Fine-tuned ScaleMatch
→ Multi-label prediction ŷ_u
```

标签 `y_u` 与预测 `ŷ_u` 连接到：

```text
Class-Weighted BCE  BCE_w
```

Macro/Meso representations 继续以训练期虚线连接：

```text
Persistent Prototype Supervision L_proto
```

最终写：

```text
L_FT = BCE_w(y_u,ŷ_u) + L_proto
```

在两个阶段之间用醒目的水平箭头表示：

```text
Prototype supervision persists across the stage boundary
```

这对应论文中的 Cross-Stage Learning claim。

## 九、视觉图例

在右下角加入简洁图例：

```text
Solid arrow: online forward flow
Gray dashed arrow: offline prototype artifact
Colored dashed arrow: training-only supervision
Blue: Macro/Profile level
Orange: Meso/Transition level
Red: Micro/Event level
Purple: Cross-scale interaction and re-injection
```

三条分支上方或左侧分别放置三个核心短语：

```text
Compress long-range histories
Model mid-range transitions
Preserve short-range details
```

## 十、必须避免的错误

1. 不要把三条尺度分支画成结构相同的三个 Transformer。
2. 不要给 Macro 画长事件序列 Transformer；它是 numerical profile 与 semantic profile 的画像压缩。
3. 不要把分位数阈值直接画成 prototype weights；分位数规则先产生 soft membership，soft membership 才加权离线原型。
4. 不要混淆 Meso 的动态 transition tokens 与离线 Meso textual prototypes。
5. 不要给 Micro 添加 prototype、LLM、semantic token 或 prototype loss。
6. 不要把 Qwen 模型画进在线前向路径。
7. 不要把 Cross-Scale Transformer 与 Scale-Semantic Re-injection 合并成一个框。
8. 不要漏画 `z_u^L,z_u^M,z_u^S` 同时指向 Cross-Scale Transformer 和 Adaptive Scale Aggregation 的双重出边。
9. 不要把 Re-injection 画成 concat；它是 adaptive weighted residual、sigmoid vector gate 和 residual addition。
10. 不要把 `L_rec` 画成输入字段重建；它是 representation recovery。
11. 不要让过多代码实现细节抢占主视觉。投影层、具体 embedding 字段、query 数量、层数和时间衰减只作为大模块内部的小字，不单独占据一级框。

最终图应当让读者沿着箭头一眼读出：

```text
History
→ three ranges
→ three deliberately different representation resolutions
→ specialized z_u^L / z_u^M / z_u^S
→ cross-scale interaction h_u
+ direct scale-semantic residual r_u
→ re-injected representation z_u
→ sparse multi-label prediction
```

并同时通过上下辅助面板读出：

```text
Offline task-relevant prototypes guide Macro and Meso,
while masked pretraining and persistent prototype supervision
support learning under sparse endpoint labels.
```
