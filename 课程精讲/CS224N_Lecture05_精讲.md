---
title: "CS224N 2026 · Lecture 5"
subtitle: "Attention and Transformers | 注意力机制与 Transformer 精讲"
author: "Stanford CS224N 学习笔记"
lang: zh-CN
---

本笔记整理自本次对话对 Diyi Yang 的 Stanford CS224N Lecture 5（70 页课件）的精讲。按原课件从 RNN 的结构缺陷到 Transformer 的演进顺序展开，补充数学推导、手算示例、张量维度和 PyTorch 实现。页码指 PDF 实际页码；现代 LLM 优化及 MiniGPT 属于教学延伸。

# 0. 课程知识地图

| PDF 页码 | 知识模块 | 学习重点 |
|---|---|---|
| P3–13 | Vanishing & Exploding Gradients | 梯度消失、梯度爆炸 |
| P14–21 | Machine Translation | Encoder、Decoder、信息瓶颈 |
| P22–38 | Attention | 点积、Softmax、加权求和 |
| P39–42 | Self-Attention | Query、Key、Value |
| P43–52 | Self-Attention 的结构缺陷 | 位置编码、FFN、Mask |
| P53–59 | Multi-Head Attention | 多头注意力、矩阵运算、缩放点积 |
| P60–66 | Transformer Architecture | Residual、LayerNorm、Encoder、Decoder |
| P67–70 | Transformer 的表现与局限 | 二次复杂度、长上下文 |

```mermaid
flowchart TD
    A["Vanilla RNN"] --> B["梯度消失 / 长距离依赖"]
    B --> C["LSTM"]
    A --> D["Seq2Seq Encoder-Decoder"]
    D --> E["固定长度 Context 瓶颈"]
    E --> F["Cross-Attention"]
    F --> G["Self-Attention"]
    G --> H["Position Encoding"]
    G --> I["Feed-Forward Network"]
    G --> J["Causal Mask"]
    H --> K["Transformer"]
    I --> K
    J --> K
    K --> L["Encoder-only"]
    K --> M["Decoder-only"]
    K --> N["Encoder-Decoder"]
```

# 1. RNN 的梯度消失与梯度爆炸（P3–13）

## 1.1 回顾 Vanilla RNN

上一节课学习过 RNN 的前向传播：

$$h^{(t)}=\sigma(W_hh^{(t-1)}+W_xx^{(t)}+b)$$

| 符号 | 含义 | 示例维度 |
|---|---|---|
| $x^{(t)}$ | 当前时间步的输入向量 | $128\times1$ |
| $h^{(t-1)}$ | 上一个时间步的隐藏状态 | $256\times1$ |
| $h^{(t)}$ | 当前隐藏状态 | $256\times1$ |
| $W_h$ | 隐藏状态之间的权重矩阵 | $256\times256$ |
| $W_x$ | 输入到隐藏层的权重矩阵 | $256\times128$ |
| $b$ | 偏置向量 | $256\times1$ |
| $\sigma$ | 激活函数 | Tanh 等 |

```mermaid
flowchart LR
    X1["x¹"] --> H1["h¹"]
    X2["x²"] --> H2["h²"]
    X3["x³"] --> H3["h³"]
    X4["x⁴"] --> H4["h⁴"]
    H1 -->|Wh| H2
    H2 -->|Wh| H3
    H3 -->|Wh| H4
    H4 --> J["Loss J⁴"]
```

每个时间步使用的是**同一个 $W_h$ 权重矩阵**，而不是分别训练四个不同的矩阵。

## 1.2 梯度消失如何产生？

课件 P4–8 使用四个时间步的 RNN 展开链式法则。假设需要计算第 4 个时间步的 Loss 对第 1 个隐藏状态的梯度：

$$\frac{\partial J^{(4)}}{\partial h^{(1)}}$$

从目标向前回推：$J^{(4)}\to h^{(4)}\to h^{(3)}\to h^{(2)}\to h^{(1)}$。

采用列向量梯度约定：

$$\begin{aligned}
\frac{\partial J^{(4)}}{\partial h^{(1)}}={}&
\left(\frac{\partial h^{(2)}}{\partial h^{(1)}}\right)^T
\left(\frac{\partial h^{(3)}}{\partial h^{(2)}}\right)^T\\
&\cdot\left(\frac{\partial h^{(4)}}{\partial h^{(3)}}\right)^T
\frac{\partial J^{(4)}}{\partial h^{(4)}}
\end{aligned}$$

三个 Jacobian 矩阵就是梯度向前面的隐藏状态传递时必须经过的局部导数。简化为标量，假设每次局部导数为 0.5，且 $\partial J^{(4)}/\partial h^{(4)}=1$，那么最初位置梯度为 $0.5^3\times1=0.125$。

| 反向传播距离 | 梯度计算 | 梯度大小 |
|---:|---:|---:|
| 0 | $0.5^0$ | 1 |
| 1 | $0.5^1$ | 0.5 |
| 5 | $0.5^5$ | 0.03125 |
| 10 | $0.5^{10}$ | 0.00097656 |
| 20 | $0.5^{20}$ | $9.54\times10^{-7}$ |
| 100 | $0.5^{100}$ | $7.89\times10^{-31}$ |

梯度随着传播距离呈指数级衰减。这就是 **Vanishing Gradient（梯度消失）**。

## 1.3 为什么局部梯度会小于 1？

$$z^{(t)}=W_hh^{(t-1)}+W_xx^{(t)}+b$$
$$h^{(t)}=\tanh(z^{(t)}),\qquad \tanh'(z)=1-\tanh^2(z)$$

对应 Jacobian：

$$\frac{\partial h^{(t)}}{\partial h^{(t-1)}}=\operatorname{diag}(1-(h^{(t)})^2)W_h$$

梯度衰减取决于激活函数导数，以及循环权重矩阵在不同方向上对向量的缩放效果。不是说 $W_h$ 中每个元素小于 1 就必定梯度消失，而要考虑整个矩阵及其连乘性质。

## 1.4 为什么影响语言模型？

课件 P10 的打印车票例子：最初出现 tickets，经过打印机缺墨、购买墨粉、安装墨粉等一系列描述，最后要预测 ``she finally printed her ________''。正确答案是 tickets。两次出现 tickets 的位置相距很远，若后面的 Loss 无法有效提供学习早期信息的梯度，模型就难以学习这种 **Long-range Dependency（长距离依赖）**。

前向传播关注历史信息能否保留到后面的隐藏状态；反向传播关注后面的 Loss 能否提供足够的梯度信号，让模型学会保留历史信息。两者相关但不同。

## 1.5 梯度爆炸（Exploding Gradient）

若局部梯度缩放系数为 2，99 次传播后为 $2^{99}$。SGD 更新公式：

$$\theta_{\text{new}}=\theta_{\text{old}}-\eta\nabla_\theta J$$

梯度过大时，参数可能更新过猛，导致 Loss 震荡甚至 Inf 或 NaN。

**Gradient Clipping（P12）**：假设 $g=[3,4]^T$，其 L2 范数为 5，最大允许范数为 1，则 $g_{\text{clipped}}=g/5=[0.6,0.8]^T$。方向不变，大小被限制。

```python
optimizer.zero_grad()
logits = model(inputs)
loss = F.cross_entropy(logits, targets)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

梯度裁剪必须在 `loss.backward()` 后、`optimizer.step()` 前。

## 1.6 如何解决梯度消失？

| 方案 | 核心思想 |
|---|---|
| LSTM | 独立记忆状态，减少历史信息反复覆盖 |
| Attention | 为远距离位置建立直接的信息传递路径 |
| Residual Connection | 为深层网络建立梯度传播的快捷路径 |

LSTM 记忆状态具有加法结构：

$$c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$$

当遗忘门 $f_t$ 接近 1 时，历史记忆更容易保留。但 LSTM 仍然存在时间步的顺序依赖。本课后续转向 Attention。

# 2. Machine Translation 与 Seq2Seq（P14–21）

## 2.1 机器翻译

输入 `I like deep learning`，输出 `我 喜欢 深度 学习`。数学表示为 $x=(x_1,\ldots,x_n)$，$y=(y_1,\ldots,y_m)$，其中 $n,m$ 不必相等。Seq2Seq 不仅用于翻译，也用于摘要、对话、句法分析、代码生成。

## 2.2 Encoder-Decoder 架构

```mermaid
flowchart LR
    X1["I"] --> H1["h₁"]
    X2["love"] --> H2["h₂"]
    X3["AI"] --> H3["h₃"]
    H1 --> H2
    H2 --> H3
    H3 --> C["Context Vector"]
    C --> D1["s₁"]
    S["START"] --> D1
    D1 --> Y1["我"]
    Y1 --> D2["s₂"]
    D1 --> D2
    D2 --> Y2["喜欢"]
    Y2 --> D3["s₃"]
    D2 --> D3
    D3 --> Y3["AI"]
```

Encoder 逐步编码：$h_i=f_{\text{enc}}(x_i,h_{i-1})$，最终 $c=h_n$。Decoder 使用 Context 及此前生成的内容：

$$s_0=c,\quad s_t=f_{\text{dec}}(y_{t-1},s_{t-1}),\quad \hat y_t=\operatorname{softmax}(W_os_t+b_o)$$

这里对应前面学习过的 Context 与 Encoder 的位置：原始输入必须经过 Encoder 才能得到 Context，随后被 Decoder 使用。反向传播沿计算图的反方向：Loss → Decoder → Context Vector → Encoder。Context 不是提前存在的独立网络层。

## 2.3 Conditional Language Model

普通语言模型 $P(y)=\prod_{t=1}^T P(y_t\mid y_{1:t-1})$；翻译多了源序列 $x$ 作为条件：

$$\boxed{P(y\mid x)=\prod_{t=1}^T P(y_t\mid y_{1:t-1},x)}$$

例如 $x=\text{I love AI}$，目标序列概率为：

$$\begin{aligned}
P(y\mid x)={}&P(\text{我}\mid x)P(\text{喜欢}\mid\text{我},x)\\
&\cdot P(\text{AI}\mid\text{我,喜欢},x)\\
&\cdot P(\text{EOS}\mid\text{我,喜欢,AI},x)
\end{aligned}$$

## 2.4 Seq2Seq 如何训练？

课件 P19：

$$J(\theta)=-\frac1T\sum_{t=1}^T\log P_\theta(y_t^*\mid y_{1:t-1}^*,x)$$

$y_t^*$ 是真实目标 Token，$T$ 是目标序列长度，$\theta$ 包含 Encoder 和 Decoder 全部参数。Teacher Forcing 的例子：

| 时间步 | Decoder 输入 | 真实预测目标 |
|---|---|---|
| 1 | START | 我 |
| 2 | 我 | 喜欢 |
| 3 | 喜欢 | AI |
| 4 | AI | EOS |

训练时输入真实的上一个 Token，推理时通常输入模型自己生成的上一个 Token。Encoder 和 Decoder 通过同一 Loss 端到端优化。

## 2.5 Bottleneck Problem（信息瓶颈）

传统 Seq2Seq 将整个源序列压缩为一个固定维度的向量。如 $h_n\in\mathbb R^{512}$，无论输入 10、100 还是 1000 个 Token，Decoder 接收到的 Context 都只有 512 个特征。

```mermaid
flowchart LR
    A["1000 个输入 Token"] --> B["RNN Encoder"]
    B --> C["512 维 Context"]
    C --> D["RNN Decoder"]
    D --> E["输出序列"]
```

梯度消失是远距离误差信号难以传播；信息瓶颈是大量输入信息集中在固定长度表示中。为什么不让 Decoder 每次生成时直接查看 Encoder 的所有隐藏状态？这就引出了 Attention。

# 3. Attention 注意力机制（P22–38）

## 3.1 Attention 的本质

课件 P24 将 Attention 与 Lookup Table 比较。**Attention 是根据 Query 对一组 Value 进行动态加权求和。**

Mean Pooling：$c=(h_1+h_2+h_3+h_4)/4$。Attention 将固定平均改为动态加权：

$$c_t=\sum_{i=1}^n\alpha_{ti}h_i$$

| Encoder 隐藏状态 | Mean Pooling | Attention |
|---|---:|---:|
| $h_1$ | 0.25 | 0.70 |
| $h_2$ | 0.25 | 0.10 |
| $h_3$ | 0.25 | 0.10 |
| $h_4$ | 0.25 | 0.10 |

Attention 的权重根据当前 Query 与 Key 动态计算，而不是提前固定。这个例子得到 $c_t=0.7h_1+0.1h_2+0.1h_3+0.1h_4$。

## 3.2 完整计算过程（P25–36）

法语到英语：`il a m' entarté` → `he hit me with a pie`。Encoder 产生 $h_1,h_2,h_3,h_4$，Decoder 当前隐藏状态为 $s_t$。

**Step 1：Attention Scores**

$$e_{ti}=s_t^Th_i,\qquad e_t=[s_t^Th_1,s_t^Th_2,s_t^Th_3,s_t^Th_4]^T$$

**Step 2：Softmax / Attention Distribution**

$$\alpha_{ti}=\frac{\exp(e_{ti})}{\sum_{j=1}^n\exp(e_{tj})}$$

假设分数为 $[3,1,0,2]$：

| 源语言 Token | Score | Weight |
|---|---:|---:|
| il | 3 | 0.6439 |
| a | 1 | 0.0871 |
| m' | 0 | 0.0321 |
| entarté | 2 | 0.2369 |

Score 可以为任意实数，Weight 在 0 到 1 之间且总和为 1。此时 Decoder 主要关注 il。

**Step 3：Weighted Sum / Attention Output**

$$c_t=\sum_{i=1}^n\alpha_{ti}h_i=0.6439h_1+0.0871h_2+0.0321h_3+0.2369h_4$$

每个 Decoder 时间步都会产生不同的 Context Vector。

**Step 4：Concatenate 并预测 Token**

$$u_t=[s_t;c_t],\qquad \hat y_t=\operatorname{softmax}(W_ou_t+b_o)$$

若 $s_t,c_t\in\mathbb R^{256}$，则 $u_t\in\mathbb R^{512}$。Concatenation 是拼接，不是相加。

```mermaid
flowchart TD
    H["Encoder Hidden States"] --> E["Dot Product"]
    S["Decoder Hidden State sₜ"] --> E
    E --> A["Attention Scores"]
    A --> SM["Softmax"]
    SM --> W["Attention Weights"]
    W --> WS["Weighted Sum"]
    H --> WS
    WS --> C["Context Vector cₜ"]
    C --> CAT["Concatenation"]
    S --> CAT
    CAT --> L["Linear Layer"]
    L --> P["Vocabulary Softmax"]
    P --> Y["Next Token"]
```

## 3.3 Attention 权重如何训练？

训练数据通常不直接监督「预测 he 时应关注 il 的权重」，而只提供正确的目标 Token。Loss 沿输出层、Context、Attention Weights、Scores 回传到 Encoder/Decoder 参数。点积、Softmax、加权求和均可微。

对 $c=\sum_j\alpha_jv_j$，可以得到：

$$\frac{\partial c}{\partial e_j}=\alpha_j(v_j-c)$$
$$\frac{\partial J}{\partial e_j}=\alpha_j\left(\frac{\partial J}{\partial c}\right)^T(v_j-c)$$

因此每个位置的 Attention Score 可以接收最终 Loss 的梯度；模型能在没有人工词语对齐标注时学习 Soft Alignment。

## 3.4 PyTorch 实现 RNN Attention

```python
import torch
import torch.nn.functional as F

# Encoder 的四个隐藏状态
H = torch.tensor([
    [1.0, 0.0, 0.5],
    [0.2, 0.5, 0.1],
    [0.1, 1.0, 0.2],
    [0.8, 0.2, 1.0]
])
# Decoder 当前隐藏状态
s = torch.tensor([1.0, 0.0, 0.5])

scores = H @ s                       # Dot Product
weights = F.softmax(scores, dim=-1)  # Softmax
context = weights @ H                # Weighted Sum
combined = torch.cat([s, context], dim=-1)

print("scores:", scores)
print("weights:", weights)
print("context:", context)
print("combined:", combined)
```

| 变量 | Shape | 含义 |
|---|---|---|
| `H` | `(4, 3)` | 4 个 Encoder 隐藏状态 |
| `s` | `(3,)` | Decoder 当前隐藏状态 |
| `scores` | `(4,)` | 四个位置的匹配分数 |
| `weights` | `(4,)` | 注意力权重 |
| `context` | `(3,)` | 聚合后的信息向量 |
| `combined` | `(6,)` | 拼接后的向量 |

## 3.5 Attention 解决了什么？（P37）

| 问题 | 解决方式 |
|---|---|
| Information Bottleneck | Decoder 访问所有 Encoder 隐藏状态 |
| Vanishing Gradient | 为远距离状态建立更短的梯度传播路径 |
| Long-range Dependency | 直接关注远处位置 |
| Alignment | 学习源语言与目标语言软对齐 |
| Interpretability | 观察 Attention Weight 分布 |

注意力权重仅提供部分可解释性，不等同于模型决策的完整因果解释。此时仍有 RNN；既然 Attention 能传递信息，为什么还需要 Recurrence？

# 4. Self-Attention 自注意力（P39–42）

## 4.1 从 RNN 到 Self-Attention

```mermaid
flowchart LR
    A["Token 1"] --> B["Token 2"]
    B --> C["Token 3"]
    C --> D["Token 4"]
```

RNN 中 Token 1 的信息到达 Token 4 要经过中间状态。Self-Attention 则直接聚合允许访问的位置：

```mermaid
flowchart TD
    A["Token 1"] --> D["Token 4 的新表示"]
    B["Token 2"] --> D
    C["Token 3"] --> D
    E["Token 4"] --> D
```

一层全局 Self-Attention 中，两个允许相互访问的位置之间的信息路径不随序列长度增加。

## 4.2 Cross-Attention 与 Self-Attention

| 对比 | Cross-Attention | Self-Attention |
|---|---|---|
| Query 来源 | Decoder | 当前序列 |
| Key 来源 | Encoder | 当前序列 |
| Value 来源 | Encoder | 当前序列 |
| 作用 | 两序列之间信息交互 | 同一序列内部信息交互 |
| 应用 | 机器翻译 | Transformer、GPT |

例如 `The animal didn't cross the street because it was tired.`，计算 it 的新表示时，Self-Attention 可以聚合 animal 等可见位置的信息。得到 **Contextualized Representation（上下文化表示）**。

## 4.3 Query、Key、Value 到底是什么？

可类比 RAG 向量检索：

| Attention 概念 | 类比 | 作用 |
|---|---|---|
| Query | 查询向量 | 要找什么信息 |
| Key | 匹配索引向量 | 能匹配什么查询 |
| Value | 内容表示 | 匹配后实际传递什么 |

Attention 是可微的密集加权聚合；RAG 检索往往涉及外部索引和 Top-K 文档返回，两者并非同一算法。

对于输入 $x_i\in\mathbb R^d$：

$$q_i=W_Qx_i,\qquad k_i=W_Kx_i,\qquad v_i=W_Vx_i$$

```mermaid
flowchart TD
    X["Token Embedding xᵢ"] --> WQ["WQ"]
    X --> WK["WK"]
    X --> WV["WV"]
    WQ --> Q["Query qᵢ"]
    WK --> K["Key kᵢ"]
    WV --> V["Value vᵢ"]
```

$W_Q,W_K,W_V$ 是可训练参数（此处重命名课件投影权重，避免与 Q/K/V 中间张量混淆）。Q、K、V 是输入经过三个不同的线性变换得到的表示，而不是人工定义的语义属性。

## 4.4 为什么不直接使用 Embedding？

如果直接使用 $e_{ij}=x_i^Tx_j$，只能使用同一套特征匹配。不同投影使匹配函数更加灵活：

$$e_{ij}=q_i^Tk_j=(W_Qx_i)^T(W_Kx_j)=x_i^TW_Q^TW_Kx_j$$

另有 $v_j=W_Vx_j$，将匹配特征与传递特征分离。例如，Q/K 学习匹配代词与名词，V 传递名词信息；并不代表每个 Head 必有明确人类语义。

## 4.5 Self-Attention 三个核心公式

$$q_i=W_Qx_i,\quad k_i=W_Kx_i,\quad v_i=W_Vx_i$$
$$e_{ij}=q_i^Tk_j,\qquad \alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{j'=1}^n\exp(e_{ij'})}$$
$$o_i=\sum_{j=1}^n\alpha_{ij}v_j$$

$j'$ 是遍历所有 Key 的求和索引，类似 Word2Vec 中的 $w'$。固定 $i$，遍历 $j'$。

## 4.6 手算一次完整 Self-Attention

三个 Token：`I love AI`，每个 Token 两个特征，假设投影后：

$$Q=K=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},\qquad V=\begin{bmatrix}1&2\\3&4\\5&6\end{bmatrix}$$

这里令 Q=K 仅为简化手算。真实模型一般不同。

**Step 1：计算所有匹配分数**

$$S=QK^T=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\begin{bmatrix}1&0&1\\0&1&1\end{bmatrix}=\begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix}$$

| Query / Key | I | love | AI |
|---|---:|---:|---:|
| I | 1 | 0 | 1 |
| love | 0 | 1 | 1 |
| AI | 1 | 1 | 2 |

例如 $S_{32}=q_3^Tk_2=1$，表示 AI 的 Query 与 love 的 Key 之间的分数。

**Step 2：沿 Key 维度逐行 Softmax**

第三行 $[1,1,2]$：

$$\alpha_3=\left[\frac{e^1}{2e^1+e^2},\frac{e^1}{2e^1+e^2},\frac{e^2}{2e^1+e^2}\right]$$
$$A\approx\begin{bmatrix}0.4223&0.1554&0.4223\\0.1554&0.4223&0.4223\\0.2119&0.2119&0.5761\end{bmatrix}$$

每行之和为 1（忽略四舍五入误差）。

**Step 3：Attention Matrix 乘 Value Matrix**

$$O=AV$$
$$o_3\approx0.2119\begin{bmatrix}1\\2\end{bmatrix}+0.2119\begin{bmatrix}3\\4\end{bmatrix}+0.5761\begin{bmatrix}5\\6\end{bmatrix}\approx\begin{bmatrix}3.7284\\4.7284\end{bmatrix}$$

AI 的新表示融合了三个 Token 的 Value 信息。未缩放、未 Mask 的基础公式：

$$\boxed{O=\operatorname{softmax}(QK^T)V}$$

# 5. Self-Attention 的三个结构缺陷（P43–52）

| 缺陷 | 解决方案 |
|---|---|
| 缺少内在顺序信息 | Positional Encoding |
| 缺少逐特征非线性变换 | Feed-Forward Network |
| 可能看到未来 Token | Causal Mask |

## 5.1 Positional Encoding（位置编码）

`Dog bites man` 与 `Man bites dog` 单词相同，语义却不同。无位置编码、无 Mask 的 Self-Attention 具有排列等变性（Permutation Equivariance）：重新排列输入，输出也随之排列，但不会额外获得顺序信息。因此在输入中加入位置向量：

$$\tilde x_i=x_i+p_i,\quad x_i,p_i\in\mathbb R^d$$

例如 $x_i=[0.2,0.5,0.1,0.8]^T$，$p_i=[0.1,0.3,0.6,0.2]^T$，则 $\tilde x_i=[0.3,0.8,0.7,1.0]^T$。同时携带 Token 与位置信息。

### Sinusoidal Positional Encoding

按原始 Transformer 论文的标准索引形式：

$$PE(pos,2i)=\sin\left(\frac{pos}{10000^{2i/d}}\right)$$
$$PE(pos,2i+1)=\cos\left(\frac{pos}{10000^{2i/d}}\right)$$

| 符号 | 含义 |
|---|---|
| $pos$ | Token 的位置 |
| $i$ | 正弦、余弦特征对的索引 |
| $d$ | Embedding 维度 |
| $2i,2i+1$ | 偶数、奇数特征维度 |
| 10000 | 控制频率范围的常数 |

当 $d=4$：$PE(pos)=[\sin(pos),\cos(pos),\sin(pos/100),\cos(pos/100)]^T$。

| Position | 第 0 维 | 第 1 维 | 第 2 维 | 第 3 维 |
|---:|---:|---:|---:|---:|
| 0 | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 0.9999 |
| 2 | 0.9093 | -0.4161 | 0.0200 | 0.9998 |
| 3 | 0.1411 | -0.9900 | 0.0300 | 0.9996 |

高频对短距离变化敏感，低频在长距离上缓慢变化，多种频率共同形成位置向量模式。

```python
import torch
import math

seq_len = 10
d_model = 4
position = torch.arange(seq_len).unsqueeze(1)
div_term = torch.exp(
    torch.arange(0, d_model, 2)
    * (-math.log(10000.0) / d_model)
)
pe = torch.zeros(seq_len, d_model)
pe[:, 0::2] = torch.sin(position * div_term)
pe[:, 1::2] = torch.cos(position * div_term)
print(pe)
```

`pe[:, 0::2]` 选择第 0、2、4……列，`pe[:, 1::2]` 选择第 1、3、5……列。固定位置编码无可训练参数，可以计算训练长度之外的位置编码，但不保证模型有良好的长度外推能力。

### Learned Positional Embedding

```python
import torch
import torch.nn as nn

max_seq_len = 4096
d_model = 768
position_embedding = nn.Embedding(max_seq_len, d_model)
positions = torch.arange(10)
pe = position_embedding(positions)
print(pe.shape)  # torch.Size([10, 768])
```

本质是可训练矩阵 $P\in\mathbb R^{4096\times768}$，第 i 行是位置 i 的 Embedding。方法灵活，但无法直接查找超出预设位置表长度的索引。

### 现代 LLM 中的位置表示（延伸）

| 方法 | 核心思想 | 代表模型 |
|---|---|---|
| Sinusoidal PE | 固定正弦、余弦向量 | 原始 Transformer |
| Learned PE | 可训练位置向量 | GPT-2、BERT |
| RoPE | 根据位置旋转 Query 和 Key | LLaMA |
| ALiBi | 根据相对距离调整 Score | BLOOM |

RoPE 不简单地把位置向量加到 Embedding，而是直接将位置信息融入 Q 和 K 的计算。

## 5.2 Feed-Forward Network（FFN）

Softmax 本身非线性，但 Attention 核心是 Value 的加权聚合，缺少对每个输出向量独立进行的逐元素非线性变换。因此加入 MLP：

$$\operatorname{FFN}(x)=W_2\operatorname{ReLU}(W_1x+b_1)+b_2$$

```mermaid
flowchart TD
    A["Attention Output: 768"] --> B["Linear: 768 → 3072"]
    B --> C["ReLU / GELU"]
    C --> D["Linear: 3072 → 768"]
    D --> E["FFN Output: 768"]
```

设 $d_{\text{model}}=768,d_{\text{ff}}=3072$，列向量约定下 $W_1\in\mathbb R^{3072\times768}$，$W_2\in\mathbb R^{768\times3072}$。

```python
ffn = nn.Sequential(
    nn.Linear(768, 3072),
    nn.ReLU(),
    nn.Linear(3072, 768)
)
```

| 模块 | 信息处理方式 |
|---|---|
| Attention | Token-to-Token Interaction，跨 Token 聚合 |
| FFN | Feature-to-Feature Transformation，单 Token 内特征变换 |

若 $X\in\mathbb R^{100\times768}$，Attention 负责 100 个 Token 之间的交互；FFN 使用同一套权重独立处理每个 Token：$(100,768)\to(100,3072)\to(100,768)$，不会混合不同位置的信息。

## 5.3 Causal Mask（因果掩码）

训练数据 `I love deep learning`，预测目标为：

| 当前输入 | 预测目标 |
|---|---|
| I | love |
| I love | deep |
| I love deep | learning |
| I love deep learning | EOS |

预测 love 时不能提前访问 love 或后续 Token，否则造成 Information Leakage。

| Query / Key | I | love | deep | learning |
|---|---|---|---|---|
| I | 可见 | — | — | — |
| love | 可见 | 可见 | — | — |
| deep | 可见 | 可见 | 可见 | — |
| learning | 可见 | 可见 | 可见 | 可见 |

$$M=\begin{bmatrix}0&-\infty&-\infty&-\infty\\0&0&-\infty&-\infty\\0&0&0&-\infty\\0&0&0&0\end{bmatrix}$$
$$S_{\text{masked}}=QK^T+M,\qquad A=\operatorname{softmax}(S_{\text{masked}})$$

为什么使用负无穷而非 0？$e^{-\infty}=0$，但 $e^0=1$。把禁止位置的分数设置为 0，Softmax 后仍可能获得非零权重。

```python
import torch
import torch.nn.functional as F

scores = torch.tensor([
    [1., 2., 3., 4.],
    [2., 1., 3., 4.],
    [3., 2., 1., 4.],
    [4., 3., 2., 1.]
])
mask = torch.triu(
    torch.ones(4, 4, dtype=torch.bool), diagonal=1
)
scores = scores.masked_fill(mask, float("-inf"))
weights = F.softmax(scores, dim=-1)
print(weights)
```

`torch.triu(..., diagonal=1)` 创建严格上三角区域：

```text
False  True   True   True
False  False  True   True
False  False  False  True
False  False  False  False
```

## 5.4 为什么 Transformer 训练可以并行？

RNN 即使拥有完整训练序列，也需要按 $h_1\to h_2\to h_3\to h_4$ 顺序计算。Transformer 可以一次输入整个训练序列，用矩阵乘法计算所有位置，再用 Mask 限制信息流动。

```text
输入: I     love  deep      learning
目标: love  deep  learning  EOS
```

所有位置的预测可在一次 Forward 中计算。**训练在序列维度并行，但自回归生成仍有顺序依赖**：下一个 Token 未生成，后续输入就未知。

# 6. Scaled Dot-Product Attention（P56–59）

$$\boxed{\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V}$$

加入 Causal Mask：

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V$$

## 6.1 矩阵维度

设 $n=10,d_{\text{model}}=768,d_k=d_v=64$。采用行向量表示，$X\in\mathbb R^{10\times768}$，$W_Q,W_K,W_V\in\mathbb R^{768\times64}$。

| 运算 | 输入 Shape | 输出 Shape |
|---|---|---|
| $XW_Q$ | $(10,768)(768,64)$ | $(10,64)$ |
| $XW_K$ | $(10,768)(768,64)$ | $(10,64)$ |
| $XW_V$ | $(10,768)(768,64)$ | $(10,64)$ |
| $K^T$ | $(10,64)$ | $(64,10)$ |
| $QK^T$ | $(10,64)(64,10)$ | $(10,10)$ |
| Softmax | $(10,10)$ | $(10,10)$ |
| $AV$ | $(10,10)(10,64)$ | $(10,64)$ |

$$\underbrace{(n,d_k)}_Q\underbrace{(d_k,n)}_{K^T}=\underbrace{(n,n)}_{\text{Scores}}$$
$$\underbrace{(n,n)}_{\text{Weights}}\underbrace{(n,d_v)}_V=\underbrace{(n,d_v)}_{\text{Output}}$$

第一个矩阵乘法寻找相关位置，第二个矩阵乘法聚合信息。

## 6.2 为什么除以 $\sqrt{d_k}$？

假设 Query 与 Key 的元素相互独立、均值为 0、方差为 1。

$$q^Tk=\sum_{i=1}^{d_k}q_ik_i,\quad \mathbb E[q^Tk]=0,\quad \operatorname{Var}(q^Tk)=d_k$$
$$\operatorname{Std}(q^Tk)=\sqrt{d_k}$$

| $d_k$ | 点积标准差 | 缩放后标准差 |
|---:|---:|---:|
| 16 | 4 | 1 |
| 64 | 8 | 1 |
| 256 | 16 | 1 |
| 1024 | 32 | 1 |

除以 $\sqrt{d_k}$ 抵消维度增加带来的典型幅度增长。分数差距过大会使 Softmax 饱和：

| Scores | Softmax 输出（近似） |
|---|---|
| [1,2,3] | [0.0900, 0.2447, 0.6652] |
| [2,4,6] | [0.0159, 0.1173, 0.8668] |
| [5,10,15] | [0.000045, 0.0067, 0.9933] |
| [10,20,30] | [0.000000002, 0.000045, 0.999955] |

Softmax 对角导数 $\partial a_i/\partial s_i=a_i(1-a_i)$。当 $a_i$ 接近 0 或 1 时导数趋近 0。缩放用于控制 Softmax 前的分数尺度，不是简单让权重变小。

## 6.3 PyTorch 单头 Attention

```python
import torch
import torch.nn.functional as F
import math

n = 10
d_model = 768
d_k = 64
X = torch.randn(n, d_model)
W_Q = torch.randn(d_model, d_k) / math.sqrt(d_model)
W_K = torch.randn(d_model, d_k) / math.sqrt(d_model)
W_V = torch.randn(d_model, d_k) / math.sqrt(d_model)

# 1. Linear Projection
Q = X @ W_Q
K = X @ W_K
V = X @ W_V
# 2. Scaled Dot Product
scores = Q @ K.T / math.sqrt(d_k)
# 3. Causal Mask
mask = torch.triu(
    torch.ones(n, n, dtype=torch.bool), diagonal=1
)
scores = scores.masked_fill(mask, float("-inf"))
# 4. Softmax
attention = F.softmax(scores, dim=-1)
# 5. Weighted Sum
output = attention @ V

print("Q:", Q.shape)
print("K:", K.shape)
print("V:", V.shape)
print("Scores:", scores.shape)
print("Attention:", attention.shape)
print("Output:", output.shape)
```

预期：Q/K/V 和 Output 均为 `(10,64)`；Scores 和 Attention 为 `(10,10)`。随机权重仅用于演示计算。

# 7. Multi-Head Attention 多头注意力（P53–58）

## 7.1 为什么多个 Head？

`The chef who cooked the meal was tired.` 可能同时存在 chef 与 was 的语法关系、cooked 与 meal 的动宾关系、tired 与 chef 的语义关系、相邻词的局部关系。单头只有一个 Attention Distribution，多头可在不同投影空间分别聚合。各 Head 并不是人为分配固定职责。

```mermaid
flowchart TD
    X["Input X"] --> H1["Head 1"]
    X --> H2["Head 2"]
    X --> H3["Head 3"]
    X --> H4["Head 4"]
    H1 --> C["Concatenate"]
    H2 --> C
    H3 --> C
    H4 --> C
    C --> W["Output Projection WO"]
    W --> O["Multi-Head Output"]
```

## 7.2 公式

第 $\ell$ 个 Head：

$$\operatorname{head}_\ell=\operatorname{Attention}(XW_Q^{(\ell)},XW_K^{(\ell)},XW_V^{(\ell)})$$
$$\operatorname{MultiHead}(X)=\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_H)W_O$$

$W_O$ 融合不同 Head 的输出特征。

## 7.3 为什么每个 Head 是 64 维？

在标准等宽多头设计中，设 $d_{\text{model}}=768,H=12$：

$$d_{\text{head}}=\frac{d_{\text{model}}}{H}=\frac{768}{12}=64$$

每个 Head 输出 $(n,64)$，12 个拼接为 $(n,768)$，再通过 $W_O\in\mathbb R^{768\times768}$ 得到 $(n,768)$。64 并非规定值，而是隐藏维度和 Head 数量决定的。

## 7.4 张量维度

假设 Batch=2，序列长度=10，隐藏维度=768，Head=12，Head Dim=64。

```python
Q = Q.reshape(2, 10, 12, 64)
Q = Q.transpose(1, 2)
```

| 阶段 | Shape |
|---|---|
| Input | `(2, 10, 768)` |
| Q/K/V Projection | `(2, 10, 768)` |
| Reshape | `(2, 10, 12, 64)` |
| Transpose | `(2, 12, 10, 64)` |
| Key Transpose | `(2, 12, 64, 10)` |
| Attention Scores | `(2, 12, 10, 10)` |
| Attention Weights | `(2, 12, 10, 10)` |
| Weighted Values | `(2, 12, 10, 64)` |
| Transpose Back | `(2, 10, 12, 64)` |
| Concatenate | `(2, 10, 768)` |
| Output Projection | `(2, 10, 768)` |

`scores = Q @ K.transpose(-2, -1)` 执行 $2\times12=24$ 组独立矩阵乘法，Batch 和 Head 是批量维度，不参与最后两个维度的矩阵乘法。这是高维数组、Broadcasting、Transpose 的实际应用。

## 7.5 从零实现 Multi-Head Attention

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, X, causal=True):
        B, T, D = X.shape
        H = self.num_heads
        d = self.head_dim
        # 1. Linear Projection
        Q = self.W_Q(X)
        K = self.W_K(X)
        V = self.W_V(X)
        # 2. Split Heads: (B, H, T, d)
        Q = Q.reshape(B, T, H, d).transpose(1, 2)
        K = K.reshape(B, T, H, d).transpose(1, 2)
        V = V.reshape(B, T, H, d).transpose(1, 2)
        # 3. Scaled Dot Product: (B, H, T, T)
        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(d)
        # 4. Causal Mask
        if causal:
            mask = torch.triu(
                torch.ones(T, T, device=X.device,
                           dtype=torch.bool), diagonal=1
            )
            scores = scores.masked_fill(mask, float("-inf"))
        # 5. Softmax
        attention = F.softmax(scores, dim=-1)
        # 6. Weighted Sum: (B, H, T, d)
        output = attention @ V
        # 7. Concatenate Heads
        output = output.transpose(1, 2).reshape(B, T, D)
        # 8. Output Projection
        output = self.W_O(output)
        return output, attention

X = torch.randn(2, 10, 768)
model = MultiHeadAttention(d_model=768, num_heads=12)
output, attention = model(X)
print("Output:", output.shape)
print("Attention:", attention.shape)
```

预期输出：`Output: torch.Size([2, 10, 768])`；`Attention: torch.Size([2, 12, 10, 10])`。`attention[0, 3]` 是第 0 个 Batch、第 3 个 Head 的完整 $(10,10)$ 注意力矩阵。

多头并非重复完整 768 维 Attention 12 次，而是划分总特征维度。等宽设计下核心矩阵乘法总复杂度仍约 $O(n^2d_{\text{model}})$，但多个 Head 的 Weight Matrix 会增加相关中间存储需求。

# 8. Residual Connection 与 Layer Normalization（P60–62）

## 8.1 Residual Connection（残差连接）

普通网络 $y=F(x)$；残差结构 $y=x+F(x)$。

```mermaid
flowchart TD
    X["Input X"] --> F["Neural Network F(X)"]
    F --> A["Add"]
    X -->|Residual| A
    A --> Y["Output X + F(X)"]
```

例如 $x=[1,2,3]^T,F(x)=[0.1,-0.3,0.5]^T$，得到 $y=[1.1,1.7,3.5]^T$。网络可以保留原始信息、学习特征变化。

为什么有助于反向传播？

$$\frac{\partial y}{\partial x}=I+\frac{\partial F(x)}{\partial x}$$
$$\nabla_xJ=\nabla_yJ+J_F(x)^T\nabla_yJ$$

第一项沿残差路径直接传递，不完全依赖 $F$ 内部梯度。直接跳跃连接的 Jacobian 是单位矩阵 I，而整个模块的导数并不恒等于 1。残差有助于缓解梯度消失，但不保证深层网络没有梯度问题。

## 8.2 Layer Normalization（层归一化）

假设 $x=[2,4,6,8]$。

$$\mu=\frac1d\sum_{i=1}^dx_i=5$$
$$\sigma^2=\frac1d\sum_{i=1}^d(x_i-\mu)^2=\frac{9+1+1+9}{4}=5$$
$$\hat x=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}\approx[-1.3416,-0.4472,0.4472,1.3416]$$

归一化后的向量均值约为 0，方差约为 1。再引入可训练参数：

$$\operatorname{LayerNorm}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$$

| 参数 | 含义 | 可训练？ |
|---|---|---|
| $\mu$ | 当前向量均值 | 否 |
| $\sigma^2$ | 当前向量方差 | 否 |
| $\epsilon$ | 防止除零的常数 | 否 |
| $\gamma$ | 特征缩放系数 | 是 |
| $\beta$ | 特征偏移量 | 是 |

课件 P62 的文字措辞不够严谨，标准归一化目标是零均值、单位方差，而不是单位均值；应用 $\gamma,\beta$ 后最终输出不一定仍保持零均值和单位方差。

## 8.3 LayerNorm 沿哪个维度计算？

$X\in\mathbb R^{2\times10\times768}$，沿最后一维独立处理每个 Token 的 768 个特征。

```python
mean = X.mean(dim=-1, keepdim=True)
var = X.var(dim=-1, unbiased=False, keepdim=True)
X_normalized = (X - mean) / torch.sqrt(var + 1e-5)
```

| 变量 | Shape |
|---|---|
| X | `(2, 10, 768)` |
| mean | `(2, 10, 1)` |
| var | `(2, 10, 1)` |
| X_normalized | `(2, 10, 768)` |

`keepdim=True` 使均值、方差与输入正确 Broadcasting。PyTorch 封装：`norm = nn.LayerNorm(768); output = norm(X)`。

## 8.4 LayerNorm 与 BatchNorm

| 对比 | LayerNorm | BatchNorm |
|---|---|---|
| 统计范围 | 单个样本中的特征 | 跨 Batch 样本统计 |
| 依赖其他样本 | 否 | 通常是（训练时） |
| 依赖 Batch Size | 否 | 训练统计量受影响 |
| Transformer | 常见 | 较少 |
| CNN | 可以使用 | 常见 |

## 8.5 Post-Norm 与 Pre-Norm

经典 Post-Norm：$y=\operatorname{LN}(x+F(x))$。现代深层网络也常用 Pre-Norm：$y=x+F(\operatorname{LN}(x))$。

```mermaid
flowchart TD
    A["Post-Norm Input"] --> B["Attention"]
    B --> C["Add"]
    A --> C
    C --> D["LayerNorm"]
    E["Pre-Norm Input"] --> F["LayerNorm"]
    F --> G["Attention"]
    G --> H["Add"]
    E --> H
```

区别是归一化位置，以及残差主路径梯度是否经过 LayerNorm。部分 LLM 使用 RMSNorm 替代 LayerNorm（课件之外的延伸）。

# 9. 完整 Transformer 架构（P63–66）

## 9.1 Transformer Decoder

```mermaid
flowchart TD
    X["Input X"] --> A["Masked Multi-Head Self-Attention"]
    A --> R1["Add & Norm"]
    X --> R1
    R1 --> F["Feed-Forward Network"]
    F --> R2["Add & Norm"]
    R1 --> R2
    R2 --> Y["Block Output"]
```

$$Z=\operatorname{LayerNorm}(X+\operatorname{MaskedMHA}(X))$$
$$Y=\operatorname{LayerNorm}(Z+\operatorname{FFN}(Z))$$

输入、输出 Shape 均为 $(B,T,d_{\text{model}})$，因此可以堆叠多个 Block。

## 9.2 Decoder-only Language Model

```mermaid
flowchart TD
    A["Input Text: I love AI"] --> B["Tokenizer"]
    B --> C["Token IDs"]
    C --> D["Token Embedding"]
    D --> E["Position Representation"]
    E --> F["Transformer Block 1"]
    F --> G["Transformer Block 2 ... N"]
    G --> J["LM Head / Linear"]
    J --> K["Logits"]
    K --> L["Softmax / Sampling"]
    L --> M["Next Token"]
```

示例配置：Batch=2，Sequence=128，Vocabulary=50000，Hidden=768，Heads=12，Head Dim=64，Blocks=12，FFN=3072。

| 组件 | 输出 Shape |
|---|---|
| Token IDs | `(2, 128)` |
| Token Embedding | `(2, 128, 768)` |
| Position Embedding Addition | `(2, 128, 768)` |
| Q/K/V Projection | `(2, 12, 128, 64)` |
| Attention Scores | `(2, 12, 128, 128)` |
| MHA Output | `(2, 128, 768)` |
| FFN Expansion | `(2, 128, 3072)` |
| FFN Projection | `(2, 128, 768)` |
| 12 Blocks 之后 | `(2, 128, 768)` |
| LM Head | `(2, 128, 50000)` |

## 9.3 Attention Softmax 与 LM Head Softmax

| 对比 | Attention Softmax | LM Head Softmax |
|---|---|---|
| 输入 | Attention Scores | Vocabulary Logits |
| 归一化维度 | Key 位置 | Vocabulary |
| 输出 | 关注哪些位置 | 下一个 Token 是什么 |
| 示例 Shape | `(2,12,128,128)` | `(2,128,50000)` |
| 用途 | 内部信息聚合 | 输出概率分布 |

真正映射到词表的是 LM Head：$\operatorname{logits}=HW_{\text{LM}}$，$H\in\mathbb R^{n\times d}$，$W_{\text{LM}}\in\mathbb R^{d\times|\mathcal V|}$，输出 $\mathbb R^{n\times|\mathcal V|}$。训练时 `F.cross_entropy()` 直接接收 Logits，无需先做 Vocabulary Softmax。

## 9.4 Transformer Encoder

```mermaid
flowchart TD
    X["Input X"] --> A["Bidirectional Self-Attention"]
    A --> B["Add & Norm"]
    X --> B
    B --> C["Feed-Forward Network"]
    C --> D["Add & Norm"]
    B --> D
    D --> Y["Contextualized Representations"]
```

简化架构中，Encoder 与 Decoder 的核心区别是是否采用 Causal Mask。Encoder 可以利用左右上下文，例如 `The bank is near the river.` 中 bank 可以访问后面的 river；Causal Decoder 在 bank 的当前位置不能访问后面的 river。Encoder 无需 Causal Mask，但可能需要 Padding Mask。

## 9.5 Transformer Encoder-Decoder

```mermaid
flowchart TD
    A["Source Tokens"] --> B["Embedding + Position"]
    B --> C["Encoder Self-Attention"]
    C --> D["Add & Norm"]
    D --> E["Feed-Forward"]
    E --> F["Add & Norm"]
    F --> H["Encoder Output"]
    I["Target Tokens"] --> J["Embedding + Position"]
    J --> K["Masked Self-Attention"]
    K --> L["Add & Norm"]
    L --> M["Cross-Attention"]
    H -->|Keys and Values| M
    M --> N["Add & Norm"]
    N --> O["Feed-Forward"]
    O --> P["Add & Norm"]
    P --> Q["Linear / Softmax"]
```

$$Q=ZW_Q,\quad K=HW_K,\quad V=HW_V$$

Z 是 Decoder 当前层表示，H 是 Encoder 输出。源序列长度 10、目标序列长度 6 时，$Q\in\mathbb R^{6\times64}$，$K,V\in\mathbb R^{10\times64}$，$QK^T\in\mathbb R^{6\times10}$，输出为 $\mathbb R^{6\times64}$。Cross-Attention Score Matrix 不一定正方形，行由 Query 数决定，列由 Key 数决定。

## 9.6 三种架构比较

| 特性 | Encoder-only | Decoder-only | Encoder-Decoder |
|---|---|---|---|
| 双向 Self-Attention | 是 | 否 | Encoder 中有 |
| Causal Self-Attention | 通常否 | 是 | Decoder 中有 |
| Cross-Attention | 通常无 | 通常无 | 有 |
| 典型模型 | BERT | GPT、LLaMA | T5、BART |
| 主要能力 | 文本理解 | 自回归生成 | 条件序列生成 |
| 常见用途 | Embedding、分类 | Chatbot、Coding Agent | 翻译、摘要 |

结合 Agentic RAG（延伸）：

| 系统组件 | 可能使用的模型架构 |
|---|---|
| Embedding Model | Encoder-only 或 Decoder-based Embedding |
| Reranker | Encoder-based Cross-Encoder 等 |
| Agent Reasoning Model | Decoder-only LLM |
| Query Rewrite | Decoder-only LLM |
| Tool Calling | Decoder-only LLM |

Attention 是模型内部机制；Agent 还需要外部 Tool Registry、Runtime、State Management、Memory 和控制逻辑。

# 10. 从零构建 Mini Transformer（教学延伸）

以下代码复用第 7 节的 MultiHeadAttention。

## 10.1 Transformer Block

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, X):
        # Masked Self-Attention
        attention_output, weights = self.attention(X, causal=True)
        # Residual + LayerNorm
        X = self.norm1(X + attention_output)
        # Feed-Forward Network
        ffn_output = self.ffn(X)
        # Residual + LayerNorm
        X = self.norm2(X + ffn_output)
        return X
```

## 10.2 MiniGPT

```python
class MiniGPT(nn.Module):
    def __init__(self, vocab_size=1000, max_seq_len=128,
                 d_model=128, num_heads=4, num_layers=2, d_ff=512):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids):
        B, T = token_ids.shape
        positions = torch.arange(T, device=token_ids.device)
        X = (self.token_embedding(token_ids)
             + self.position_embedding(positions))
        for block in self.blocks:
            X = block(X)
        logits = self.lm_head(X)
        return logits

model = MiniGPT()
token_ids = torch.randint(0, 1000, (2, 10))
logits = model(token_ids)
print(logits.shape)  # torch.Size([2, 10, 1000])
```

| 可训练参数 | 所属模块 |
|---|---|
| Token Embedding Matrix | 输入层 |
| Position Embedding Matrix | 位置编码 |
| $W_Q,W_K,W_V$（及 bias） | Attention |
| $W_O$（及 bias） | Attention Output |
| $W_1,b_1$ | FFN 第一层 |
| $W_2,b_2$ | FFN 第二层 |
| $\gamma,\beta$ | LayerNorm |
| $W_{\text{LM}},b_{\text{LM}}$ | 输出层 |

Attention Weight 并非独立可训练参数，而是通过训练后的投影权重，根据输入动态计算的中间结果。

## 10.3 如何执行训练？

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
# 仅用于演示训练机制
tokens = torch.randint(0, 1000, (2, 11))
inputs = tokens[:, :-1]
targets = tokens[:, 1:]

optimizer.zero_grad()
logits = model(inputs)
loss = F.cross_entropy(logits.reshape(-1, 1000),
                       targets.reshape(-1))
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
print("Loss:", loss.item())
```

输入目标错位一个位置：

```text
tokens  = [10, 20, 30, 40, 50]
inputs  = [10, 20, 30, 40]
targets = [20, 30, 40, 50]
```

Causal Mask 确保当前位置无法直接访问真实预测目标。此处随机 Token 仅用于演示机制，不是真实自然语言训练语料；代码是教学实现。

## 10.4 Transformer 的反向传播

```mermaid
flowchart TD
    A["Cross-Entropy Loss"] --> B["LM Head"]
    B --> C["Transformer Block N"]
    C --> D["Transformer Block N-1 ... 1"]
    D --> G["Token Embedding"]
    D --> H["Position Embedding"]
```

```mermaid
flowchart TD
    A["Loss Gradient"] --> B["Output Projection WO"]
    B --> C["Attention Output O = AV"]
    C --> D["Attention Matrix A"]
    C --> E["Value V"]
    D --> F["Softmax Backward"]
    F --> G["Attention Scores"]
    G --> H["Query Q"]
    G --> I["Key K"]
    H --> J["WQ"]
    I --> K["WK"]
    E --> L["WV"]
    J --> X["Input Gradient"]
    K --> X
    L --> X
```

假设 $O=AV$，后续误差信号 $G=\partial J/\partial O$，则：

$$\frac{\partial J}{\partial V}=A^TG,\qquad \frac{\partial J}{\partial A}=GV^T$$

经过 Softmax 的 Backward 得到 Score Matrix 梯度。设 $S=QK^T/\sqrt{d_k}$，$G_S=\partial J/\partial S$：

$$\frac{\partial J}{\partial Q}=\frac{G_SK}{\sqrt{d_k}},\qquad \frac{\partial J}{\partial K}=\frac{G_S^TQ}{\sqrt{d_k}}$$

最终继续传播到 $W_Q,W_K,W_V$。整个机制仍建立在 Lecture 3 所学的矩阵乘法、链式法则、Softmax 导数和反向传播之上。

# 11. Transformer 的性能与局限（P67–70）

## 11.1 为什么 Transformer 能取代 RNN？

课件引用机器翻译与文档生成早期实验。WikiSum 文档生成示例（历史实验，不是当前 LLM 排名）：

| 模型 | Test Perplexity（越低越好） | ROUGE-L（越高越好） |
|---|---:|---:|
| Seq2Seq-Attention | 5.04952 | 12.7 |
| Transformer-ED | 2.46645 | 34.2 |
| Transformer-D | 2.22216 | 33.6 |
| Transformer-DMCA, MoE-256 | 1.90325 | 38.8 |

| 对比 | RNN | Transformer |
|---|---|---|
| 信息传递 | 顺序递归 | Attention |
| 训练序列并行 | 受限 | 支持 |
| 长距离信息路径 | $O(n)$ | 全局 Attention 为 $O(1)$ |
| 长距离依赖 | 相对困难 | 更直接 |
| 顺序信息 | 结构自带 | 需要位置机制 |
| 序列交互复杂度 | 线性随长度增长 | 全局 Attention 二次增长 |

## 11.2 Quadratic Complexity（二次复杂度）

$Q,K\in\mathbb R^{n\times d}$，则 $S=QK^T\in\mathbb R^{n\times n}$。全局 Attention 核心计算复杂度 $O(n^2d)$，显式存储单头 Attention Matrix 的空间复杂度 $O(n^2)$。

单头 FP16，每元素 2 Bytes：

| Sequence Length | 元素数量 | 矩阵空间 |
|---:|---:|---:|
| 512 | 262,144 | 0.5 MiB |
| 1024 | 1,048,576 | 2 MiB |
| 4096 | 16,777,216 | 32 MiB |
| 8192 | 67,108,864 | 128 MiB |
| 32768 | 1,073,741,824 | 2 GiB |
| 65536 | 4,294,967,296 | 8 GiB |

这是单个矩阵理论大小，不包括 Batch、其他 Head、参数、梯度、优化器状态与中间激活。在 GPU 上训练时，这些张量可能占用 GPU 显存，而不只是运行内存。

## 11.3 Attention 一定是最大的计算开销吗？

不一定。课件最后指出，随着 Transformer 变大，Attention 之外的计算可能占据更大比例。

| 组件 | 计算复杂度 |
|---|---|
| Q/K/V Linear Projection | $O(nd^2)$ |
| Attention Scores | $O(n^2d)$ |
| Attention Weighted Sum | $O(n^2d)$ |
| Output Projection | $O(nd^2)$ |
| FFN | $O(ndd_{\text{ff}})$ |

经典配置 $d_{\text{ff}}\approx4d$。模型维度很大而序列相对短时，Linear Projection、FFN 可能占据更多计算成本；序列很长时，Attention 二次复杂度愈发突出。

## 11.4 现代 Transformer 优化方向（延伸）

| 技术 | 解决的问题 |
|---|---|
| FlashAttention | 降低显存读写和中间矩阵存储开销 |
| KV Cache | 避免生成时重复计算历史 K/V |
| Multi-Query Attention | 多个 Q Head 共享 K/V |
| Grouped-Query Attention | 多组 Q Head 共享 K/V |
| Sliding Window Attention | 限制局部访问范围 |
| Sparse Attention | 减少需计算的 Token 对 |
| Mixture of Experts | 每个 Token 激活部分 FFN 专家 |
| RoPE | 改进位置表示 |

**FlashAttention 不会把标准全局 Attention 理论计算复杂度从 $O(n^2)$ 降为 $O(n)$**，而是分块计算、优化 GPU 内存访问、避免显式存储完整 Attention Matrix。**KV Cache 不消除 Attention**，它缓存历史 Token 的 K/V，生成下一个 Token 时避免重复投影计算。

# 12. 核心公式速查表

| 模块 | 公式 |
|---|---|
| RNN | $h_t=\sigma(W_hh_{t-1}+W_xx_t+b)$ |
| Seq2Seq | $P(y\mid x)=\prod_t P(y_t\mid y_{<t},x)$ |
| Query | $Q=XW_Q$ |
| Key | $K=XW_K$ |
| Value | $V=XW_V$ |
| Attention Scores | $S=QK^T$ |
| Scaled Scores | $S=QK^T/\sqrt{d_k}$ |
| Attention Weights | $A=\operatorname{softmax}(S+M)$ |
| Attention Output | $O=AV$ |
| Multi-Head | $\operatorname{Concat}(head_1,\ldots,head_H)W_O$ |
| Position Encoding | $\tilde X=X+P$ |
| FFN | $W_2\operatorname{ReLU}(W_1x+b_1)+b_2$ |
| Residual | $y=x+F(x)$ |
| LayerNorm | $\gamma\odot(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta$ |
| LM Head | $\operatorname{logits}=HW_{\text{LM}}$ |
| Cross-Entropy | $J=-\frac1T\sum_t\log P(y_t^*)$ |

# 13. 课后自测与面试问题

| 问题 | 应掌握的回答 |
|---|---|
| RNN 为什么梯度消失？ | 跨时间步 Jacobian 连乘造成梯度衰减 |
| Attention 本质是什么？ | Query-dependent Weighted Sum |
| 为什么需要 Q、K、V？ | 分别投影查询、匹配和信息传递特征 |
| Q、K、V 是模型参数吗？ | 不是，投影矩阵才是参数 |
| 为什么使用 $K^T$？ | 计算所有 Q 与 K 的两两点积 |
| 为什么除以 $\sqrt{d_k}$？ | 控制分数尺度、缓解 Softmax 饱和 |
| Softmax 为什么沿最后一维？ | 每个 Query 对所有 Key 的权重和为 1 |
| 为什么需要 Mask？ | 避免未来信息泄漏 |
| Mask 为什么用负无穷？ | Softmax 后对应权重为 0 |
| 为什么多个 Head？ | 不同投影空间中学习不同交互模式 |
| 为什么需要 FFN？ | 对单个 Token 进行非线性特征变换 |
| 为什么需要位置编码？ | Attention 本身缺少内在顺序表示 |
| Residual 如何缓解梯度消失？ | 建立直接的梯度传播路径 |
| LayerNorm 沿哪个维度？ | 通常沿隐藏特征维度 |
| 为什么可并行训练？ | 无需递归计算时间步隐藏状态 |
| GPT 为什么仍逐 Token 生成？ | 自回归推理依赖此前生成的 Token |
| Cross-Attention 和 Self-Attention 区别？ | Q、K、V 来源不同 |
| Attention 为什么是二次复杂度？ | 序列位置之间两两交互 |

# 14. 建议的学习顺序

结合 Word2Vec、MLP、Jacobian、Backpropagation、RNN，以及 Agent Engineering 和 RAG 学习方向，先实现基础模型，再阅读实际模型源码。

| 阶段 | 实践任务 | 验收标准 |
|---|---|---|
| 1 | 手算 Single-Head Attention | 独立计算 $QK^T$、Softmax、$AV$ |
| 2 | NumPy 实现 Self-Attention | 不依赖 PyTorch Attention API |
| 3 | PyTorch 实现 Multi-Head Attention | 解释每个 reshape、transpose |
| 4 | 添加 Mask、FFN、LayerNorm | 独立构建 Transformer Block |
| 5 | 实现 MiniGPT | 完成 Forward、Loss、Backward |
| 6 | 真实文本训练 | 观察 Loss 下降、Token 生成 |
| 7 | 实现 KV Cache 和 RoPE | 理解现代 LLM 推理机制 |
| 8 | 阅读实际模型源码 | 源码与数学公式一一对应 |

阶段 2–5 最重要。学完这节课，不仅要记住公式：

$$\boxed{\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V}$$

还应能解释每个矩阵从哪里来、Shape 是多少、计算了什么、梯度如何回传、哪些部分属于可训练参数，以及它们在 Transformer Block 的具体位置。这样再学习 GPT、LLaMA、Embedding Model、Reranker、KV Cache 和 LLM 推理引擎会更顺畅。

---

**资料来源**：Stanford CS224N/Ling284, Lecture 5: Attention and Transformers, Diyi Yang, 2026；本次对话的中文精讲。本文按精讲的全部 14 个模块整理，对重复表达做了少量合并，保留核心公式、示例和代码。流程图在 PDF 中重新排版；未进行完整模型训练验证。
