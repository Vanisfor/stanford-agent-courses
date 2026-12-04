---
title: "Stanford CS224N 2026 · Lecture 4 精讲"
subtitle: "Language Models and Recurrent Neural Networks｜语言模型、RNN、BPTT 与 Seq2Seq"
author: "CS224N 学习讲义"
date: "2026年12月"
lang: zh-CN
documentclass: ctexart
classoption:
  - UTF8
  - 11pt
geometry:
  - a4paper
  - margin=24mm
  - headheight=15pt
mainfont: "Noto Serif"
sansfont: "Noto Sans"
monofont: "DejaVu Sans Mono"
CJKmainfont: "Noto Serif CJK SC"
CJKsansfont: "Noto Sans CJK SC"
CJKmonofont: "Noto Sans Mono CJK SC"
colorlinks: true
linkcolor: "155E8A"
urlcolor: "155E8A"
fontsize: 11pt
linestretch: 1.22
header-includes:
  - \usepackage{fancyhdr}
  - \pagestyle{fancy}
  - \fancyhf{}
  - \fancyhead[L]{\small\textcolor{gray}{CS224N · Lecture 4}}
  - \fancyhead[R]{\small\textcolor{gray}{Language Models \& RNNs}}
  - \fancyfoot[C]{\thepage}
  - \usepackage{xcolor}
  - \usepackage{float}
  - \setlength{\parskip}{0.32em}
---

> **课程与范围**：Stanford CS224N/Ling284，Lecture 4: *Language Models and Recurrent Neural Networks*，Diyi Yang。原始课件 59 页。以下以此前逐节精讲内容为基础整理，保留重要定义、示例、公式、代码与扩展说明。交互测验改为静态习题。并非原始课件的逐字翻译。

> **学习目标**：理解自回归语言建模、n-gram 的统计估计与局限；从零推导 RNN 的前向传播与 BPTT；解释梯度消失、梯度爆炸及梯度裁剪；掌握 Seq2Seq Encoder–Decoder 与条件语言模型之间的联系。

\newpage

# 整节课的知识框架

```text
Language Modeling：给定上下文，预测下一个词的概率分布
    |
    +-- n-gram Language Model：使用词组频次估计概率
    |       +-- 稀疏性、平滑、回退、存储成本
    |
    +-- Neural Language Model：Embedding + 神经网络
            +-- 固定窗口限制
            +-- Recurrent Neural Network (RNN)
                    +-- Hidden State / 参数共享
                    +-- Cross-Entropy / Teacher Forcing
                    +-- BPTT / Truncated BPTT
                    +-- Vanishing & Exploding Gradients
                            +-- Gradient Clipping / LSTM / Attention
                    +-- Conditional LM / Seq2Seq Machine Translation
                            +-- Encoder -> Context -> Decoder
                            +-- 信息瓶颈 (Bottleneck)
```

理解课件最好的顺序是：**任务是什么 $\rightarrow$ 传统统计方法如何完成任务 $\rightarrow$ 神经网络如何改进 $\rightarrow$ RNN 如何处理序列 $\rightarrow$ 如何训练 RNN $\rightarrow$ 为什么长序列困难 $\rightarrow$ 如何用 RNN 做翻译**。

# 一、Language Modeling：语言模型到底是什么？

*对应原始 PDF 第 3–8 页。*

## 1.1 语言模型首先是一个概率预测器

课件的入门例句：

> The students opened their ______

可能的下一个词是 `books`、`laptops`、`exams` 或 `minds`。语言模型（Language Model, LM）的直接输出并不是某一个确定词，而是**在整个词汇表上的概率分布**。

以下为**说明性示例**，并非课件模型运行结果：

| 候选下一个词 | 概率 |
|:--|--:|
| books | 0.45 |
| laptops | 0.30 |
| exams | 0.20 |
| minds | 0.05 |

用数学形式写为：

$$
\boxed{P(x^{(t+1)}\mid x^{(1)},x^{(2)},\ldots,x^{(t)})}
$$

符号含义：

| 符号 | 含义 |
|:--|:--|
| $x^{(1)}$ | 序列中第一个词 |
| $x^{(t)}$ | 第 $t$ 个词 |
| $x^{(t+1)}$ | 需要预测的下一个词 |
| $V$ | 词汇表（Vocabulary） |
| $P(\cdot)$ | 对词汇表中所有候选词的概率分布 |

假设词汇表有 50,000 个词，模型会输出 50,000 维概率向量，所有分量求和为 1。**产生概率分布**与**从分布中选词**是两个不同环节：前者是模型预测，后者属于解码或采样策略。

## 1.2 为什么预测下一个词能够学习语言？

课件第 8 页给出不同能力的示例：

- `Stanford University is located in ______, California.`：需要事实知识。
- `I put ___ fork down on the table.`：需要语法信息。
- `The woman walked across the street, checking for traffic over ___ shoulder.`：涉及指代关系。
- `The movie was ___.`：结合前面的评论信息推断情感。
- `1, 1, 2, 3, 5, 8, 13, 21, ___`：识别数字规律。

因此，Next-Word Prediction 看似简单，但想持续预测正确，模型必须从大量文本中学习**词汇、句法、语义、上下文关系与部分世界知识**。这也是它能够成为现代生成式语言模型基础任务的重要原因。

需要区分：一个模型能预测合理的后续文本，不等于其输出的所有事实与推理过程必然正确。

## 1.3 整个句子的概率：概率链式法则

对于句子 $x^{(1)},\ldots,x^{(T)}$，任何联合概率都可以使用链式法则分解：

$$
\boxed{P(x^{(1)},\ldots,x^{(T)})
=\prod_{t=1}^{T}P(x^{(t)}\mid x^{(1)},\ldots,x^{(t-1)})}
$$

$t=1$ 时条件为空，也可以使用起始标记 `<bos>` 作为上下文。

考虑句子 `I love deep learning`，假设模型赋予概率：

$$
\begin{aligned}
P(I) &= 0.1\\
P(love\mid I) &= 0.3\\
P(deep\mid I,love) &= 0.5\\
P(learning\mid I,love,deep) &= 0.8
\end{aligned}
$$

则整个序列的概率为：

$$
P(\text{I love deep learning})=0.1\times0.3\times0.5\times0.8
=\boxed{0.012}
$$

这就是**自回归语言建模（Autoregressive Language Modeling）**的概率基础：每一步预测一个新词；自由生成时，把已经生成的内容加入下一步的条件上下文。

# 二、n-gram：神经网络之前的语言模型

*对应原始 PDF 第 9–18 页。*

## 2.1 n-gram 是连续的 $n$ 个词

句子 `the students opened their books` 的例子：

| n-gram | 连续词的数量 | 示例 |
|:--|--:|:--|
| Unigram | 1 | `students` |
| Bigram | 2 | `students opened` |
| Trigram | 3 | `students opened their` |
| 4-gram | 4 | `students opened their books` |

核心想法：**统计语料库中不同词组的出现频率，估计下一个词出现的概率。**

## 2.2 Markov Assumption：只看最近 $n-1$ 个词

理想情况下：

$$
P(x^{(t+1)}\mid x^{(1)},\ldots,x^{(t)})
$$

但是完整历史可能很长。n-gram 模型采用马尔可夫近似：

$$
\boxed{P(x^{(t+1)}\mid x^{(1)},\ldots,x^{(t)})
\approx P(x^{(t+1)}\mid x^{(t-n+2)},\ldots,x^{(t)})}
$$

**为什么窗口起点是 $t-n+2$？** 当前要预测的位置是 $t+1$；4-gram 的历史上下文需要 $n-1$ 个词，所以从目标位置向前数：

$$
(t+1)-(n-1)=t-n+2.
$$

例如 `as the proctor started the clock, the students opened their ____`，使用 4-gram 时，只保留 `students opened their` 三个词，其余更早的上下文被丢弃。这样统计容易，却无法直接利用远距离的 `proctor` 等信息。

## 2.3 用频数计算条件概率

由条件概率定义：

$$
P(A\mid B)=\frac{P(A,B)}{P(B)}.
$$

用语料库统计频数近似：

$$
\boxed{P(w\mid h)\approx \frac{\operatorname{count}(h,w)}{\operatorname{count}(h)}}
$$

课件第 11 页示例：

| 词组 | 出现次数 |
|:--|--:|
| `students opened their` | 1000 |
| `students opened their books` | 400 |
| `students opened their exams` | 100 |

因此：

$$
P(books\mid students\ opened\ their)=\frac{400}{1000}=\boxed{0.4}
$$

$$
P(exams\mid students\ opened\ their)=\frac{100}{1000}=\boxed{0.1}
$$

这说明 n-gram 本质上是一种**基于离散词组频次的统计模型**。

## 2.4 Data Sparsity：为什么会有零概率？

如果某个 n-gram 从未在语料里出现：

$$
\operatorname{count}(h,w)=0\quad\Longrightarrow\quad P(w\mid h)=0.
$$

即使这种词组语义合理，模型也可能给予零概率，这就是**数据稀疏（Sparsity）**。

一个简单的缓解方法是 Add-$\delta$ Smoothing：

$$
\boxed{P_\delta(w\mid h)=\frac{\operatorname{count}(h,w)+\delta}
{\operatorname{count}(h)+\delta|V|}}
$$

这里 $\delta>0$，$|V|$ 为词汇表大小。由于给每个候选词都增加了 $\delta$，分母必须增加 $\delta|V|$，才能保证概率仍然归一化。

另一个办法是 **Backoff（回退）**：较长上下文的频数不足时，退回到较短上下文。例如从 `students opened their` 回退到 `opened their`。

## 2.5 Storage：为什么提高 $n$ 会造成存储负担？

当词汇表大小为 $|V|$ 时，理论上可能有 $|V|^n$ 种 n-gram。实际统计模型只需保存观察到的组合，但随着 $n$ 或语料规模增长，保存的计数仍会不断增加。

这就形成矛盾：

- $n$ 变大：能利用更长上下文，但词组变得更加稀疏；
- $n$ 变小：统计更稳定，但丢失长期依赖；
- $n$ 或语料变大：需要保存的频次信息通常增加。

课件第 18 页展示的 n-gram 生成结果局部语法看起来合理，但整段文本缺少一致、连续的语义。这促使我们转向神经语言模型。

# 三、固定窗口神经语言模型（Fixed-Window Neural LM）

*对应原始 PDF 第 19–22 页。*

## 3.1 从 One-Hot 到 Word Embedding

传统 n-gram 对 `students opened their books` 与 `pupils opened their books` 不会天然共享统计信息；而神经网络通过词向量学到语义相似性，能够在一定程度上把已学到的模式泛化到未完整观察过的词组。

词向量映射公式：

$$
\boxed{e^{(t)}=Ex^{(t)}}
$$

其中：

- $x^{(t)}\in\mathbb R^{|V|\times1}$ 是 One-Hot 表示；
- $E\in\mathbb R^{d\times|V|}$ 是 Embedding 权重矩阵；
- $e^{(t)}\in\mathbb R^{d\times1}$ 是低维稠密向量。

这不意味着神经网络不再需要足够的训练数据，而是说**模型不必为每个具体 n-gram 单独存储一个预测概率**。

## 3.2 前向传播：拼接 $\rightarrow$ 隐藏层 $\rightarrow$ Softmax

设固定窗口包含四个词：`the students opened their`。首先拼接各词的 Embedding：

$$
e=[e^{(1)};e^{(2)};e^{(3)};e^{(4)}].
$$

隐藏层计算：

$$
\boxed{h=f(We+b_1)}
$$

输出层：

$$
\boxed{\hat y=\operatorname{softmax}(Uh+b_2)}
$$

**Concatenation（拼接）不是相加**。例如四个 128 维的词向量拼接后，得到一个 512 维向量。

假设词向量维度 $d=128$、隐藏层维度 $d_h=256$、词汇表大小 $|V|=10000$：

| 张量或参数 | Shape | 作用 |
|:--|:--|:--|
| 单个词向量 $e^{(t)}$ | $(128,1)$ | 表达一个词 |
| 拼接向量 $e$ | $(512,1)$ | 表达窗口内四个词 |
| $W$ | $(256,512)$ | 输入层到隐藏层 |
| $b_1$ | $(256,1)$ | 隐藏层偏置 |
| $h$ | $(256,1)$ | 隐藏层表示 |
| $U$ | $(10000,256)$ | 隐藏层到词汇表 |
| $\hat y$ | $(10000,1)$ | 下一词概率分布 |

## 3.3 固定窗口的根本限制

窗口长度为 4 时，模型只能看最近 4 个词；若窗口扩大到 100，输入维度变为 $100d$，$W$ 也随之增大。

并且，不同窗口位置的词分别乘以 $W$ 中不同列块，缺少跨位置的参数共享。因而需要新架构：**可处理可变长度输入，并且序列长度增大时不必增大参数矩阵。**

# 四、Recurrent Neural Network：用隐藏状态保存序列信息

*对应原始 PDF 第 23–25 页。*

## 4.1 RNN 相比前馈网络多了什么？

普通前馈网络：

$$h=f(Wx+b).$$

RNN 在当前输入之外引入上一个时间步的隐藏状态 $h^{(t-1)}$，课件核心公式：

$$
\boxed{h^{(t)}=f\left(W_hh^{(t-1)}+W_ee^{(t)}+b_h\right)}
$$

| 符号 | 含义 |
|:--|:--|
| $h^{(t)}$ | 当前 Hidden State |
| $h^{(t-1)}$ | 上一步 Hidden State |
| $e^{(t)}$ | 当前词的 Embedding |
| $W_h$ | Hidden-to-Hidden 权重 |
| $W_e$ | Embedding-to-Hidden 权重 |
| $b_h$ | 隐藏层偏置 |
| $f$ | 非线性激活函数，如 tanh |

这里最关键的是 $W_hh^{(t-1)}$：**前一个时间步的计算结果可以影响当前时间步**。

## 4.2 展开图并不是多个不同网络

对于 `the students opened their`：

```text
              ŷ1              ŷ2              ŷ3              ŷ4
              ↑               ↑               ↑               ↑
h0 --[RNN]--> h1 --[RNN]----> h2 --[RNN]----> h3 --[RNN]----> h4
      ↑               ↑               ↑               ↑
     the           students          opened          their
```

上图中的四个 `[RNN]` **共享同一组 $W_h,W_e$ 等参数**。模型不是创建了四个独立的神经网络，而是同一个单元在时间维度上重复使用。

第 1 步：

$$h^{(1)}=f(W_hh^{(0)}+W_ee^{(1)}+b_h).$$

通常把初始隐藏状态 $h^{(0)}$ 初始化为全零。

第 2 步：

$$h^{(2)}=f(W_hh^{(1)}+W_ee^{(2)}+b_h).$$

现在的 $h^{(2)}$ 不只是 `students` 的表示，还间接包含之前处理 `the` 的信息。

第 3、4 步依次计算：

$$
\begin{aligned}
h^{(3)}&=f(W_hh^{(2)}+W_ee^{(3)}+b_h),\\
h^{(4)}&=f(W_hh^{(3)}+W_ee^{(4)}+b_h).
\end{aligned}
$$

最终用 $h^{(4)}$ 预测 `their` 后面的词：

$$
\boxed{\hat y^{(4)}=\operatorname{softmax}(Uh^{(4)}+b_o)}
$$

## 4.3 Logits 与 Softmax 的区别

首先计算词汇表 Logits：

$$z_o^{(t)}=Uh^{(t)}+b_o.$$

再用 Softmax：

$$
\hat y_i^{(t)}=\frac{\exp(z_{o,i}^{(t)})}{\sum_{j=1}^{|V|}\exp(z_{o,j}^{(t)})}.
$$

例如 Logits 是 $[2,1,0]$，那么 Softmax 约为 $[0.665,0.245,0.090]$。

**Hidden State 不是概率分布**。$h^{(t)}$ 是内部连续特征表示；经过输出投影和 Softmax 才能转换为下一个词的概率。

## 4.4 RNN 权重矩阵的 Shape

取 $d=128$、$d_h=256$、$|V|=10000$：

| 参数 | Shape |
|:--|:--|
| $x^{(t)}$ | $(10000,1)$ |
| $E$ | $(128,10000)$ |
| $e^{(t)}$ | $(128,1)$ |
| $h^{(t-1)}$ | $(256,1)$ |
| $W_h$ | $(256,256)$ |
| $W_e$ | $(256,128)$ |
| $b_h$ | $(256,1)$ |
| $U$ | $(10000,256)$ |
| $\hat y^{(t)}$ | $(10000,1)$ |

维度检查：

$$
\underbrace{W_hh^{(t-1)}}_{(256,1)}
+\underbrace{W_ee^{(t)}}_{(256,1)}
+\underbrace{b_h}_{(256,1)}.
$$

因为三个向量 Shape 相同，可以直接相加。

## 4.5 RNN 的优势和不足

**优势**：能处理不同长度的输入；理论上能够通过隐藏状态利用更早的信息；不会因输入序列变长而增加参数数量；不同时间步共享参数。

**不足**：时间步之间存在递归依赖，因此顺序计算较慢；很难实际学习很远距离的依赖关系，稍后用梯度推导说明原因。

要注意：参数量不随序列长度增长，**不代表时间或激活内存成本不增长**。

# 五、RNN Language Model 的训练

*对应原始 PDF 第 26–32 页。*

## 5.1 每个位置都预测下一个词

以课件例句 `the students opened their exams` 为例：

| 当前输入 | 正确下一个词 |
|:--|:--|
| the | students |
| students | opened |
| opened | their |
| their | exams |

训练不是只监督最后一个位置，而是对所有有效预测位置计算 Loss。

## 5.2 Cross-Entropy Loss 为什么变成 $-\log p$？

对于时间步 $t$：

$$
J^{(t)}(\theta)=-\sum_{w\in V}y_w^{(t)}\log\hat y_w^{(t)}.
$$

其中 $y^{(t)}$ 为正确下一个词的 One-Hot 标签。

例如正确标签 $y=[0,1,0]$，模型预测 $\hat y=[0.2,0.7,0.1]$：

$$
\begin{aligned}
J&=-(0\log0.2+1\log0.7+0\log0.1)\\
&=-\log0.7\approx0.357.
\end{aligned}
$$

因为 One-Hot 只有正确词对应的元素为 1：

$$
\boxed{J^{(t)}=-\log\hat y^{(t)}_{x^{(t+1)}}}
$$

平均到整个序列：

$$
\boxed{J(\theta)=-\frac{1}{T}\sum_{t=1}^{T}\log P_\theta(x^{(t+1)}\mid x^{(1:t)})}
$$

这里的 $T$ 表示实际参与预测的时间步数。模型对**正确词分配的概率越高**，该位置的 Cross-Entropy 越小。

## 5.3 Teacher Forcing 与生成时的区别

Teacher Forcing：训练时，下一时间步输入**语料中的真实词**，不使用上一时间步模型的错误预测。

例如 `the` 后真实词为 `students`。即使模型预测 `teacher`，训练中的下一输入仍然是 `students`。

| 场景 | 下一时间步输入 |
|:--|:--|
| 训练（Teacher Forcing） | 数据集中真实的词 |
| 自回归生成（Rollout） | 模型刚生成的词 |

自由生成通常重复执行：计算分布 $\rightarrow$ 选择/采样词 $\rightarrow$ 将该词作为下一次输入 $\rightarrow$ 直到结束符。

## 5.4 为什么不用整个语料一次训练？

如果对整个大语料一次性建立计算图并计算梯度，内存、显存与时间开销通常很大。实际训练会使用句子、文档或其他分块，组成小 Batch，并进行随机梯度优化。

基础 PyTorch 训练模式：

```python
optimizer.zero_grad()
logits = model(inputs)
loss = F.cross_entropy(logits, targets)
loss.backward()
optimizer.step()
```

其中最需要深入理解的是：**`loss.backward()` 如何给在多个时间步反复使用的 $W_h$ 求导？**

# 六、BPTT：通过时间反向传播

*对应原始 PDF 第 33–35 页。*

## 6.1 反向传播为什么要跨时间？

普通网络的计算路径是 $x\rightarrow h\rightarrow y\rightarrow J$。RNN 则为：

$$
h^{(1)}\rightarrow h^{(2)}\rightarrow h^{(3)}\rightarrow h^{(4)}\rightarrow J^{(4)}.
$$

最后一步产生的误差可能与前面所有隐藏状态有关。Backward 必须沿展开后的时间计算图，从后往前传递梯度，即 **Backpropagation Through Time (BPTT)**。

## 6.2 同一参数在多处使用：梯度为什么需要求和？

课件的关键结论：

$$
\boxed{\frac{\partial J^{(t)}}{\partial W_h}
=\sum_{i=1}^{t}\frac{\partial J^{(t)}}{\partial W_h\big\vert_{(i)}}}
$$

这里 $W_h\vert_{(i)}$ 是共享参数在第 $i$ 步计算中的那一次使用；**并不是 $t$ 个不同的 $W_h$**。

简单类比：

$$J=(wx)^2+(wy)^2,$$

那么同一个 $w$ 的导数为：

$$\frac{\partial J}{\partial w}=2wx^2+2wy^2.$$

多个计算分支都对参数的最终梯度产生贡献，必须相加。

## 6.3 完整推导：从输出层一直回到 $W_h$

为了简化记号，下文用下标 $t$ 代替上标 $(t)$。

**Forward：**

$$
\begin{aligned}
a_t&=W_hh_{t-1}+W_ee_t+b_h,\\
h_t&=\tanh(a_t),\\
z_t&=Uh_t+b_o,\\
p_t&=\operatorname{softmax}(z_t),\\
J&=\sum_tJ_t.
\end{aligned}
$$

这里先把 $J$ 定义为时间步损失之和。若需要平均损失，最终除以有效时间步数即可。

**步骤 1：Softmax + Cross-Entropy 对 Logits 的梯度**

$$
\boxed{\frac{\partial J_t}{\partial z_t}=p_t-y_t}
$$

这和多分类神经网络中的标准结果完全相同。

**步骤 2：从输出层传到 Hidden State**

$$
\left.\frac{\partial J_t}{\partial h_t}\right|_{\text{直接输出}}
=U^{\top}(p_t-y_t).
$$

但 $h_t$ 还会影响未来的 $h_{t+1}$，因此计算**总损失**的梯度时，不能只算当前输出层。

**步骤 3：定义隐藏层的 Error Signal**

令：

$$\delta_t=\frac{\partial J}{\partial a_t}.$$

由链式法则：

$$
\boxed{\delta_t=
\left[U^{\top}(p_t-y_t)+W_h^{\top}\delta_{t+1}\right]
\odot(1-h_t^2)}
$$

其中 $\odot$ 表示逐元素相乘。公式中的三项分别是：

1. $U^{\top}(p_t-y_t)$：来自**当前时间步输出**的梯度。
2. $W_h^{\top}\delta_{t+1}$：来自**未来时间步递归路径**的梯度。
3. $1-h_t^2$：tanh 的导数，因为 $\tanh'(a_t)=1-\tanh^2(a_t)$。

终点令 $\delta_{T+1}=0$，按 $T,T-1,\ldots,1$ 递推。

**步骤 4：计算共享参数 $W_h$ 的梯度**

由于 $a_t=W_hh_{t-1}+W_ee_t+b_h$：

$$
\boxed{\frac{\partial J}{\partial W_h}=\sum_{t=1}^{T}\delta_t h_{t-1}^{\top}}
$$

检查维度：

$$
\underbrace{\delta_t}_{(d_h,1)}
\underbrace{h_{t-1}^{\top}}_{(1,d_h)}
\in\mathbb R^{d_h\times d_h},
$$

正好与 $W_h$ 一样。

其他参数同理：

$$
\begin{aligned}
\frac{\partial J}{\partial W_e}&=\sum_t\delta_t e_t^{\top},\\
\frac{\partial J}{\partial b_h}&=\sum_t\delta_t,\\
\frac{\partial J}{\partial U}&=\sum_t(p_t-y_t)h_t^{\top}.
\end{aligned}
$$

如果只记住一件事，应是：**RNN 的隐藏状态同时接收来自当前输出层和未来时间步的误差；共享权重的梯度是各时间步贡献之和。**

## 6.4 Truncated BPTT：截断反传跨度

为了训练效率，可只向后追溯固定数量的时间步（课件示例约 20 步，而不是一个硬性标准）。

需要注意：**截断 BPTT 限制的是梯度传播跨度，不必然代表前向隐藏状态也必须在此清零**。如果分块之间继续传递并适当 `detach` Hidden State，模型仍可在前向过程中承接历史信息。

# 七、梯度消失与梯度爆炸

*对应原始 PDF 第 40–50 页。*

## 7.1 为什么长时间链容易让梯度变得极小或极大？

假设时间链为：

$$h_1\rightarrow h_2\rightarrow h_3\rightarrow h_4\rightarrow J_4.$$

若对 $h_1$ 求导，需要将多个局部 Jacobian 连乘。采用**列向量梯度**约定：

$$
\boxed{
\frac{\partial J_4}{\partial h_1}
=\left(\frac{\partial h_2}{\partial h_1}\right)^{\top}
\left(\frac{\partial h_3}{\partial h_2}\right)^{\top}
\left(\frac{\partial h_4}{\partial h_3}\right)^{\top}
\frac{\partial J_4}{\partial h_4}}
$$

RNN 的局部 Jacobian：

$$
\boxed{\frac{\partial h_t}{\partial h_{t-1}}=D_tW_h}
$$

其中：

$$D_t=\operatorname{diag}(1-h_t^2).$$

因此长距离反向传播涉及许多个 $D_tW_h$ 的连乘；若多数变换在相关方向上持续收缩，出现 Vanishing Gradient；若持续放大，就可能出现 Exploding Gradient。

## 7.2 标量直觉例子

把每步的局部梯度缩放近似看成一个标量 $a$（用于直觉理解，实际网络是矩阵）：

$$g_{\text{early}}\approx a^Tg_{\text{late}}.$$

若每步缩小到一半，20 步之后：

$$0.5^{20}\approx 9.54\times10^{-7}.$$

若每步放大 1.5 倍，20 步之后：

$$1.5^{20}\approx3325.$$

这解释了为什么时间跨度增加时，梯度可能迅速衰减或者迅速变大。

## 7.3 梯度消失导致长期依赖学习困难

课件第 47 页的句子：

> When she tried to print her **tickets**, she found that the printer was out of toner. ... After installing the toner into the printer, she finally printed her ______.

最后要预测 `tickets`，但这个信息出现在较早的时间步。

如果远处梯度传回来已经很小，模型就无法有效利用这个训练例子来学习较早的 `tickets` 对后来预测的作用。这是 RNN 的 Long-Range Dependency 问题。

## 7.4 梯度爆炸为什么会让训练不稳定？

SGD 更新公式：

$$
\boxed{\theta_{\mathrm{new}}=\theta_{\mathrm{old}}-\alpha\nabla_\theta J}
$$

$\alpha$ 是学习率；当 $\nabla_\theta J$ 极大时，参数更新步长可能失控，导致损失剧烈波动，甚至出现 `Inf` 或 `NaN`。

## 7.5 Gradient Clipping：对梯度范数做限制

设梯度整体向量为 $g$，阈值为 $\tau$：

$$
\boxed{g_{\mathrm{clipped}}=g\cdot\min\left(1,\frac{\tau}{\lVert g\rVert_2}\right)}
$$

对非零梯度而言，若范数不超过阈值就保持原样，否则等比例缩小。

例子：

$$g=[30,40],\quad \lVert g\rVert_2=50.$$

阈值 $\tau=5$：

$$g_{\mathrm{clipped}}=[30,40]\times\frac5{50}=\boxed{[3,4]}.$$

大小缩小，但方向保持一致。

PyTorch 使用方法：

```python
loss.backward()

torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0
)

optimizer.step()
```

**梯度裁剪主要处理梯度爆炸，不能直接从根本上解决梯度消失。**

## 7.6 如何改善梯度消失？

课件第 50 页指向两个方向：

1. **LSTM**：引入独立的记忆状态与门控机制，允许信息通过更适合长距离传递的路径更新。
2. **Attention、Residual Connections** 等：建立更直接的信息或梯度传递路径。

作为背景扩展，LSTM 的 Cell State 可写为：

$$
\boxed{c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t}
$$

$f_t$ 为遗忘门，$i_t$ 为输入门，$\tilde c_t$ 为候选记忆。这部分是对课件提及 LSTM 的延伸，不是原始 Lecture 4 对 LSTM 的完整推导。

# 八、Perplexity：如何评价语言模型？

*对应原始 PDF 第 39 页（页脚标记 41）。*

课件提出 Language Modeling 的标准指标 Perplexity（困惑度，PPL）：

$$
\boxed{\operatorname{PPL}=
\left(\prod_{t=1}^{T}\frac{1}{P(x^{(t)}\mid x^{(<t)})}\right)^{1/T}}
$$

取自然对数：

$$
\log\operatorname{PPL}=-\frac1T\sum_{t=1}^{T}\log P(x^{(t)}\mid x^{(<t)}).
$$

右边正是平均 Cross-Entropy Loss $J$，因此：

$$\boxed{\operatorname{PPL}=e^J}.$$

例如每个位置模型都给正确词 $0.1$ 的概率，则：

$$J=-\log0.1=\log10,\qquad\operatorname{PPL}=10.$$

它可以被直观理解为约 10 个等概率候选的预测不确定性，但不意味着模型每步实际上只有 10 个词可选。

| 平均 Cross-Entropy | PPL |
|--:|--:|
| 1 | 2.72 |
| 2 | 7.39 |
| 3 | 20.09 |
| 4 | 54.60 |

同一评估集、相同 Tokenizer 和预测单位下，**PPL 越低通常越好**。不同 Tokenizer、不同测试数据的困惑度不应直接横向比较。

# 九、Neural Machine Translation 与 Seq2Seq

*对应原始 PDF 第 51–58 页。*

## 9.1 从普通 LM 到 Conditional LM

普通语言模型预测：

$$P(y_t\mid y_1,\ldots,y_{t-1}).$$

翻译则需要以源语言句子 $x$ 为额外条件：

$$\boxed{P(y\mid x)}.$$

利用链式法则：

$$
\boxed{P(y\mid x)=\prod_{t=1}^{T}P(y_t\mid y_1,\ldots,y_{t-1},x)}
$$

这解释了为什么 Seq2Seq Machine Translation 可以看作 **Conditional Language Model**：Decoder 仍是一步步预测目标词，但预测同时依赖源句子。

## 9.2 Encoder $\rightarrow$ Context $\rightarrow$ Decoder

经典 RNN Seq2Seq 架构：

```text
    Source Sentence x
           |
           v
       Encoder RNN
     h1 -> h2 -> ... -> hTx
                      |
                      v
                 Context c
               (final state)
                      |
                      v
                Decoder RNN
          <START> -> y1 -> y2 -> ... -> <END>
                      |
                      v
                Target Sentence y
```

Encoder 逐步处理源句子，并将最终隐藏状态作为源句子的编码表示；基础架构使用这个表示初始化 Decoder 的隐藏状态。Decoder 根据已生成的词和初始编码，连续生成目标句子。

## 9.3 训练与推理的两种输入方式

课件中的例子从法语 `il m' a entarté` 翻译到英语 `he hit me with a pie`。

在训练中使用 Teacher Forcing：

- Decoder 输入：`<START> he hit me with a pie`
- 对应目标：`he hit me with a pie <END>`

推理时使用生成结果作为下一输入：

| 步数 | 输入 | 输出 |
|--:|:--|:--|
| 1 | `<START>` | he |
| 2 | he | hit |
| 3 | hit | me |
| 4 | me | with |
| 5 | with | a |
| 6 | a | pie |
| 7 | pie | `<END>` |

课件中的示意图还展示了基于 `argmax` 的词选择；实际生成也可以使用其他解码策略。

## 9.4 为什么叫 End-to-End Learning？

模型的整体计算：

$$
x\xrightarrow{\text{Encoder}}c\xrightarrow{\text{Decoder}}\hat y
\xrightarrow{\text{Cross-Entropy}}J.
$$

反向传播：

$$
\boxed{J\rightarrow\text{Decoder}\rightarrow\text{Context}\rightarrow\text{Encoder}}
$$

目标语言预测的误差能够传回 Encoder。因此 Encoder 不必先用人工设计的任务单独训练，而可以直接学习对翻译目标有用的输入表示。

## 9.5 Bottleneck Problem（信息瓶颈）

基础 RNN Encoder–Decoder 通常将整句源语言压缩到一个**固定长度的 Context Vector**。若隐藏状态是 256 维，那么无论原句长短，传给 Decoder 的初始信息载体都是固定维数。

这可能导致长句子的细节、顺序和长距离关系被压缩甚至丢失，形成 Information Bottleneck。它也构成 Attention 机制的重要动机：让 Decoder 能够动态读取源序列各个位置的信息，而不只是依赖 Encoder 的最后一个隐藏状态。

# 十、PyTorch：手写一个 Tiny RNN Language Model

下面保留精讲中的完整教学代码，使用最小语料说明 **Token ID $\rightarrow$ Embedding $\rightarrow$ RNN $\rightarrow$ Logits $\rightarrow$ Loss $\rightarrow$ BPTT $\rightarrow$ Gradient Clipping $\rightarrow$ Update**。代码展示一次参数更新，不代表训练完成。

```python
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(42)

# 1. 词汇表
words = [
    "<bos>", "the", "students",
    "opened", "their", "books", "<eos>"
]
vocab = {word: i for i, word in enumerate(words)}
vocab_size = len(vocab)


class TinyRNNLM(nn.Module):
    def __init__(self, vocab_size, embed_dim=8, hidden_dim=16):
        super().__init__()

        self.embed = nn.Embedding(vocab_size, embed_dim)

        # W_e: Embedding -> Hidden State
        self.input_to_hidden = nn.Linear(
            embed_dim, hidden_dim
        )

        # W_h: Previous Hidden State -> Current Hidden State
        self.hidden_to_hidden = nn.Linear(
            hidden_dim, hidden_dim, bias=False
        )

        # U: Hidden State -> Vocabulary Logits
        self.hidden_to_vocab = nn.Linear(
            hidden_dim, vocab_size
        )

    def forward(self, token_ids):
        B, T = token_ids.shape
        embeddings = self.embed(token_ids)  # [B, T, embed_dim]

        h = embeddings.new_zeros(
            B, self.hidden_to_hidden.in_features
        )

        logits = []
        for t in range(T):
            e_t = embeddings[:, t, :]

            h = torch.tanh(
                self.input_to_hidden(e_t)
                + self.hidden_to_hidden(h)
            )

            z_t = self.hidden_to_vocab(h)
            logits.append(z_t)

        return torch.stack(logits, dim=1)


def main():
    model = TinyRNNLM(vocab_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    sentence = [
        "<bos>", "the", "students", "opened",
        "their", "books", "<eos>"
    ]
    ids = torch.tensor([[vocab[w] for w in sentence]])

    inputs = ids[:, :-1]
    targets = ids[:, 1:]

    logits = model(inputs)

    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1)
    )

    optimizer.zero_grad()
    loss.backward()

    nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0
    )
    optimizer.step()

    print("inputs:", inputs.shape)
    print("targets:", targets.shape)
    print("logits:", logits.shape)
    print("loss:", loss.item())


if __name__ == "__main__":
    main()
```

对应的维度为：

```text
inputs:  torch.Size([1, 6])
targets: torch.Size([1, 6])
logits:  torch.Size([1, 6, 7])
```

含义：1 条训练序列、6 个输入位置、每个位置对 7 个词输出 Logits。对 `logits.reshape(-1, vocab_size)` 做 Cross-Entropy，是把 batch 与时间两个维度压平成“所有有效预测位置”。

最重要的前向循环：

```python
for t in range(T):
    e_t = embeddings[:, t, :]
    h = torch.tanh(
        self.input_to_hidden(e_t)
        + self.hidden_to_hidden(h)
    )
```

`h` 在循环中被反复更新，而 `self.hidden_to_hidden` 始终是同一个权重模块。调用 `loss.backward()` 后，Autograd 会对跨时间计算路径反向求导，并累积各次使用共享参数产生的梯度。

# 十一、RNN 与 Decoder-only Transformer 的联系

*本节是对原始 Lecture 4 的学习延伸，不是课件对 Transformer 的完整讲解。*

二者都能执行：

$$
\boxed{P(x_t\mid x_1,\ldots,x_{t-1})}
$$

| 对比 | RNN | Decoder-only Transformer |
|:--|:--|:--|
| 上下文机制 | 递归更新 Hidden State | 使用 Causal Self-Attention |
| 历史信息 | 通过 Hidden State 压缩与传递 | 在上下文位置之间建立注意力关系 |
| 训练并行性 | 时间步通常顺序计算 | 可以并行计算不同序列位置 |
| 长距离关系 | Vanilla RNN 易遇梯度消失 | 路径更直接，但仍受上下文窗口等限制 |
| 自回归生成 | 支持 | 支持 |

学习 RNN 的价值是理解序列状态、参数共享、长期依赖、反向传播，以及 Attention/Transformer 为什么会成为重要的发展方向。

# 十二、必须掌握的八个公式

| 概念 | 核心公式 |
|:--|:--|
| 下一词预测 | $P(x_{t+1}\mid x_{\le t})$ |
| 序列联合概率 | $P(x_{1:T})=\prod_tP(x_t\mid x_{<t})$ |
| n-gram 概率 | $P(w\mid h)\approx C(h,w)/C(h)$ |
| RNN Hidden State | $h_t=f(W_hh_{t-1}+W_ee_t+b)$ |
| RNN 输出分布 | $\hat y_t=\operatorname{softmax}(Uh_t+b_o)$ |
| Cross-Entropy | $J_t=-\log P(x_{t+1}\mid x_{\le t})$ |
| BPTT 共享权重梯度 | $\partial J/\partial W_h=\sum_t\delta_th_{t-1}^{\top}$ |
| 困惑度 | $\operatorname{PPL}=e^J$ |

# 十三、复习题（含参考答案）

**题 1：**为什么 RNN 能处理可变长度输入，而不需要增大参数矩阵？

**答案：**不同时间步重复使用同一组 $W_h,W_e,U$ 等参数；序列长度增加的是计算次数，而不是模型参数个数。

**题 2：**为什么 BPTT 要将同一共享权重在多个时间步的梯度贡献求和？

**答案：**同一参数在展开计算图的多个位置重复出现，每条计算路径都影响损失，依据多变量链式法则累加梯度。

**题 3：**梯度爆炸通常采用哪种直接处理方法？

**答案：**Gradient Clipping（梯度裁剪），限制梯度范数，避免参数更新过大；它不能直接修复梯度消失。

**题 4：**基础 Seq2Seq RNN 的 Bottleneck 指什么？

**答案：**Encoder 把整句源语言压缩进固定维度的表示，长句子可能因此丢失重要细节。

**题 5：**在 RNN 的 BPTT 公式中，$U^\top(p_t-y_t)$ 和 $W_h^\top\delta_{t+1}$ 分别来自哪里？

**答案：**前者来自当前输出层的预测误差，后者来自未来时间步经递归连接传回的误差。这是理解 RNN 时间梯度传播的关键。

# 十四、总结与后续学习重点

本讲形成了一条连续的思路：

**n-gram 统计频率 $\rightarrow$ Neural LM 使用 Embedding 学习泛化 $\rightarrow$ RNN 用 Hidden State 处理可变长度序列 $\rightarrow$ BPTT 训练重复使用的权重 $\rightarrow$ 长距离梯度问题 $\rightarrow$ LSTM / Attention 等改进 $\rightarrow$ Seq2Seq 条件序列生成。**

建议重点回看原始课件**第 24、26、33–35、39、40–50、53–56 页**，尤其要亲手推导：

$$
\boxed{\delta_t=
\left[U^{\top}(p_t-y_t)+W_h^{\top}\delta_{t+1}\right]
\odot f'(a_t)}
$$

如果能解释清楚**当前误差**、**未来时间步误差**、**激活函数导数**以及**共享参数梯度求和**这四部分，就已经掌握了 Lecture 4 的数学核心。

---

**课件来源**：用户提供的 *cs224n-2026-lecture04-rnnlm.pdf*（Stanford CS224N 2026，Lecture 4）。本讲义为学习整理，公式和基础模型结构对应课件，维度示例、Python 演示及 Transformer 对比属于教学补充。
