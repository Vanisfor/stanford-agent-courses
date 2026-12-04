---
title: "Stanford CS224N 2026 · Lecture 02"
subtitle: "Word Vectors 完整精讲：分布式语义、Word2Vec、负采样、SVD、GloVe 与评估"
author: "根据 Stanford 课件与本次逐节精讲整理"
date: "2026-12-04"
lang: zh-CN
documentclass: article
fontsize: 11pt
geometry:
  - a4paper
  - left=23mm
  - right=23mm
  - top=23mm
  - bottom=23mm
mainfont: "Noto Serif"
CJKmainfont: "Noto Sans CJK SC"
sansfont: "Noto Sans"
CJKsansfont: "Noto Sans CJK SC"
monofont: "DejaVu Sans Mono"
CJKmonofont: "Noto Sans Mono CJK SC"
colorlinks: true
linkcolor: NavyBlue
urlcolor: NavyBlue
toc: true
toc-depth: 2
header-includes:
  - \usepackage{xcolor}
  - \definecolor{NavyBlue}{HTML}{126B84}
  - \usepackage{fancyhdr}
  - \pagestyle{fancy}
  - \fancyhf{}
  - \fancyhead[L]{\footnotesize CS224N 2026 · Lecture 02}
  - \fancyhead[R]{\footnotesize Word Vectors}
  - \fancyfoot[C]{\thepage}
  - \setlength{\headheight}{14pt}
  - \usepackage{enumitem}
  - \setlist{itemsep=2pt,topsep=3pt}
  - \usepackage{microtype}
---

> **阅读说明**：本讲义将此前在对话中提供的 Lecture 02 全套中文精讲整理为可离线阅读的 Markdown/PDF 版本，保留主要定义、公式、逐步推导、实例、代码与评估表格。课件从第 19 号幻灯片跳到第 27 号；**Word2Vec 梯度推导、Softmax 导数、GloVe 梯度、PyTorch 示例和后续学习联系属于教学补充**，并非宣称每一步都直接出现于原幻灯片。文中的数值示例有些是为解释原理而构造的。
>
> **原课件**：[cs224n-2026-lecture02-wordvecs.pdf](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture02-wordvecs.pdf)

# 一、全讲知识框架

这一讲回答六个问题：

1. 计算机如何表示一个词的含义？—— WordNet、One-hot、分布式语义。
2. 如何从语料中自动学到词向量？—— Word2Vec、Skip-gram、CBOW。
3. 模型如何为上下文词分配概率？—— 点积、Softmax、负对数似然。
4. 怎样训练词向量？—— 梯度、SGD、Mini-batch、Negative Sampling。
5. 能否直接利用共现统计学习表示？—— Co-occurrence、SVD、GloVe。
6. 怎样判断词向量是否有价值？—— 类比、词相似度、下游任务。

两条路线是：

$$
\text{预测式：语料}\to\text{词对}\to\text{预测损失}\to\text{梯度更新}\to\text{词向量}
$$

$$
\text{统计式：语料}\to\text{共现矩阵}\to\text{SVD / GloVe}\to\text{词向量}
$$

# 二、词语的含义如何表示？（Slides 4–10）

## 2.1 Meaning、Signifier 与 Signified

自然语言中的词不仅是一个字符串，它与概念或真实世界的对象有关。传统语义学使用如下概念区分：

$$
\underbrace{\text{Signifier}}_{\text{语言符号}}
\longleftrightarrow
\underbrace{\text{Signified}}_{\text{所指概念}}
$$

例如 `tree` 是语言符号，其对应的是人们理解的“树”这一概念。机器可以处理字符串，但不能直接读取人类脑中的概念，因此需要可计算的语义表示。

## 2.2 WordNet：用人工词汇知识库表示语义

WordNet 将词汇组织为 Synset（同义词集合），并定义上位词（Hypernym）等关系。例如特定词义的 `panda` 可以向上连接到 mammal、vertebrate、animal、organism、entity 等概念。实际 WordNet 中同一英文拼写可能有多个词义，因此应依据具体 synset 解释，不能把某一个 synset 当作所有同名物种的统一分类。

Python 示例：

```python
from nltk.corpus import wordnet as wn

for synset in wn.synsets("good"):
    print(synset.name())
    print([lemma.name() for lemma in synset.lemmas()])
```

这里 `synsets()` 返回不同词义项，`lemmas()` 返回对应词义中的词条。

WordNet 的局限：人工维护成本高；新词和俚语更新困难；同一个词在不同上下文中含义不同；而且知识库的显式连接并未天然提供连续可训练的语义相似度。

## 2.3 One-hot Encoding

设词汇表为：

$$
\mathcal V=\{\text{hotel},\text{motel},\text{conference},\text{bank}\},
\qquad |\mathcal V|=4.
$$

相应 One-hot 表示为：

$$
\begin{aligned}
e_{\rm hotel}&=[1,0,0,0]^T,\\
e_{\rm motel}&=[0,1,0,0]^T,\\
e_{\rm conference}&=[0,0,1,0]^T,\\
e_{\rm bank}&=[0,0,0,1]^T.
\end{aligned}
$$

第 $i$ 个词的一般表示为：

$$
(e_i)_j=\begin{cases}1,&i=j,\\0,&i\ne j.\end{cases}
$$

**缺陷一：维度随词汇表增长。** 如果词汇表有 $500,000$ 个词，每个 One-hot 向量就有 $500,000$ 维。虽然稀疏结构能节省存储，表示本身仍不包含连续语义关系。

**缺陷二：不同词严格正交。** 对于 $i\ne j$：

$$
e_i^Te_j=0,\qquad
\cos(e_i,e_j)=\frac{e_i^Te_j}{\|e_i\|\|e_j\|}=0.
$$

因此 `hotel` 与 `motel`、`hotel` 与 `banana` 都会得到 0 的相似度，无法表达前一对词更相近。

## 2.4 Distributional Semantics 与分布假说

语言学中的经典观点是：**一个词的语义可以从其经常出现的上下文中推断。**

例如 `banking` 常与 debt、crisis、regulation、system 等词共同出现；`finance` 等词也具有类似上下文。如果两个词的上下文分布接近，通常希望它们的向量也接近：

$$
P(\text{context}\mid \text{banking})
\approx P(\text{context}\mid \text{finance})
\Longrightarrow
v_{\rm banking}\approx v_{\rm finance}.
$$

这里的箭头是**建模假设或学习目标**，并不是数学上的必然蕴含。反义词如 hot/cold 也可能拥有相似上下文：分布相似不一定意味着逻辑同义。

## 2.5 Dense Word Vector 与 Embedding Matrix

与 One-hot 不同，稠密词向量由连续实数组成：

$$
v_w=[v_{w,1},v_{w,2},\ldots,v_{w,d}]^T\in\mathbb R^d.
$$

课件中的八维词向量示例：

$$
v_{\rm banking}=
[0.286,0.792,-0.177,-0.107,0.109,-0.542,0.349,0.271]^T,
$$

$$
v_{\rm monetary}=
[0.413,0.582,-0.007,0.247,0.216,-0.718,0.147,0.051]^T.
$$

常用相似度：

$$
\operatorname{cosine}(u,v)=\frac{u^Tv}{\|u\|\|v\|},
\qquad u^Tv=\sum_{i=1}^{d}u_iv_i.
$$

语义通常由多维共同承载，不能机械地把某一维解释为“动物”或“金融”。Word Embedding 是映射方式/表示结果；Embedding Matrix 是保存全部词向量的参数表。

# 三、Word2Vec：从上下文预测学习词向量（Slides 11–17）

## 3.1 Skip-gram 的训练样本

Word2Vec 的 Skip-gram：给定中心词（center word），预测周围上下文词（outside/context word）。

语料片段：

```text
... problems turning into banking crises as ...
```

以 `into` 为中心词、窗口半径 $m=2$，产生四个词对：

```text
(into, problems)
(into, turning)
(into, banking)
(into, crises)
```

注意 $m=2$ 是**左右各最多两个位置**，不是整个窗口只有两个词。

## 3.2 最大似然目标

设语料为 $w_1,w_2,\ldots,w_T$，模型参数为 $\theta$。忽略语料边界时，Skip-gram 的似然目标为：

$$
\boxed{L(\theta)=
\prod_{t=1}^{T}
\prod_{\substack{-m\le j\le m\\j\ne0}}
P(w_{t+j}\mid w_t;\theta).}
$$

外层遍历中心位置，内层遍历其左右上下文位置。实际实现需要跳过越过句子或语料边界的位置。

对数将乘积改为求和：

$$
\log L(\theta)=
\sum_{t=1}^{T}
\sum_{\substack{-m\le j\le m\\j\ne0}}
\log P(w_{t+j}\mid w_t;\theta).
$$

最大化似然等价于最大化对数似然，因为 $\log$ 严格递增。采用最小化约定，构造负对数似然：

$$
\boxed{J(\theta)=
-\frac{1}{T}
\sum_{t=1}^{T}
\sum_{\substack{-m\le j\le m\\j\ne0}}
\log P(w_{t+j}\mid w_t;\theta).}
$$

其中 $1/T$ 是课件使用的归一化方式；若按有效词对数量平均，损失值与梯度尺度会改变。

## 3.3 为什么一个词有两个向量？

每个词 $w$ 都有两套参数：

$$
v_w\in\mathbb R^d \quad(\text{作中心词}),
\qquad
u_w\in\mathbb R^d\quad(\text{作上下文词}).
$$

中心词向量决定输入如何预测上下文；输出向量用于表示该词作为候选结果的匹配程度。它们不是同一个变量，训练中分别更新。

若词表大小为 $V$、向量维度为 $d$：

$$
|\theta|=2Vd.
$$

例如 $V=100000,d=300$ 时共有 $60,000,000$ 个标量参数；仅用 FP32 存两张参数表约需 240 MB（十进制），尚未包含优化器状态。

训练后可取中心向量、上下文向量或组合形式作为下游词表示。

## 3.4 点积与 Softmax 条件概率

对于中心词 $c$ 和真实上下文词 $o$：

$$
\boxed{P(o\mid c)=
\frac{\exp(u_o^Tv_c)}
{\sum_{w\in\mathcal V}\exp(u_w^Tv_c)}.}
$$

式中 $u_o^Tv_c$ 是点积得分：

$$
u^Tv=\sum_{i=1}^{d}u_iv_i
=\|u\|\|v\|\cos\phi.
$$

点积同时受到模长和方向影响，不能直接与余弦相似度划等号。

Softmax 的一般形式：

$$
\operatorname{softmax}(z)_i=
\frac{e^{z_i}}{\sum_{j=1}^{V}e^{z_j}}.
$$

其输出分量均大于 0，且满足 $\sum_i p_i=1$，从而组成离散概率分布。

**手算示例**：假设三个候选词 `cat`,`dog`,`car` 的 logit 为 $z=[2,1,-1]$，则：

$$
Z=e^2+e^1+e^{-1}
\approx7.389+2.718+0.368=10.475,
$$

$$
P(\text{cat})\approx0.705,\quad
P(\text{dog})\approx0.259,\quad
P(\text{car})\approx0.035.
$$

一个 logit 增大，会经由共同分母降低其他类别的概率，因此各类在 Softmax 下相互竞争。

## 3.5 Softmax 的数值稳定性

对于任意公共常数 $a$：

$$
\operatorname{softmax}(z)
=\operatorname{softmax}(z-a).
$$

通常取 $a=\max_i z_i$ 避免指数溢出：

```python
import numpy as np

def softmax(x):
    shifted = x - np.max(x)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum()
```

# 四、Word2Vec 梯度：从损失一步步推到参数更新（教学补充）

> 原 PDF 中该部分对应的过渡页缺失。下面是按其目标函数严格推导的补充内容。

## 4.1 单词对损失展开

对于一个词对 $(c,o)$：

$$
\ell(c,o)=-\log P(o\mid c)
=-\log\left(
\frac{e^{u_o^Tv_c}}
{\sum_{w\in\mathcal V}e^{u_w^Tv_c}}
\right).
$$

利用 $\log(a/b)=\log a-\log b$ 和 $\log e^x=x$：

$$
\boxed{\ell(c,o)=
-u_o^Tv_c+
\log\sum_{w\in\mathcal V}e^{u_w^Tv_c}.}
$$

## 4.2 对中心向量 $v_c$ 求导

第一项：

$$
\frac{\partial (-u_o^Tv_c)}{\partial v_c}=-u_o.
$$

令 $Z=\sum_we^{u_w^Tv_c}$，第二项使用链式法则：

$$
\begin{aligned}
\frac{\partial\log Z}{\partial v_c}
&=\frac{1}{Z}\frac{\partial Z}{\partial v_c}\\
&=\frac{1}{Z}\sum_w e^{u_w^Tv_c}u_w\\
&=\sum_w P(w\mid c)u_w.
\end{aligned}
$$

于是：

$$
\boxed{
\frac{\partial\ell}{\partial v_c}
=\sum_{w\in\mathcal V}P(w\mid c)u_w-u_o.
}
$$

可读作“预测概率加权的上下文向量期望，减去真实上下文向量”。梯度下降：

$$
\begin{aligned}
v_c^{\rm new}
&=v_c^{\rm old}-\alpha\frac{\partial\ell}{\partial v_c}\\
&=v_c^{\rm old}+\alpha\left(
u_o-\mathbb E_{w\sim P(\cdot\mid c)}[u_w]\right).
\end{aligned}
$$

这里的期望与真实向量之差控制更新方向；不是保证任意两个“相似词”每次训练都会严格缩短欧氏距离。

## 4.3 对输出向量 $u_w$ 求导

需要区分当前候选词是否为真实词 $o$：

若 $w=o$：

$$
\boxed{
\frac{\partial\ell}{\partial u_o}
=(P(o\mid c)-1)v_c.
}
$$

若 $w\ne o$：

$$
\boxed{
\frac{\partial\ell}{\partial u_w}
=P(w\mid c)v_c.
}
$$

用指示函数合并：

$$
\mathbb I(w=o)=\begin{cases}1,&w=o,\\0,&w\ne o,\end{cases}
$$

$$
\boxed{
\frac{\partial\ell}{\partial u_w}
=\left(P(w\mid c)-\mathbb I(w=o)\right)v_c.
}
$$

这说明真正的上下文词得到“增加得分”的修正，其他候选词得到按预测概率加权的抑制修正。

## 4.4 Softmax + Cross-Entropy 的通式：$p-y$

若 logits 为 $z\in\mathbb R^V$、Softmax 概率为 $p_i=e^{z_i}/\sum_ke^{z_k}$、One-hot 标签为 $y$，交叉熵为：

$$
\ell=-\sum_i y_i\log p_i.
$$

Softmax 对 logits 的导数：

$$
\boxed{
\frac{\partial p_i}{\partial z_j}
=p_i\left(\mathbb I(i=j)-p_j\right).
}
$$

- 当 $i=j$ 时：$\partial p_i/\partial z_i=p_i(1-p_i)$。
- 当 $i\ne j$ 时：$\partial p_i/\partial z_j=-p_ip_j$。

通过链式法则：

$$
\begin{aligned}
\frac{\partial\ell}{\partial z_j}
&=-\sum_i\frac{y_i}{p_i}\frac{\partial p_i}{\partial z_j}\\
&=-\sum_i y_i\big(\mathbb I(i=j)-p_j\big)\\
&=-y_j+p_j\sum_i y_i.
\end{aligned}
$$

因为 $\sum_i y_i=1$：

$$
\boxed{\nabla_z\ell=p-y.}
$$

**数值例子**：若 $p=[0.705,0.259,0.035]^T$，真实词为第一类 $y=[1,0,0]^T$，则：

$$
p-y=[-0.295,\ 0.259,\ 0.035]^T.
$$

梯度下降倾向于提高真实词的 logit、降低其他词的 logit。真实词概率 $0.705$ 时，损失为 $-\log(0.705)\approx0.349$；若只有 $0.01$，损失增至 $4.605$。

## 4.5 推广到整篇语料

全语料目标是单词对损失的和：

$$
J(\theta)=\frac1T\sum_{t=1}^{T}
\sum_{\substack{-m\le j\le m\\j\ne0}}
\ell(w_t,w_{t+j};\theta).
$$

因此：

$$
\boxed{
\nabla_\theta J(\theta)
=\frac1T\sum_{t=1}^{T}
\sum_{\substack{-m\le j\le m\\j\ne0}}
\nabla_\theta\ell(w_t,w_{t+j};\theta).
}
$$

# 五、梯度下降、SGD、CBOW 与矩阵实现（Slides 18、27–32）

## 5.1 Gradient Descent

优化目标：$\theta^*=\arg\min_\theta J(\theta)$。更新公式：

$$
\boxed{\theta_{t+1}=\theta_t-\alpha\nabla_\theta J(\theta_t).}
$$

其中 $\alpha>0$ 是学习率，梯度分量为各参数的偏导数。

一阶泰勒近似给出下降方向的理由：

$$
J(\theta+\Delta\theta)
\approx J(\theta)+\nabla J(\theta)^T\Delta\theta.
$$

取 $\Delta\theta=-\alpha\nabla J(\theta)$：

$$
J(\theta+\Delta\theta)
\approx J(\theta)-\alpha\|\nabla J(\theta)\|^2.
$$

在步长足够小时，负梯度通常构成局部下降方向。课件用 $z=x^2+2y^2$ 说明：

$$
\nabla z=[2x,4y]^T,
$$

该函数全局最小值在 $(0,0)$。真实神经网络的损失地形通常非凸，梯度下降不保证全局最优。

## 5.2 Full-batch GD、SGD、Mini-batch

**Full-batch**：每次更新遍历全部训练数据，若语料极大则更新昂贵。

**SGD**：每次采样一个训练窗口或词对，按单样本梯度更新：

$$
\theta_{t+1}=\theta_t-\alpha\nabla\ell_t(\theta_t).
$$

**Mini-batch**：一次处理 $B$ 个样本：

$$
J_B=\frac1B\sum_{i=1}^{B}\ell_i,
\qquad
\boxed{\nabla J_B=\frac1B\sum_{i=1}^{B}\nabla\ell_i.}
$$

| 方法 | 每次更新使用的数据 | 优缺点 |
|---|---|---|
| Full-batch | 全部数据 | 梯度稳定，但每次更新开销大 |
| SGD | 单样本 | 更新快但噪声较大 |
| Mini-batch | 一小批样本 | 易于并行，兼顾效率和稳定性 |

## 5.3 Skip-gram 的矩阵化

设中心词向量表 $E\in\mathbb R^{V\times d}$，上下文向量表 $U\in\mathbb R^{V\times d}$（这里是矩阵符号）。词 $c$ 的中心向量：

$$
v_c=E[c,:]\in\mathbb R^d.
$$

对全词表的 logits：

$$
z=Uv_c\in\mathbb R^V,
\qquad
p=\operatorname{softmax}(z).
$$

输入词 ID $\to$ Embedding Lookup $\to$ 向量点积 $\to$ Softmax $\to$ 真实上下文词的负对数概率。

传统 Skip-gram 对每个目标上下文词使用同一个条件分布 $P(o\mid c)$；上下文的左右相对位置本身没有作为独立输入，因此具有局部词袋（bag-of-words）性质。

## 5.4 Skip-gram 与 CBOW

- **Skip-gram**：中心词 $c\to$ 多个上下文词 $o$。
- **CBOW（Continuous Bag of Words）**：多个上下文词 $\to$ 中心词 $c$。

对于 $C$ 个上下文词，CBOW 可以取平均输入向量：

$$
h=\frac1C\sum_{j=1}^{C}v_{w_j}.
$$

并预测中心词：

$$
\boxed{
P(c\mid w_1,\ldots,w_C)=
\frac{e^{u_c^Th}}
{\sum_{w\in\mathcal V}e^{u_w^Th}}.
}
$$

# 六、Negative Sampling：让 Word2Vec 训练变得高效（Slides 33–36）

## 6.1 Full Softmax 的瓶颈

Full Softmax 的分母需要遍历词汇表：

$$
\sum_{w\in\mathcal V}e^{u_w^Tv_c}.
$$

对每个正样本预测，其主要计算复杂度约为：

$$
O(Vd).
$$

当 $V$ 上百万、$d$ 几百时，逐个正样本计算全词表输出十分昂贵。

## 6.2 从多类别预测改为二元词对判别

Negative Sampling（负采样）给每个真实词对 $(c,o)$ 配 $K$ 个噪声词 $n_1,\dots,n_K$：

```text
真实正样本：banking → crises       y = 1
随机负样本：banking → banana       y = 0
随机负样本：banking → guitar       y = 0
随机负样本：banking → mountain     y = 0
```

噪声词对不是“不可能出现的语言事实”，只是从噪声分布抽取的对照样本。

定义 Sigmoid：

$$
\boxed{\sigma(x)=\frac{1}{1+e^{-x}}},
\qquad \sigma(-x)=1-\sigma(x).
$$

正样本的匹配概率为 $\sigma(u_o^Tv_c)$，负样本的拒绝概率为 $\sigma(-u_n^Tv_c)$。

## 6.3 SGNS 损失函数

$$
\boxed{
J_{\rm NS}(c,o,n_{1:K})=
-\log\sigma(u_o^Tv_c)
-\sum_{i=1}^{K}\log\sigma(-u_{n_i}^Tv_c).
}
$$

解释：

- 正项鼓励真实词对的点积变大，使 $\sigma(u_o^Tv_c)\to1$。
- 负项鼓励噪声词对的点积变小，使 $\sigma(-u_n^Tv_c)\to1$。

与二元交叉熵一致：

$$
\ell_{\rm BCE}(s,y)=
-y\log\sigma(s)-(1-y)\log(1-\sigma(s)).
$$

当 $y=1$ 得 $-\log\sigma(s)$；当 $y=0$ 得 $-\log\sigma(-s)$。

**重要区别**：SGNS 不只是抽样近似 Full Softmax 的分母，而是改用了不同的训练目标。它产生的 sigmoid 得分也不自动等于全词表归一化的 $P(o\mid c)$。

## 6.4 Sigmoid 与负采样梯度

Sigmoid 导数：

$$
\boxed{\sigma'(x)=\sigma(x)(1-\sigma(x)).}
$$

再得到：

$$
\frac{d}{dx}[-\log\sigma(x)]=\sigma(x)-1,
$$

$$
\frac{d}{dx}[-\log\sigma(-x)]=\sigma(x).
$$

令 $s_o=u_o^Tv_c$、$s_i=u_{n_i}^Tv_c$，则：

$$
\boxed{
\frac{\partial J_{\rm NS}}{\partial v_c}
=(\sigma(s_o)-1)u_o
+\sum_{i=1}^{K}\sigma(s_i)u_{n_i}.
}
$$

对正样本输出向量：

$$
\boxed{
\frac{\partial J_{\rm NS}}{\partial u_o}
=(\sigma(s_o)-1)v_c.
}
$$

对第 $i$ 个负样本向量：

$$
\boxed{
\frac{\partial J_{\rm NS}}{\partial u_{n_i}}
=\sigma(s_i)v_c.
}
$$

如果负样本词 ID 重复，属于同一参数行的梯度贡献需要累加。

## 6.5 计算复杂度与稀疏更新

Full Softmax 单词对成本近似 $O(Vd)$，SGNS 只计算正词对与 $K$ 个负词对：

$$
\boxed{O((K+1)d).}
$$

若 $V=1,000,000,K=5$，一次正词对只访问 1 个正输出向量和 5 个负输出向量（以及中心输入向量）。因此输出层的梯度非常稀疏，不需要每步更新整张词表参数矩阵。

## 6.6 为什么负样本使用 $3/4$ 次幂分布？

课件给出：

$$
\boxed{
P_n(w)=
\frac{U(w)^{3/4}}
{\sum_{w'\in\mathcal V}U(w')^{3/4}}.
}
$$

- $w$：当前要计算负采样概率的目标词。
- **$w'$：分母中的哑变量（dummy variable），依次遍历词汇表中的所有词，不是导数，也不是一个特殊词。**
- $U(w)$：Unigram Probability，即该词在语料中的经验出现概率。
- 分母：归一化常数，使所有 $P_n(w)$ 的和为 1。

由于词频比例中的公共常数抵消，也可以写作：

$$
P_n(w)=\frac{\operatorname{count}(w)^{3/4}}
{\sum_{w'}\operatorname{count}(w')^{3/4}}.
$$

**直觉示例**：两词频数分别为 $10000$ 和 $100$，原始比例 $100:1$；$3/4$ 次幂后比例：

$$
\frac{10000^{3/4}}{100^{3/4}}
=100^{3/4}\approx31.62.
$$

因此高频词仍更容易被抽到，但相对低频词的抽样机会得到提升。

假设词汇表 $\{\text{apple},\text{banana},\text{cat}\}$ 的 Unigram 概率为 $0.5,0.3,0.2$：

$$
P_n(\text{apple})=
\frac{0.5^{3/4}}{0.5^{3/4}+0.3^{3/4}+0.2^{3/4}}
\approx0.456.
$$

Python 对应写法：

```python
def negative_sampling_prob(w, vocab, unigram_prob):
    numerator = unigram_prob[w] ** 0.75
    denominator = sum(
        unigram_prob[w_prime] ** 0.75
        for w_prime in vocab
    )
    return numerator / denominator
```

# 七、Co-occurrence Matrix：统计共现而非预测（Slides 37–38）

## 7.1 定义

共现矩阵 $X$：

$$
\boxed{X_{ij}=\text{词 }w_j\text{ 在词 }w_i\text{ 上下文出现的次数}.}
$$

词-词窗口矩阵的形状为 $X\in\mathbb R^{V\times V}$；词-文档矩阵（词在文档中的出现情况）为 $X\in\mathbb R^{V\times D}$。

词-词窗口矩阵偏向局部上下文关系，词-文档矩阵更关注主题关联。

## 7.2 课件示例：$m=1$

```text
I like deep learning.
I like NLP.
I enjoy flying.
```

在对称窗口、统计相邻词的设定下：

| Word | I | like | enjoy | deep | learning | NLP | flying | . |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| I | 0 | 2 | 1 | 0 | 0 | 0 | 0 | 0 |
| like | 2 | 0 | 0 | 1 | 0 | 1 | 0 | 0 |
| enjoy | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
| learning | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| NLP | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 |
| flying | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| . | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0 |

例如 `I like` 出现两次，因此 $X_{\rm I,like}=2$；`I enjoy` 出现一次，因此 $X_{\rm I,enjoy}=1$。对称窗口下有 $X_{ij}=X_{ji}$；如果分别统计左右方向，则不一定对称。

## 7.3 直接使用共现矩阵的局限

若词汇表大小为 $500,000$，完整词-词矩阵包含：

$$
V^2=250,000,000,000
$$

个元素。以 FP32 稠密存储，约需 1 TB。真实统计矩阵通常稀疏，可用稀疏格式，但维度仍极高；且原始频数受高频词强烈影响。因此需要降维和统计变换。

# 八、SVD：奇异值分解与降维（Slides 39–42）

## 8.1 SVD 的定义

对于 $X\in\mathbb R^{m\times n}$：

$$
\boxed{X=U\Sigma V^T.}
$$

在完整 SVD 中：

$$
U\in\mathbb R^{m\times m},\quad
\Sigma\in\mathbb R^{m\times n},\quad
V\in\mathbb R^{n\times n},
$$

并满足 $U^TU=I,V^TV=I$。这里的 $U,V$ 是线性代数中的正交矩阵，不要与 Word2Vec 输入/输出参数混淆。

奇异值按照降序排列：

$$
\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_r\ge0.
$$

分解还可写为：

$$
X=\sum_{i=1}^{r}\sigma_i u_i v_i^T.
$$

## 8.2 Truncated SVD 与词向量

只保留前 $k$ 个奇异值：

$$
\boxed{\hat X_k=U_k\Sigma_kV_k^T.}
$$

则：

$$
U_k\in\mathbb R^{m\times k},\quad
\Sigma_k\in\mathbb R^{k\times k},\quad
V_k\in\mathbb R^{n\times k}.
$$

词的低维表示可以取 $U_k$ 的对应行，也可根据需要进行奇异值缩放。若 $k=300$，可用 300 维稠密特征取代原来超高维的共现行。

**Eckart–Young–Mirsky 定理**：

$$
\boxed{
\hat X_k=\arg\min_{\operatorname{rank}(Y)\le k}
\|X-Y\|_F^2,
}
$$

且最小误差为：

$$
\boxed{\|X-\hat X_k\|_F^2
=\sum_{i=k+1}^{r}\sigma_i^2.}
$$

其中 $\|A\|_F^2=\sum_{i,j}A_{ij}^2$。但最佳低秩**矩阵重建**并不自动等于最佳**语义质量**。

## 8.3 高频词与统计矩阵预处理

直接对原始计数做 SVD 通常会受 `the`、`he`、`has` 等高频功能词影响，课件介绍了多种改善思路。

**对数缩放**：

$$
\boxed{X'_{ij}=\log(1+X_{ij}).}
$$

例如 $10000\mapsto\log10001\approx9.21$，$100\mapsto\log101\approx4.62$，压缩大计数之间的差异。

**截断计数**：

$$
\boxed{X'_{ij}=\min(X_{ij},t),\qquad t\approx100.}
$$

**停用词过滤**：可以移除部分高频词，但也会损失其携带的语法信息。

**距离加权窗口**：距离中心词越远，权重可以越小。例如一种可能的权重为：

$$
\operatorname{weight}(j)=\frac1{|j|},\quad j\ne0.
$$

**统计关联变换**：更关注观察到的共现概率是否高于独立预期，而非只看原始频数。作为补充，PMI 定义为：

$$
\boxed{\operatorname{PMI}(i,j)=
\log\frac{P(i,j)}{P(i)P(j)}.}
$$

PPMI 将负值截断为零：

$$
\boxed{\operatorname{PPMI}(i,j)
=\max(0,\operatorname{PMI}(i,j)).}
$$

PMI/PPMI 与课件所说的“相关性变换”相关，但并非能与所有相关系数方法互换。

## 8.4 语法/语义关系可能体现为向量偏移

课件列举 `drive→driver`、`swim→swimmer`、`teach→teacher`。理想情况下：

$$
\boxed{
v_{\rm driver}-v_{\rm drive}
\approx
v_{\rm swimmer}-v_{\rm swim}
\approx
v_{\rm teacher}-v_{\rm teach}.
}
$$

这说明向量空间中有时可以用差向量描述共通的构词或语义关系，但并非每个关系都严格线性。

# 九、GloVe：全局统计与词向量学习（Slides 43–44）

## 9.1 出发点：共现概率比值

GloVe 全称 Global Vectors for Word Representation。核心思路是利用共现统计中的概率比值反映语义差异。

例如对 `ice` 与 `steam`：

$$
\frac{P(\text{solid}\mid\text{ice})}
{P(\text{solid}\mid\text{steam})}
$$

可能明显大于 1，而将 `solid` 换成 `gas` 可能明显小于 1。比值直接衡量某个上下文词对不同目标词的相对区分度。

## 9.2 从对数概率到向量差

课件用简化的对数双线性关系解释：

$$
w_x^Tw_a\approx\log P(x\mid a),\quad
w_x^Tw_b\approx\log P(x\mid b).
$$

两式相减：

$$
\begin{aligned}
w_x^T(w_a-w_b)
&\approx\log P(x\mid a)-\log P(x\mid b)\\
&=\log\frac{P(x\mid a)}{P(x\mid b)}.
\end{aligned}
$$

$$
\boxed{
w_x^T(w_a-w_b)
\approx\log\frac{P(x\mid a)}{P(x\mid b)}.
}
$$

左侧是几何上的向量差对上下文向量的投影，右侧是统计上的条件概率比值。真正 GloVe 还引入独立上下文向量、偏置与加权损失。

## 9.3 GloVe 的目标函数

共现矩阵 $X_{ij}$，行和 $X_i=\sum_jX_{ij}$，经验条件概率：

$$
P(j\mid i)=\frac{X_{ij}}{X_i}.
$$

因此：

$$
\log P(j\mid i)=\log X_{ij}-\log X_i.
$$

使用向量点积拟合对数共现统计，并用偏置处理词频尺度：

$$
w_i^T\tilde w_j+b_i+\tilde b_j\approx\log X_{ij}.
$$

完整加权最小二乘目标：

$$
\boxed{
J=\sum_{i,j=1}^{V}f(X_{ij})
\left(w_i^T\tilde w_j+b_i+\tilde b_j-\log X_{ij}\right)^2.
}
$$

其中：$w_i$ 是主向量；$\tilde w_j$ 是上下文向量；$b_i,\tilde b_j$ 是偏置项；$f(X_{ij})$ 控制不同共现频数的权重。

## 9.4 权重函数的意义

原始 GloVe 论文的典型形式：

$$
\boxed{
f(x)=\begin{cases}
(x/x_{\max})^{\alpha},&0<x<x_{\max},\\
1,&x\ge x_{\max},
\end{cases}
\quad f(0)=0.
}
$$

典型参数：$x_{\max}=100,\ \alpha=3/4$。

例如：

$$
f(1)\approx0.0316,\quad
f(10)\approx0.1778,\quad
f(100)=1,\quad f(10000)=1.
$$

对于 $X_{ij}=0$，因 $\log0$ 未定义，实际训练通常只遍历非零共现词对，而不是先计算 $\log0$ 再乘上零权重。

## 9.5 GloVe 梯度（教学补充）

设误差：

$$
e_{ij}=w_i^T\tilde w_j+b_i+\tilde b_j-\log X_{ij}.
$$

损失 $J=\sum_{ij}f(X_{ij})e_{ij}^2$。逐项求导：

$$
\boxed{\frac{\partial J}{\partial w_i}=
2\sum_j f(X_{ij})e_{ij}\tilde w_j.}
$$

$$
\boxed{\frac{\partial J}{\partial\tilde w_j}=
2\sum_i f(X_{ij})e_{ij}w_i.}
$$

$$
\boxed{\frac{\partial J}{\partial b_i}=
2\sum_j f(X_{ij})e_{ij},\qquad
\frac{\partial J}{\partial\tilde b_j}=
2\sum_i f(X_{ij})e_{ij}.}
$$

训练后常将两套向量组合，例如 $e_i=w_i+\tilde w_i$。

## 9.6 三种方法对照

| 特性 | Word2Vec | SVD | GloVe |
|---|---|---|---|
| 学习思路 | 预测局部上下文 | 共现矩阵低秩分解 | 加权拟合对数共现 |
| 输入 | 词对样本 | 共现矩阵 | 共现计数 |
| 主要目标 | 预测目标 / SGNS | 重建误差最小 | 加权平方误差 |
| 方法 | SGD、负采样 | 线性代数分解 | SGD / AdaGrad |
| 输出 | 稠密词向量 | 低维潜在向量 | 稠密词向量 |

# 十、词向量评估：Intrinsic 与 Extrinsic（Slides 45–50）

## 10.1 两种评估方法

- **Intrinsic（内在评估）**：只测词向量自身某项性质，如词类比、词相似度；通常便宜、快速。
- **Extrinsic（外在评估）**：将词向量放入实际模型，观察如 NER 等下游任务效果；通常更接近最终用途但也更昂贵。

较好的内在得分不保证较好的下游表现；两者衡量的问题不同。

## 10.2 Word Analogy（类比）

经典问题：

```text
man : woman :: king : ?
```

期望答案 `queen`。对应向量偏移：

$$
v_{\rm woman}-v_{\rm man}
\approx v_{\rm queen}-v_{\rm king},
$$

或：

$$
\boxed{
v_{\rm queen}\approx
v_{\rm king}-v_{\rm man}+v_{\rm woman}.
}
$$

若 $q=v_b-v_a+v_c$，可以通过余弦相似度检索：

$$
\boxed{
d=\arg\max_{i\notin\{a,b,c\}}
\frac{q^Tv_i}{\|q\|\|v_i\|}.
}
$$

这里需要排除 $a,b,c$ 以避免直接取回输入词。若候选词向量都已单位归一化，可省略与候选相关的 $\|v_i\|$ 因子；否则不能随意省略。

类比测试检验的是语义关系能否由线性偏移近似，而不是全部语言理解能力。

## 10.3 Word Similarity（相似度）

例如 WordSim353 让人类为词对评分，模型再用余弦相似度预测。课件中的示例：

| 词对 | 人类平均评分 |
|---|---:|
| tiger–cat | 7.35 |
| tiger–tiger | 10.00 |
| book–paper | 7.46 |
| computer–internet | 7.58 |
| plane–car | 5.77 |
| professor–doctor | 6.62 |
| stock–phone | 1.62 |
| stock–CD | 1.31 |
| stock–jaguar | 0.92 |

对第 $i$ 个词对：

$$
s_i=\cos(v_{a_i},v_{b_i}).
$$

然后比较模型相似度序列与人工评分序列的相关程度。

**Pearson 相关系数**：

$$
\boxed{
r=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}
{\sqrt{\sum_i(x_i-\bar x)^2}\sqrt{\sum_i(y_i-\bar y)^2}}.
}
$$

**Spearman 等级相关**：

$$
\boxed{
\rho=\operatorname{corr}(\operatorname{rank}(x),\operatorname{rank}(y)).
}
$$

Spearman 更关注排名一致性，而非原始数值的线性关系。

## 10.4 课件的词相似度实验

| 模型 | 语料 | WS353 | MC | RG | SCWS | RW |
|---|---|---:|---:|---:|---:|---:|
| SVD | 6B | 35.3 | 35.1 | 42.5 | 38.3 | 25.6 |
| SVD-S | 6B | 56.5 | 71.5 | 71.0 | 53.6 | 34.7 |
| SVD-L | 6B | 65.7 | 72.7 | 75.1 | 56.5 | 37.0 |
| CBOW | 6B | 57.2 | 65.6 | 68.2 | 57.0 | 32.5 |
| SG | 6B | 62.8 | 65.2 | 69.7 | 58.1 | 37.2 |
| GloVe | 6B | 65.8 | 72.7 | 77.8 | 53.9 | 38.1 |
| SVD-L | 42B | 74.0 | 76.4 | 74.1 | 58.3 | 39.9 |
| GloVe | 42B | 75.9 | 83.6 | 82.9 | 59.6 | 47.8 |
| CBOW | 100B | 68.4 | 79.6 | 75.4 | 59.4 | 45.5 |

*说明：这是课件引用的历史实验数据，B 表示十亿级训练 token；分数为乘 100 后的相关性表示，不能当作 2026 年模型的实时排行。不同方法的语料量与训练配置不完全相同，不宜仅据此推断绝对优劣。*

## 10.5 Extrinsic：NER 下游任务

NER（Named Entity Recognition）用于识别文本中的人名、地名、组织名等实体。例句：

```text
Chris Manning lives in Palo Alto.
```

系统需识别 `Chris Manning` 为人名，`Palo Alto` 为地点。

常用评估指标：

$$
P=\frac{TP}{TP+FP},\qquad
R=\frac{TP}{TP+FN},
$$

$$
\boxed{F_1=\frac{2PR}{P+R}.}
$$

不同 NER 评测可能要求实体边界与类别同时正确。

课件给出的历史 NER 实验结果：

| 模型 | Dev | Test | ACE | MUC7 |
|---|---:|---:|---:|---:|
| Discrete | 91.0 | 85.4 | 77.4 | 73.4 |
| SVD | 90.8 | 85.7 | 77.3 | 73.7 |
| SVD-S | 91.0 | 85.5 | 77.6 | 74.3 |
| SVD-L | 90.5 | 84.8 | 73.6 | 71.5 |
| HPCA | 92.6 | **88.7** | 81.7 | 80.7 |
| HSMN | 90.5 | 85.7 | 78.7 | 74.7 |
| CW | 92.2 | 87.4 | 81.7 | 80.2 |
| CBOW | 93.1 | 88.2 | 82.2 | 81.1 |
| GloVe | **93.2** | 88.3 | **82.9** | **82.2** |

GloVe 在 Dev、ACE、MUC7 列中最高，但 Test 列 HPCA 略高。评价一个 Embedding 是否值得采用，应在真实任务、尽可能受控的实验条件下判断。

# 十一、PyTorch：Word2Vec SGNS 最小实现（教学补充）

下面实现损失函数核心，不含完整文本预处理、词表构建、按 $3/4$ 次幂抽取负样本的采样器和大规模训练循环。

```python
import torch
from torch import nn
import torch.nn.functional as F


class Word2VecSGNS(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 128):
        super().__init__()
        self.center = nn.Embedding(vocab_size, dim)
        self.outside = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.center.weight, std=0.01)
        nn.init.normal_(self.outside.weight, std=0.01)

    def forward(self, center_ids, pos_ids, neg_ids):
        # center_ids: [B]
        # pos_ids:    [B]
        # neg_ids:    [B, K]
        v = self.center(center_ids)       # [B, d]
        u_pos = self.outside(pos_ids)     # [B, d]
        u_neg = self.outside(neg_ids)     # [B, K, d]

        # 正词对点积，对应 u_o^T v_c
        pos_score = (v * u_pos).sum(dim=-1)    # [B]

        # 每个中心词与 K 个负样本做点积
        neg_score = torch.bmm(
            u_neg, v.unsqueeze(-1)
        ).squeeze(-1)                         # [B, K]

        # 对数概率；标准负采样目标
        pos_log_prob = F.logsigmoid(pos_score)             # [B]
        neg_log_prob = F.logsigmoid(-neg_score).sum(-1)   # [B]
        return -(pos_log_prob + neg_log_prob).mean()


model = Word2VecSGNS(vocab_size=10000, dim=128)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

center_ids = torch.tensor([12, 36, 91])
pos_ids = torch.tensor([24, 17, 63])
neg_ids = torch.tensor([
    [101, 220, 351, 480],
    [118, 260, 372, 495],
    [125, 278, 388, 510]
])

loss = model(center_ids, pos_ids, neg_ids)
optimizer.zero_grad()
loss.backward()
optimizer.step()
print("Loss:", loss.item())
print("Embedding shape:", model.center.weight.shape)
```

## 11.1 三个输入张量的形状

- $v$: `[B, d]`，每个中心词的向量。
- $u_{\rm pos}$: `[B, d]`，每个真实上下文词的向量。
- $u_{\rm neg}$: `[B, K, d]`，每个训练样本配 $K$ 个负样本向量。

正样本：

```python
pos_score = (v * u_pos).sum(dim=-1)
```

`*` 是逐元素乘法；沿最后一维求和就相当于向量点积：

$$
s_b^+=\sum_{r=1}^{d}v_{br}(u_{\rm pos})_{br}.
$$

形状 `[B,d] → [B]`。

负样本：

```python
neg_score = torch.bmm(u_neg, v.unsqueeze(-1)).squeeze(-1)
```

维度变化：

```text
u_neg:         [B, K, d]
v.unsqueeze(-1):[B, d, 1]
torch.bmm:      [B, K, 1]
squeeze(-1):    [B, K]
```

等价的广播写法：

```python
neg_score = (u_neg * v.unsqueeze(1)).sum(dim=-1)
```

因为 `[B,K,d] * [B,1,d] → [B,K,d]`，然后沿 $d$ 求和得到 `[B,K]`。

## 11.2 `F.logsigmoid` 与负号

`F.logsigmoid(x)` 数学上等于 $\log\sigma(x)$，但数值实现比先 `sigmoid` 再 `log` 更稳定。

- 正词对：$\log\sigma(s^+)$，希望 $s^+$ 大。
- 负词对：$\log\sigma(-s^-)$，希望 $s^-$ 小。

最后：

```python
pos_log_prob = F.logsigmoid(pos_score)               # [B]
neg_log_prob = F.logsigmoid(-neg_score).sum(dim=-1)   # [B]
loss = -(pos_log_prob + neg_log_prob).mean()         # []
```

先在 $K$ 个负样本维度上使用 `sum`，再在 Batch 维度上使用 `mean`：

$$
\boxed{
J=-\frac1B\sum_{b=1}^{B}
\left[\log\sigma(s_b^+)+
\sum_{k=1}^{K}\log\sigma(-s_{bk}^-)\right].
}
$$

**手算示例**：设 $B=2,K=3,d=2$：

$$
v=\begin{bmatrix}1&2\\3&4\end{bmatrix},\qquad
u_{\rm pos}=\begin{bmatrix}2&1\\1&2\end{bmatrix}.
$$

正样本逐行点积：

$$
s^+=[1\cdot2+2\cdot1,\ 3\cdot1+4\cdot2]=[4,11].
$$

设第一批负样本为 $[[1,0],[0,1],[-1,0]]$；第二批为 $[[0,1],[-1,0],[0,-1]]$，则：

$$
s^-=
\begin{bmatrix}
1&2&-1\\
4&-3&-4
\end{bmatrix}.
$$

正对数概率近似 `[-0.01815, -0.000017]`；每个样本的负对数概率之和近似 `[-3.7535, -4.0848]`。加总后取相反数并在 Batch 上平均：

$$
J\approx\frac{3.77165+4.084817}{2}=3.9282.
$$

## 11.3 更适合初学者阅读的拆开写法

```python
# v: [B,d], u_pos: [B,d], u_neg: [B,K,d]
pos_score = torch.sum(v * u_pos, dim=-1)       # [B]
v_expanded = v.unsqueeze(1)                    # [B,1,d]
neg_score = torch.sum(u_neg * v_expanded, -1)  # [B,K]

pos_loss = -F.logsigmoid(pos_score)             # [B]
neg_loss = -F.logsigmoid(-neg_score)            # [B,K]
neg_loss = neg_loss.sum(dim=-1)                 # [B]
loss = (pos_loss + neg_loss).mean()             # scalar
```

# 十二、与现代 Transformer、LLM 和 RAG 的联系

## 12.1 Embedding Lookup 的延续

Word2Vec 使用 $E\in\mathbb R^{V\times d}$，从词 ID 取出 $E[i,:]$。现代 Transformer 的 Token Embedding 也使用查表：

$$
x_i=E[t_i,:].
$$

区别在于现代模型通常使用 subword/token，而不是只对完整单词维护静态表示；后续层会结合上下文计算动态表示。

## 12.2 静态与上下文词向量

例如：

```text
I deposited money in the bank.
I sat on the bank of the river.
```

静态 Word2Vec 对同一词表词条的 `bank` 通常使用同一个向量：

$$
v_{\rm bank}^{(1)}=v_{\rm bank}^{(2)}.
$$

上下文表示模型中两个 token 的隐藏状态可不同：

$$
h_{\rm bank}^{(1)}\ne h_{\rm bank}^{(2)}.
$$

因为周围词不同，金融机构与河岸的含义能够在上下文表示中区分。

## 12.3 RAG Embedding

RAG 常使用 Encoder 将查询和文档片段编码为向量：

$$
e_q=f_{\rm encoder}(q),\qquad
e_d=f_{\rm encoder}(d).
$$

检索相似度可用余弦：

$$
\boxed{\operatorname{sim}(q,d)
=\frac{e_q^Te_d}{\|e_q\|\|e_d\|}.}
$$

从 Word2Vec 到现代文本 Embedding 的共同思想，是利用可训练的连续向量表示语义关系；不同之处在于编码对象、上下文建模能力和训练目标。

# 十三、主要公式速查

| 概念 | 公式 |
|---|---|
| 点积 | $u^Tv=\sum_i u_iv_i$ |
| 余弦相似度 | $\cos(u,v)=u^Tv/(\|u\|\|v\|)$ |
| Softmax | $p_i=e^{z_i}/\sum_j e^{z_j}$ |
| Skip-gram 预测 | $P(o\mid c)=e^{u_o^Tv_c}/\sum_we^{u_w^Tv_c}$ |
| 单词对损失 | $\ell=-\log P(o\mid c)$ |
| Softmax-CE 梯度 | $\nabla_z\ell=p-y$ |
| 中心向量梯度 | $\partial\ell/\partial v_c=\sum_wp(w\mid c)u_w-u_o$ |
| 输出向量梯度 | $\partial\ell/\partial u_w=(p(w\mid c)-\mathbb I(w=o))v_c$ |
| 梯度下降 | $\theta_{t+1}=\theta_t-\alpha\nabla J$ |
| Sigmoid | $\sigma(x)=1/(1+e^{-x})$ |
| Sigmoid 导数 | $\sigma'=\sigma(1-\sigma)$ |
| SGNS | $-\log\sigma(s_o)-\sum_i\log\sigma(-s_i)$ |
| 噪声分布 | $P_n(w)=U(w)^{3/4}/\sum_{w'}U(w')^{3/4}$ |
| SVD | $X=U\Sigma V^T$ |
| 截断 SVD | $\hat X_k=U_k\Sigma_kV_k^T$ |
| PMI | $\log(P(i,j)/(P(i)P(j)))$ |
| GloVe | $\sum_{ij}f(X_{ij})(w_i^T\tilde w_j+b_i+\tilde b_j-\log X_{ij})^2$ |
| 类比 | $v_d\approx v_b-v_a+v_c$ |
| F1 | $F_1=2PR/(P+R)$ |

# 十四、自测问题与答案

**Q1：为什么 One-hot 无法直接衡量 hotel 与 motel 的语义接近程度？**

因为所有不同 One-hot 向量正交，余弦相似度都是 0，无法表达连续语义距离。

**Q2：Word2Vec 为什么需要两套词向量？**

中心词向量用于输入角色，上下文词向量用于输出角色，允许模型以不同参数拟合二者关系。

**Q3：为什么从最大似然变成最小化负对数似然？**

对数严格递增，取对数不改变最优点；加负号将最大化转为最小化，还将乘积转为和并改善数值稳定性。

**Q4：Softmax + Cross-Entropy 的 logits 梯度为什么是 $p-y$？**

Softmax 的雅可比为 $\partial p_i/\partial z_j=p_i(\mathbb I(i=j)-p_j)$，经交叉熵链式求导且 $\sum_i y_i=1$，得到 $\partial\ell/\partial z_j=p_j-y_j$。

**Q5：SGNS 为什么比全量 Softmax 更快？**

每个词对只对 1 个正输出词和 $K$ 个噪声词做点积，复杂度从 $O(Vd)$ 降至 $O((K+1)d)$（不含采样等开销）。

**Q6：$P_n(w)$ 分母中的 $w'$ 是什么？**

它是遍历所有词的临时求和变量。固定分子词 $w$，让分母对每个候选词的 $U(w')^{3/4}$ 累加以归一化。

**Q7：GloVe 为什么拟合 $\log X_{ij}$？**

它用向量点积和偏置对对数共现统计进行加权拟合，缓和原始频数的巨大动态范围，使共现关联更适合连续参数学习。

**Q8：Intrinsic 指标高能否保证下游任务一定更好？**

不能。类比和相似度评估只检查某些表示性质；还须在真实任务中进行 Extrinsic 评估。

# 十五、复习路径与结论

最值得熟练推导的四组关系：

1. 从 $P(o\mid c)$ 推到 $\ell(c,o)=-\log P(o\mid c)$。
2. 从 Softmax + Cross-Entropy 推到 $\nabla_z\ell=p-y$。
3. 从 SGNS 目标推到 $v_c$、$u_o$、$u_n$ 的梯度，解释稀疏更新。
4. 从共现统计理解 Truncated SVD 与 GloVe 为什么可以形成语义空间。

再把数学转换成工程实现：`Embedding Lookup → 点积 → logits → loss → backward → optimizer.step()`。

**这一讲的中心思想**：把离散语言符号映射到连续、可训练的向量空间，并利用语言中的局部或全局共现统计，为向量赋予有用的语义结构。

---

# 资料来源

1. [Stanford CS224N 2026 Lecture 02 — Word Vectors（原始 PDF）](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture02-wordvecs.pdf)
2. [Stanford CS224N Word2Vec 数学作业（历史版本）](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1214/assignments/a2.pdf)
3. [Pennington et al. (2014), GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162.pdf)

*整理说明：这是一份针对课件的中文教学讲义，不是 Stanford 官方翻译。图形与交互控件已转成可打印的文字、矩阵、表格和公式；附加推导与示例均已在相应章节标明。*
