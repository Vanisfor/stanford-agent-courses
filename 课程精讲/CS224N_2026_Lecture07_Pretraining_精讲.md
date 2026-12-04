---
title: "CS224N 2026 · Pretraining（预训练）系统精讲"
course: "Stanford CS224N / Ling284"
lecture: 7
tags: [CS224N, NLP, LLM, Pretraining, BPE, BERT, T5, GPT, Scaling-Laws]
---

# CS224N 2026 · Pretraining（预训练）系统精讲

> 原始课件：`cs224n-2026-lecture07-pretraining.pdf`，Diyi Yang，56 页。文件名为 Lecture 07，封面标注 Lecture 6: Pretraining；本文按文件名编号，以下页码统一使用 PDF 实际页序（从 1 开始），而非幻灯片页脚编号。
>
> 本文不是逐字翻译，而是按课件逻辑整理的中文教学笔记。原课件中的实验结论与历史模型数据均按课件呈现；额外数学推导、手算、代码和工程联系均为教学补充，不代表课件原文。代码使用 PyTorch，公式使用 Obsidian / MathJax 兼容的 `$...$` 与 `$$...$$`。

## 0. 本节课的知识地图

```mermaid
flowchart TD
    A[海量原始文本] --> B[Subword Tokenization]
    B --> C[自监督预训练]
    C --> D[Encoder-only: BERT]
    C --> E[Encoder-Decoder: T5]
    C --> F[Decoder-only: GPT]
    D --> G[Masked LM]
    E --> H[Span Corruption]
    F --> I[Next Token Prediction]
    G --> J[预训练参数]
    H --> J
    I --> J
    J --> K[Fine-tuning]
    J --> L[Prompt / In-context Learning]
    C --> M[Scaling Laws]
    J --> N[知识与能力及风险]
```

| PDF 页码 | 内容 |
|---|---|
| 1–4 | 预训练革命、互联网规模自监督学习 |
| 5–8 | Subword modeling 与 BPE |
| 9–17 | 静态词向量的局限，重建输入能够学习什么 |
| 18–23 | Language Modeling、预训练/微调范式、数据来源与版权 |
| 24–33 | 三种架构总览、BERT、MLM、NSP、RoBERTa、SpanBERT |
| 34–38 | Encoder-Decoder、T5、Span Corruption、参数化知识 |
| 39–45 | Decoder-only、GPT-1、GPT-2、分类与生成式微调 |
| 46–52 | GPT-3、In-context Learning、Scaling Laws、Chinchilla |
| 53–56 | 预训练学到了什么、记忆、偏见与隐私 |

**本节主线：** 网络结构决定信息如何流动，预训练目标决定网络必须从什么信息中学习，训练数据与算力决定这种学习可以扩展到什么程度。

---

# 1. 为什么需要 Pretraining？（PDF 3–4）

## 1.1 传统监督学习的问题

以情感分类为例，传统做法是准备带标签的训练集：

| 输入 | 标签 |
|---|---|
| This movie is excellent. | Positive |
| I hate this movie. | Negative |
| The film was boring. | Negative |

然后初始化神经网络，使用任务损失训练：

$$
\theta^*=\arg\min_\theta\mathcal L_{task}(\theta)
$$

问题在于，情感标签不只是要教模型判断正负面，还间接要求它学会英语词义、语法、否定、上下文及表达习惯。几千条人工标注数据很难承担全部任务。

课件第 3 页的历史趋势图指出，预训练带来了多项 NLP 基准的明显提升；第 4 页则强调三个条件：大规模且多样的数据、不依赖人工标注的训练目标、考虑计算资源的扩展策略。

## 1.2 自监督学习（Self-supervised Learning）

原始文本：

```text
I love deep learning
```

不需要人工给出分类标签。直接用文本自身构造监督信号：

| 输入上下文 | 目标 |
|---|---|
| I | love |
| I love | deep |
| I love deep | learning |

这种方法被称为自监督学习：标签是从原始数据自动构造的。课件称其为 unsupervised learning，具体的语言建模机制通常称 self-supervised learning。

关键区别：**不需要人工标注，不等于没有训练目标或没有 loss。** 仍然需要计算 loss、反向传播和优化器更新参数。

## 1.3 预训练与微调

预训练阶段：

$$
\theta_{pre}=\arg\min_\theta \mathcal L_{pretrain}(\theta;\mathcal D_{text})
$$

微调阶段以预训练权重作为初始化：

$$
\theta_{task}=\arg\min_{\theta\;\text{initialized at}\;\theta_{pre}}\mathcal L_{task}(\theta;\mathcal D_{task})
$$

- Pretraining：学习通用语言规律，计算成本高，训练数据通常规模大。
- Fine-tuning：在目标任务数据上适配已有模型，通常数据和成本较低。
- Inference：使用已经训练好的参数进行预测，不执行优化器更新。

可以把预训练理解为学习通用能力，把微调理解为在已有能力基础上适配特定任务。但这并不意味着任何任务都必须微调。

---

# 2. Subword Modeling 与 BPE（PDF 5–8）

## 2.1 Word-level Tokenization 为什么不够？

早期模型建立固定的单词词表（Vocabulary），并把每个单词映射为一个整数 ID。

```text
hat             -> 已知 ID
learn           -> 已知 ID
taaaaasty       -> UNK
laern           -> UNK
Transformerify  -> UNK
```

未登录词（Out-of-Vocabulary, OOV）全部映射到同一个 UNK，拼写错误、词形变化和新造词之间的信息差异被丢失。

如果直接使用字符级模型，虽然词表小，但每段文本需要更多 token，序列更长。Subword Tokenization 在词表大小和序列长度之间做折中。

课件第 7 页展示的思路是常见词整体保留，罕见词拆成若干子词，例如 `Transformer` + `ify`。具体分词结果取决于实际 tokenizer 的词表及规则，并不是固定的英语词根分析。

## 2.2 Byte-Pair Encoding（BPE）

课件介绍的是从字符与词尾标记开始的经典 NLP BPE。它不是先根据语法规则寻找词根，而是根据相邻符号的统计频率反复合并。

训练流程：

1. 将语料拆成字符序列，增加词尾标记。
2. 统计每一对相邻符号出现的加权频率。
3. 找到频率最高的一对并合并成新符号。
4. 替换语料中的该符号对，更新词表；重复直到达到目标大小或停止条件。

数学表示：设当前分词后的词序列为 $s$，词频为 $f(s)$，则符号对 $(a,b)$ 的频数为

$$
C(a,b)=\sum_s f(s)\sum_{i=1}^{|s|-1}\mathbf 1[s_i=a,\ s_{i+1}=b]
$$

$$
(a^*,b^*)=\arg\max_{(a,b)} C(a,b)
$$

其中 $\mathbf 1[\cdot]$ 是指示函数，条件成立为 1，否则为 0。

## 2.3 手算 BPE

假设训练词频：

| 单词 | 频率 | 初始拆分 |
|---|---:|---|
| low | 5 | l o w `</w>` |
| lower | 2 | l o w e r `</w>` |
| newest | 6 | n e w e s t `</w>` |
| widest | 3 | w i d e s t `</w>` |

初始相邻频次：

| Pair | 次数 |
|---|---:|
| (e,s) | 6+3=9 |
| (s,t) | 6+3=9 |
| (t,`</w>`) | 6+3=9 |
| (l,o) | 5+2=7 |
| (o,w) | 5+2=7 |
| (w,e) | 2+6=8 |

并列最高时需要定义 tie-breaking 规则。为了演示，先选 `(e,s)`。

```text
第 1 轮: e + s -> es
newest: n e w es t </w>
widest: w i d es t </w>

第 2 轮: es + t -> est（仍存在并列，演示选择该项）
newest: n e w est </w>
widest: w i d est </w>

第 3 轮: est + </w> -> est</w>
```

这样 `est` 逐渐成为词表中的子词单元。随着更多合并，常见词也可能成为一个 token。

**Tokenizer 训练阶段学习的是离散词表和合并规则，不是 Transformer 的权重。** 分词阶段则使用已经学好的词表和合并顺序，不会针对每个输入重新训练 BPE。

## 2.4 Python 实现：最小 BPE 训练和分词

教学版本，采用字符 + 词尾标记，只处理已知字符，按字典序解决频次并列。实际 byte-level BPE、预分词、特殊 token、Unicode 归一化与生产 tokenizer 有所不同。

```python
from collections import Counter


def merge_pair(symbols, pair):
    result = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and tuple(symbols[i:i+2]) == pair:
            result.append("".join(pair))
            i += 2
        else:
            result.append(symbols[i])
            i += 1
    return tuple(result)


def train_bpe(word_freq, num_merges):
    corpus = Counter({tuple(word) + ("</w>",): freq
                      for word, freq in word_freq.items()})
    vocab = {symbol for word in corpus for symbol in word}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for symbols, freq in corpus.items():
            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += freq
        if not pairs:
            break
        best = min(pairs, key=lambda pair: (-pairs[pair], pair))
        merges.append(best)
        vocab.add("".join(best))
        updated = Counter()
        for symbols, freq in corpus.items():
            updated[merge_pair(symbols, best)] += freq
        corpus = updated
    return vocab, merges


def encode(word, merges, vocab):
    symbols = tuple(word) + ("</w>",)
    if any(symbol not in vocab for symbol in symbols):
        raise ValueError("Unknown character in this toy tokenizer")
    for pair in merges:
        symbols = merge_pair(symbols, pair)
    return list(symbols)


def main():
    corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
    vocab, merges = train_bpe(corpus, num_merges=8)
    print("Vocabulary:", sorted(vocab))
    print("Merge rules:", merges)
    print("Tokenize:", encode("lowest", merges, vocab))


if __name__ == "__main__":
    main()
```

代码中的 `zip(symbols, symbols[1:])` 用于遍历相邻符号。例如 `[l,o,w]` 产生 `(l,o)` 和 `(o,w)`。`pairs[pair] += freq` 是根据词在语料中的频率计数，而不只是根据它在词表出现一次计数。

手算示例用于展示任选的并列合并路径，代码采用确定性的字典序规则，实际合并序列可能不同。

## 2.5 BPE、WordPiece 与 Byte-level BPE（补充）

| 方法 | 核心思想 |
|---|---|
| 经典 BPE | 从字符出发，合并高频相邻符号 |
| Byte-level BPE | 从字节级基础符号出发，可表示任意有效 UTF-8 文本，不依赖字符全部在训练集中出现 |
| WordPiece | 类似的子词建模方法，但词表构建准则与编码策略不完全相同；BERT 使用该类 tokenizer |

经典字符级 BPE 仍可能遇到未知字符；byte-level BPE 可以退化为字节表示。不是所有 tokenizer 都使用 BPE，也不能将 token 与单词、字符一一对应。

## 2.6 从 Tokenizer 到 Embedding

假设词表大小 $V=30,000$，embedding 维度 $d=768$。

$$E\in\mathbb R^{30000\times768}$$

输入 `token_ids` 的 shape 是 `[B,T]`，调用 `nn.Embedding(V,d)` 后是 `[B,T,d]`。

```text
Text -> Tokenizer -> Token IDs -> Embedding lookup -> Transformer
```

Tokenizer 解决文本如何表示为离散符号，Embedding 解决符号如何表示成可学习的浮点向量。两者不是同一模块。

---

# 3. 从 Word2Vec 到全模型预训练（PDF 9–17）

## 3.1 静态词向量的局限

回顾 Word2Vec：中心词和上下文词的向量通过共现关系学习。训练完成后，同一个词在不同句子中通常对应相同的词向量。

课件第 9 页例句：

```text
I record the record.
```

第一个 `record` 是动词（记录），第二个是名词（记录物）。静态词向量无法在查表时区分两个词的具体含义。

$$e_i=E[w_i]$$

只要 $w_i=w_j$，就有 $e_i=e_j$。然而，上下文编码后的表示应能有所不同：

$$h_i=f_\theta(e_1,e_2,\dots,e_T)_i$$

即使 $e_i=e_j$，位置和上下文不同仍可能使 $h_i\ne h_j$。对 Transformer 来说，位置信息也参与输入或 attention 计算。

## 3.2 两种历史范式对照

课件第 10–11 页图示是本节重要转折点。

```text
旧范式（约 2017）：
预训练 Word Embedding -> 随机初始化 LSTM/Transformer -> 任务输出层

全模型预训练：
预训练 Embedding -> 预训练 Transformer Blocks -> 下游任务输出层
```

旧范式需要下游任务数据教会网络如何理解上下文；全模型预训练则在通用语料上先学习上下文表示、网络参数初始化与语言概率分布。

注意，现代模型中的输入 embedding 仍可是一张静态查表矩阵；真正的 contextual embedding 通常指经过网络计算后、随上下文变化的 hidden state。预训练整个模型不意味着每次输入都修改 embedding 参数。

## 3.3 为什么重建输入能教会模型知识？

课件第 12–17 页用填空例子说明重建任务可能迫使模型学习多方面的统计规律：

| 类型 | 教学示例 | 可能的答案 |
|---|---|---|
| 事实知识 | Stanford 位于加州哪个城市？ | Stanford / Palo Alto 一带；原句地理填空并非严格地址判定 |
| 句法 | I put ___ fork down. | the / my / a |
| 指代 | The woman checked traffic over ___ shoulder. | her |
| 词义与话题 | 海洋里的鱼、海龟、海豹，还有什么？ | dolphins 等 |
| 情感 | 电影唯一值得花钱的是爆米花与饮料。 | bad 等 |
| 数学模式 | 1,1,2,3,5,8,13,21,___ | 34 |

这些答案并不都是唯一的。语言模型学习的是条件概率分布，不是硬编码标准答案。某个模型成功预测 `34` 也不证明它掌握了可泛化的递推算法。

---

# 4. Language Modeling 与预训练/微调范式（PDF 18–23）

## 4.1 自回归语言模型的数学目标

这部分与前面 RNN Language Model 的数学目标相同。设 token 序列为 $x_1,\ldots,x_T$，并有起始符 $x_0=\text{BOS}$。

$$
P_\theta(x_1,\ldots,x_T)=\prod_{t=1}^{T}P_\theta(x_t\mid x_0,\ldots,x_{t-1})
$$

由概率乘法规则得到联合概率。为了最大化真实文本的概率，使用负对数似然（Negative Log-Likelihood, NLL）：

$$
\mathcal L_{CLM}=-\frac1T\sum_{t=1}^T\log P_\theta(x_t\mid x_{<t})
$$

取负对数是为了把连乘转为求和，并将最大化概率转为最小化损失。对每个 token 的 one-hot 目标，这与多分类交叉熵等价。

$$
z_t=W_{vocab}h_{t-1}+b,\quad p_t=\operatorname{softmax}(z_t)
$$

其中 $h_{t-1}\in\mathbb R^d$ 是读完前缀后的隐藏状态；$W_{vocab}\in\mathbb R^{V\times d}$；$z_t\in\mathbb R^V$ 是 logits，$p_t$ 是词表上的概率分布。

## 4.2 输入和标签如何构造？

```text
原始序列: BOS  I     love  deep      learning  EOS
inputs:   BOS  I     love  deep      learning
targets:  I    love  deep  learning  EOS
```

当前输入位置 $i$ 的 logits 对应下一位置 $i+1$ 的目标 token。

```python
ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
inputs = ids[:, :-1]   # [1,5]
targets = ids[:, 1:]   # [1,5]
logits = model(inputs) # [1,5,V]
loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
```

与之前的 TinyRNNLM 实验一样：输入和目标错开一个位置，模型预测的是后一个 token。区别只是 RNN 通过递归隐藏状态传递历史信息，Transformer 通过 causal self-attention 获取历史信息。

实际预训练的文本常被拼接或打包为固定长度 token 序列，具体如何设置 EOS、文档边界、padding 和 attention mask 取决于数据处理策略。

## 4.3 手算 Cross-Entropy

假设 3 个 token 的 logits 为 $z=[2,1,0]$，正确目标是索引 0。

$$
p=\frac{[e^2,e^1,e^0]}{e^2+e^1+e^0}\approx[0.6652,0.2447,0.0900]
$$

$$
\mathcal L=-\log(0.6652)\approx0.4076
$$

对 logits 的梯度：

$$
\frac{\partial\mathcal L}{\partial z}=p-y\approx[-0.3348,0.2447,0.0900]
$$

梯度下降倾向于提高正确 token 的 logit，降低其他 token 的 logit（最终仍取决于共享参数与全 batch 梯度）。

## 4.4 训练数据来自哪里？

课件第 20 页列出了历史模型的训练来源：

| 模型 | 课件列出的数据 |
|---|---|
| BERT | BookCorpus、英文 Wikipedia |
| GPT-1 | BookCorpus |
| GPT-3 | CommonCrawl、WebText、英文 Wikipedia、Books 1 与 Books 2 |
| GPT-3.5+ | 课件表中标注 Undisclosed（具体语料未披露） |

The Pile 的组成图还展示了学术论文、互联网文本、代码、对话等数据类型。这里是课件列出的历史例子，不是对当前各商业模型训练语料的完整调查。

第 21–22 页提醒：BookCorpus 来自网络电子书，数据获取、版权和合理使用存在争议。能够访问文本不等于一定有权将其用于模型训练。

教学补充：实际的数据 pipeline 可能包含文档解析、语言识别、质量过滤、去重、隐私筛查、数据混合、tokenization、sequence packing 及评测集污染检查。课件未展开这些工程实现。

---

# 5. 三种 Transformer 预训练架构（PDF 24–25）

## 5.1 核心差异：信息可见性

假设输入为四个 token `[I, love, deep, learning]`，矩阵行代表 query 位置，列代表 key 位置，1 代表可以访问，0 代表屏蔽。

Encoder 的双向 attention（不含 padding）：

$$
M_{enc}=\begin{bmatrix}1&1&1&1\\1&1&1&1\\1&1&1&1\\1&1&1&1\end{bmatrix}
$$

Decoder 的 causal attention：

$$
M_{dec}=\begin{bmatrix}1&0&0&0\\1&1&0&0\\1&1&1&0\\1&1&1&1\end{bmatrix}
$$

Scaled Dot-Product Attention：

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+A\right)V
$$

这里 $A$ 是 additive mask：允许访问的位置为 0，禁止位置为 $-\infty$。经过 softmax 后，禁止位置权重为 0。上面的 0/1 矩阵只是可见性示意，并不是直接加到 attention logits 的数值。

Encoder-Decoder 同时使用：Encoder 双向 self-attention、Decoder causal self-attention、Decoder 对 Encoder 输出的 cross-attention。

| 对比 | Encoder-only | Encoder-Decoder | Decoder-only |
|---|---|---|---|
| 代表 | BERT | T5 | GPT |
| 输入上下文 | 双向 | Encoder 双向 | 因果、只看前缀 |
| 主要预训练目标 | MLM | Span Corruption 等去噪目标 | CLM |
| 天然用途 | 分类、序列标注、文本表示 | 条件文本生成、翻译、摘要 | 自回归生成、对话、代码 |
| Cross-attention | 无独立 Encoder-Decoder cross-attention | 有 | 标准纯文本 decoder-only 无独立 encoder cross-attention |

**架构不等于训练目标。** 同一类架构可以有不同训练目标；上表是课件中的典型搭配，并非排他的能力边界。

---

# 6. Encoder-only：BERT 与 Masked Language Model（PDF 26–33）

## 6.1 为什么 BERT 不直接做 Next Token Prediction？

Encoder 的每个位置能看到左右两侧的 token。如果直接用当前位置预测下一个 token，而下一个 token 已经在可见输入中，模型就可能直接读取答案。

因此，对于双向 encoder，需要先隐藏或扰动目标内容，再要求模型恢复。

```text
原始: I  went   to  the  store
输入: I  [MASK] to  the  [MASK]
目标:    went             store
```

这就是 Masked Language Modeling（MLM）。

## 6.2 MLM 数学公式

设完整序列为 $x=(x_1,\ldots,x_T)$，选中的预测位置集合为 $\mathcal M$，扰动后的输入为 $\tilde x$。

$$
H=\operatorname{Encoder}_\theta(\tilde x)\in\mathbb R^{T\times d}
$$

对每个位置：

$$z_i=W_{MLM}h_i+b$$

$$P_\theta(x_i\mid\tilde x)=\operatorname{softmax}(z_i)_{x_i}$$

只在选中位置计算损失：

$$
\mathcal L_{MLM}=-\frac{1}{|\mathcal M|}\sum_{i\in\mathcal M}\log P_\theta(x_i\mid\tilde x)
$$

这里用 $h_i$ 表示 encoder 输出的隐藏状态（课件第 26 页的输出公式写法较简略）。MLM 的逐位置条件概率损失并不直接给出像 CLM 那样按链式规则归一化的全序列联合概率。

如果两个位置真实 token 的预测概率分别为 0.7 和 0.5，则

$$\mathcal L=-\frac{\log 0.7+\log 0.5}{2}\approx0.5249$$

没有直接计算 loss 的位置，依然可以通过 attention 对被选中的位置产生影响，因此其表示及相关共享参数仍可获得梯度。

## 6.3 BERT 的 15% 与 80/10/10 策略

课件第 27 页：随机选中约 15% 的 token 作为预测目标；在这些选中位置中：80% 替换为 `[MASK]`，10% 替换为随机 token，10% 保持原样，但仍然计算 loss。

| 处理 | 占选中位置 | 占全部候选 token 的期望比例 |
|---|---:|---:|
| `[MASK]` | 80% | 12% |
| 随机替换 | 10% | 1.5% |
| 原样保留 | 10% | 1.5% |
| 不选中 | — | 85% |

例如有 1,000 个可选 token，约 150 个成为目标，120 个 mask，15 个随机替换，15 个原样保留。预测目标数量仍是 150，而不是 120。

为什么不全部替换成 `[MASK]`？因为下游微调通常不会出现 `[MASK]`，模型不能只在遇到这个特殊 token 时才认真构建表示。这是一种减少预训练与下游任务输入分布差异的设计。

## 6.4 PyTorch 代码：构造 MLM labels

```python
import torch
import torch.nn.functional as F


def make_mlm_batch(ids, vocab_size, mask_id, special_ids):
    # ids: [B,T]，不应选择 PAD、CLS、SEP 等特殊 token
    special = torch.zeros_like(ids, dtype=torch.bool)
    for token_id in special_ids:
        special |= ids == token_id

    selected = (torch.rand(ids.shape, device=ids.device) < 0.15) & ~special
    labels = ids.clone()
    labels[~selected] = -100  # ignore_index: 不参与 loss

    corrupted = ids.clone()
    r = torch.rand(ids.shape, device=ids.device)
    mask_pos = selected & (r < 0.8)
    random_pos = selected & (r >= 0.8) & (r < 0.9)

    corrupted[mask_pos] = mask_id
    allowed = torch.tensor([i for i in range(vocab_size)
                            if i not in special_ids], device=ids.device)
    random_tokens = allowed[torch.randint(len(allowed), ids.shape,
                                          device=ids.device)]
    corrupted[random_pos] = random_tokens[random_pos]
    return corrupted, labels


# 固定例子：为了讲清 loss，手动选择位置
# PAD=0, MASK=1, I=2, went=3, to=4, the=5, store=6, pizza=7
V = 8
inputs = torch.tensor([[2, 7, 4, 5, 1]])
labels = torch.tensor([[-100, 3, 4, -100, 6]])
logits = torch.randn(1, 5, V, requires_grad=True)  # 教学用模拟输出
loss = F.cross_entropy(logits.reshape(-1, V), labels.reshape(-1),
                       ignore_index=-100)
loss.backward()
```

这里 `to` 原样保留但被选中，目标仍然是 `to`。随机替换的 `pizza` 对应标签依然是原始的 `went`。`-100` 只是 loss 忽略标记，不是输入词表中的 token ID。极小 batch 随机抽样可能没有任何有效目标，实际训练需跳过或重新采样该 batch，避免无效平均 loss。

## 6.5 BERT 的输入 Embedding

课件第 28 页图示：

```text
[CLS] my dog is cute [SEP] he likes play ##ing [SEP]
```

BERT 将三种 embedding 相加：

$$e_i=E_{token}[x_i]+E_{segment}[s_i]+E_{position}[i]$$

三者均为 $d$ 维向量。

- Token Embedding：当前 token 的语义基础表示。
- Segment Embedding：指示位置属于文本 A 或 B。
- Position Embedding：指示 token 在序列中的位置。

`[CLS]` 常用于句级分类，`[SEP]` 用于划分段落或句对；是否采用 CLS pooling 取决于具体下游模型。

## 6.6 Next Sentence Prediction（NSP）

原始 BERT 还会判断第二段文本是否接续第一段，形成二分类任务。正例是连续文本，负例是随机采样文本。

$$p_{NSP}=\operatorname{softmax}(W_{NSP}h_{CLS}+b)$$

$$\mathcal L_{BERT}=\mathcal L_{MLM}+\mathcal L_{NSP}$$

NSP 不等于 next token prediction；前者判断两段文本的关系，后者对整个词表预测下一个 token。

## 6.7 BERT 的历史配置与结果

课件第 29 页数据：

| 配置 | BERT-base | BERT-large |
|---|---:|---:|
| Transformer 层数 | 12 | 24 |
| Hidden dimension | 768 | 1024 |
| Attention heads | 12 | 16 |
| 参数量 | 110M | 340M |
| 每个 head 的维度（推导） | 64 | 64 |

课件列出 BookCorpus 约 8 亿词、英文 Wikipedia 约 25 亿词，并用 64 TPU chips、4 天的历史训练配置说明预训练成本；具体硬件成本与模型变体相关，不代表所有 BERT 训练配置。

第 30 页的历史 GLUE 表格中，BERT-base 平均分 79.6、BERT-large 82.1，表中 OpenAI GPT 为 75.1。它们是当时特定评测协议下的结果，不是今天的模型排名。

## 6.8 BERT 的局限与变体

BERT 可以产生每个输入位置的表示，但不像 causal decoder 那样自然地定义逐 token 自回归生成过程。可以构造迭代 masking 等生成方式，但不是课件所说的天然生成范式。

- RoBERTa：进一步训练、增加数据、去掉 NSP 等改进。
- SpanBERT：遮蔽连续子词片段，减少从同一词的剩余子词直接猜测的捷径。

课件第 33 页 RoBERTa 对照表：同一 encoder 系列从 16GB 数据、100K steps 增加到 160GB、500K steps，SQuAD v1.1/v2.0 从 93.6/87.3 提升到 94.6/89.4，MNLI-m 89.0→90.2，SST-2 95.3→96.4。说明不必改变基本架构，数据与训练投入也可提升性能。多个因素同时变化，不能把所有收益归因于单一因素。

工程补充：BERT 类 encoder 可作为分类、NER、检索向量模型和 cross-encoder reranker 的基础，但原始 BERT 不保证直接取 CLS 就是高质量语义检索向量；实际检索模型常需专门的对比学习或排序训练。

---

# 7. Encoder-Decoder：T5 与 Span Corruption（PDF 34–38）

## 7.1 Encoder-Decoder 如何预训练？

Encoder-Decoder 结合了双向上下文理解和自回归生成。课件第 35 页先介绍一种简单方案：把前缀送入 encoder，让 decoder 生成剩余文本。

$$H=\operatorname{Encoder}_\theta(x_{1:k})$$

$$P_\theta(x_{k+1:T}\mid x_{1:k})=\prod_{t=k+1}^T P_\theta(x_t\mid x_{k+1:t-1},H)$$

Decoder 的输入需要从起始 token 开始，并在训练时用真实目标前缀（teacher forcing）。Encoder 侧的输入不作为这个生成损失的预测目标，但 encoder 权重仍可以通过 cross-attention 反向传播得到更新。

第 36 页进一步介绍 T5 使用的 Span Corruption。

## 7.2 Span Corruption：连续片段去噪

课件示例：

```text
原始文本：
Thank you for inviting me to your party last week.

Encoder input：
Thank you <X> me to your party <Y> week.

Decoder target：
<X> for inviting <Y> last <Z>
```

`<X>`、`<Y>`、`<Z>` 是不同的 sentinel tokens（哨兵标记）。T5 实现中通常形如 `<extra_id_0>`、`<extra_id_1>` 等。

原文中两个片段 `for inviting`、`last` 被移除。每个连续片段被替换为一个独立 sentinel。目标不是整段原文，而是按顺序生成被删去的片段与相应 sentinel，最后再给出终止 sentinel（以及实现所需的 EOS 等特殊符号）。

这一设计让 decoder 专注于恢复丢失信息，而不是重复生成已经可见的内容。

## 7.3 数学目标

设扰动函数 $c(x)$ 构造 encoder 输入 $\tilde x$ 和被移除片段对应的输出 $y=(y_1,\dots,y_U)$。

$$H=\operatorname{Encoder}(\tilde x)$$

$$P_\theta(y\mid\tilde x)=\prod_{t=1}^{U} P_\theta(y_t\mid y_{<t},H)$$

$$\mathcal L_{T5}=-\frac1U\sum_{t=1}^{U}\log P_\theta(y_t\mid y_{<t},H)$$

训练时的示意：

```text
Encoder：
Thank you <X> me to your party <Y> week.
                 ↓
      Encoder hidden states H
                 ↓ cross-attention
Decoder 输入: BOS  <X>  for  inviting  <Y>   last
Decoder 目标: <X>  for  inviting  <Y>   last  <Z>
```

对 decoder 来说，这仍然是 next token prediction。不同的是，它除了看自己已生成的内容，还能读取 encoder 编码过的输入。

## 7.4 T5 与 BERT 的 Mask 有什么区别？

| 对比 | BERT MLM | T5 Span Corruption |
|---|---|---|
| 遮蔽方式 | 随机选取 token，部分替换 | 整段移除，每段替换为一个 sentinel |
| 输入长度 | 通常保持不变 | 往往缩短 |
| 输出 | 原输入中被选中的位置 | 独立的、长度可变的目标序列 |
| 预测关系 | 每个目标位置分类 | 自回归生成，后续目标能看到之前的目标 |
| 模型结构 | Encoder-only | Encoder-Decoder |

SpanBERT 与 T5 都可以遮蔽连续片段，但 SpanBERT 是 encoder 预训练变体，并没有因为遮蔽 span 就变成 encoder-decoder。

## 7.5 为什么 T5 的名字叫 Text-to-Text？（补充）

T5 将任务统一为文本输入到文本输出：

```text
translate English to French: Hello     -> Bonjour
summarize: [long document]             -> [summary]
sentiment: The movie was excellent.    -> positive
```

分类任务也可以通过生成类别字符串实现，因此不一定要新增独立分类头。文本格式化与任务前缀属于任务适配方式，不等于 Span Corruption 本身。

## 7.6 课件中的实验结果和参数化知识

第 37 页对照表比较了架构与预训练目标。课件结论是：在 T5 研究测试的任务和实验预算下，encoder-decoder 优于纯语言模型，denoising 优于标准 LM。例如 encoder-decoder + denoising 的 GLUE 为 83.28、SQuAD 为 80.88，而对应 encoder-decoder + LM 为 79.56、76.02。不能由此推断任何规模或任何任务下 T5 必然比 GPT 更强。

第 38 页展示 T5 在开放域问答中的表现（无需在输入中提供答案文档的设置），例如 NQ、WQ、TriviaQA：

| T5.1.1 变体 | 参数量（课件） | NQ | WQ | TriviaQA test |
|---|---:|---:|---:|---:|
| Base | 220M | 25.7 | 28.2 | 30.6 |
| Large | 770M | 27.3 | 29.5 | 37.2 |
| XL | 3B | 29.5 | 32.4 | 45.1 |
| XXL | 11B | 32.8 | 35.6 | 52.5 |
| XXL + SSM | 11B 级 | 35.2 | 42.8 | 61.6 |

SSM 是 Salient Span Masking（显著片段遮蔽；术语补充）。模型可以通过参数中学到的统计规律回答某些事实问题。这被称为参数化知识（parametric knowledge），不意味着存在一个可直接查询、逐条存储事实的数据库。

与 RAG 的区别（工程补充）：

- Closed-book QA：答案主要依赖模型参数和输入问题。
- RAG：先从外部知识源检索证据，再把证据放入上下文供模型生成。

RAG 可提供可更新知识、来源追溯等能力，但检索结果和生成过程都可能出错。它不是对模型参数知识的完全替代。

---

# 8. Decoder-only：GPT 与 Causal Language Modeling（PDF 39–45）

## 8.1 GPT 为什么只使用 Decoder？

Decoder-only 采用因果 self-attention，当前位置只能访问自己及之前的位置。不存在一个单独处理完整输入的 encoder，也不需要标准 encoder-decoder 的 cross-attention。

假设输入：

```text
BOS The student opened their
```

最后位置的 hidden state 通过 LM head 映射为整个词表上的概率分布，可以预测 `books`、`notebook` 等候选 token。

$$H=\operatorname{Decoder}_\theta(x_{1:T})$$

$$p_{T+1}=\operatorname{softmax}(W_{vocab}h_T+b)$$

生成时，把选出的 token 拼回输入，继续计算下一位置的概率，直到 EOS 或其他停止条件。

## 8.2 训练为什么能并行，推理却逐 token 生成？

训练时完整文本已知，通过 shift labels 与 causal mask，可以在一次前向传播中计算所有位置的 next-token logits。因果 mask 阻止当前位置读取未来目标。

推理时未来 token 尚未产生，因此需要先得到当前 token，再把它加入前缀预测下一个。KV cache 可以缓存先前位置的 key/value，降低重复计算，但标准自回归生成仍具有顺序依赖。

这和 RNN 不同：RNN 在训练时沿时间维度递归计算隐藏状态，Transformer 可以并行计算序列内多个位置的 attention（仍按网络层顺序计算）。

## 8.3 Decoder 的分类微调

课件第 40 页给出 decoder 分类方法：将最后位置隐藏状态送入新分类器。

$$z_{cls}=W_{cls}h_T+b_{cls}$$

若分类数为 $C$，则 $W_{cls}\in\mathbb R^{C\times d}$。这个分类头通常随机初始化，decoder 主体从预训练权重初始化；课件展示的是全模型参与反向传播的 fine-tuning。

注意：存在 padding 时应取每个样本最后一个有效位置，而不是简单使用 padded batch 中最后一列。

## 8.4 Decoder 的生成式微调

课件第 41 页的关键区别是：如果下游任务仍是文本生成，可以复用预训练 LM head（以及原词表），而不是新增分类头。

例如摘要任务：

```text
Document: [原文]
Summary: [目标摘要]
```

训练时可以让 loss 只覆盖摘要目标 token（这是常见的监督微调设计补充，课件没有规定唯一的 loss masking 策略）。这不等于 attention mask：

- Attention mask 决定位置之间是否可相互访问。
- Loss mask 决定哪些输出位置对训练损失作直接贡献。

即使 prompt 位置的 label 被忽略，回答 token 仍能通过 causal attention 使用 prompt 的信息。

## 8.5 GPT-1 的模型配置与 NLI

课件第 42 页：2018 年 GPT-1 使用 12 层 Transformer decoder，117M 参数，hidden size 768，feed-forward hidden size 3072，BPE 40,000 次合并，训练语料为 BookCorpus（超过 7,000 本书）。

3072 / 768 = 4，意味着其 FFN 中间维度是模型隐藏维度的 4 倍。

第 43 页说明 GPT-1 如何进行自然语言推理（NLI）：

```text
[START] The man is in the doorway
[DELIM] The person is near the door
[EXTRACT]
```

使用 `[EXTRACT]` 位置的隐藏状态进行三分类：Entailment（蕴含）、Contradiction（矛盾）、Neutral（中立）。最后位置能够访问前面两个句子的 token，因此可用于句对分类。

第 44 页表明 GPT-1 微调模型在当时多个 NLI 数据集上取得较强结果，但并非每个任务都最好，例如其 RTE 结果为 56.0，表中 Multi-task BiLSTM + Attn 为 61.7。不要把单个架构的优势理解为所有任务全面占优。

## 8.6 GPT-2：规模增加与文本生成

课件第 45 页展示 1.5B 参数的 GPT-2 生成一段有关虚构独角兽发现的新闻风格文本。它说明扩大数据和模型规模能改善连贯生成，并不是证明生成内容真实。

流畅、可信的语言风格与事实正确性是不同的属性。

---

# 9. PyTorch 实战：从 TinyRNNLM 到 TinyTransformerLM（教学补充）

下面是可运行的独立 `.py` 示例。使用你在前面 RNN 课程中使用过的单句语料，保留相同的输入/目标移位逻辑，但用 masked self-attention 替换 RNN recurrence。

模型用 `nn.TransformerEncoder` 作为 Transformer block 的实现容器，通过 causal mask 使信息流成为 decoder-only；这里并没有另外设置一个双向 encoder 或 cross-attention。其实现也不是 GPT-1 的逐层精确复刻。

```python
import torch
from torch import nn
import torch.nn.functional as F


class TinyTransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=32, nhead=4,
                 num_layers=2, max_len=64):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(block, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids):
        B, T = token_ids.shape
        positions = torch.arange(T, device=token_ids.device)
        x = self.token_embed(token_ids) + self.pos_embed(positions)

        # PyTorch TransformerEncoder 的布尔 mask 约定：True = 禁止访问
        mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=token_ids.device),
            diagonal=1,
        )
        h = self.blocks(x, mask=mask)
        return self.lm_head(self.norm(h))


@torch.no_grad()
def generate(model, prompt_ids, eos_id, max_new_tokens=12):
    model.eval()
    ids = prompt_ids.clone()
    for _ in range(max_new_tokens):
        logits = model(ids)[:, -1, :]
        next_id = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
        if next_id.item() == eos_id:  # 本例限定 batch_size=1
            break
    return ids


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    words = ["<bos>", "the", "student", "opened", "their", "books", "<eos>"]
    stoi = {word: i for i, word in enumerate(words)}
    V = len(words)

    ids = torch.tensor([[stoi[w] for w in words]])
    inputs = ids[:, :-1]
    targets = ids[:, 1:]

    model = TinyTransformerLM(V)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    model.train()
    for step in range(201):
        optimizer.zero_grad()
        logits = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, V), targets.reshape(-1)
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 0:
            print(f"step={step}, loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        probs = model(inputs).softmax(dim=-1)
        for i, target in enumerate(targets[0]):
            print(f"input={words[inputs[0, i].item()]:10s} "
                  f"target={words[target.item()]:10s} "
                  f"p={probs[0, i, target].item():.2%}")

    result = generate(model, torch.tensor([[stoi["<bos>"]]]), stoi["<eos>"])
    print("Generated:", " ".join(words[i] for i in result[0].tolist()))


if __name__ == "__main__":
    main()
```

## 9.1 每一层的张量维度

本实验 $B=1,T=6,V=7,d=32,H=4,d_k=8$。

| 张量 | Shape | 含义 |
|---|---|---|
| `ids` | `[1,7]` | 原始 token IDs |
| `inputs` / `targets` | `[1,6]` | 错开一位的输入/目标 |
| `token_embed(inputs)` | `[1,6,32]` | token vectors |
| `pos_embed(positions)` | `[6,32]` | 广播到每个 batch |
| `x` | `[1,6,32]` | token + position embedding |
| Q、K、V（每个 head 拆分后） | `[1,4,6,8]` | 四个 attention heads |
| attention scores | `[1,4,6,6]` | query 与 key 的点积 |
| causal mask | `[6,6]` | 屏蔽未来位置 |
| `h` | `[1,6,32]` | contextual hidden states |
| `logits` | `[1,6,7]` | 六个位置的词表 logits |
| flatten logits | `[6,7]` | CE 输入 |
| flatten targets | `[6]` | CE 目标 |

位置 embedding 的 `[6,32]` 在加法时自动扩展为 `[1,6,32]`，这与之前 Python/Numpy 课程中的 broadcasting 原理一致。

注意：不同 PyTorch attention API 对布尔 mask 的语义可能不同，不能把这个示例的 True = 禁止直接推广到所有函数。

## 9.2 实验应该验证什么？

1. 单句训练后 loss 明显下降，正确目标 token 概率升高。
2. 只给 BOS 能否生成完整训练句子？
3. 在 `eval()` 模式下修改末尾 token，检查更早位置的 logits 是否保持不变（验证 causal mask）。
4. 增加多条共享前缀但不同后缀的语料，观察模型是否学习概率分布而非唯一后缀。
5. 使用与训练语料不同的验证集计算 loss，区分记忆与泛化。

单句训练本质是过拟合实验，不是大语言模型能力的证明。该代码没有实现真实 BPE tokenizer、多卡训练、KV cache 或 padding batch，因此适合作为理解目标函数和 attention 的最小模型。

---

# 10. GPT-3 与 In-context Learning（PDF 46–48）

## 10.1 三种使用预训练模型的方式

课件指出此前主要有两种方式：直接从模型的概率分布采样，以及在下游任务上微调。大规模语言模型还表现出仅依赖上下文示例来适配任务的能力。

GPT-3 是课件中的经典例子，最大版本为 175B 参数；相比之下，课件提到 T5 的最大版本为 11B。

课件第 47 页英法翻译示意：

```text
thanks -> merci
hello  -> bonjour
mint   -> menthe
otter  ->
```

模型可能生成 `loutre`。用户没有在这次推理中运行 `loss.backward()` 或 `optimizer.step()`，但示例改变了模型接下来的输出。

## 10.2 ICL 数学表示

给定示例集合 $D=\{(x_1,y_1),\ldots,(x_k,y_k)\}$、查询 $x_*$，将它们序列化进同一个 context：

$$p_\theta(y_*\mid D,x_*)$$

参数 $\theta$ 固定，变化的是模型的输入、hidden states 和 attention 分布。

| 概念 | 含义 |
|---|---|
| Zero-shot prompting | 没有任务演示，直接说明任务或给出问题 |
| One-shot prompting | 提供一个输入/输出演示 |
| Few-shot prompting | 提供少量演示 |
| Fine-tuning | 通过训练过程修改模型参数（或可训练适配器） |

Few-shot prompting 不等于 few-shot fine-tuning。前者不更新参数，后者使用少量数据执行训练更新。

## 10.3 课件第 48 页图的含义

图中水平方向表示跨大量序列的 SGD 预训练，纵向表示在单个序列中利用上文示例完成后续任务。一个序列可能包含加法示例，另一个包含词语转换，另一个包含英法翻译。

模型在预训练中优化预测目标，推理时可以利用这些能力从 prompt 中识别临时任务模式。这个图是一种直观解释，不足以证明所有 ICL 机制都等价于模型内部执行梯度下降。

## 10.4 与 Agent 的关系（工程补充）

Agent 通常依靠已有模型读取任务指令、工具定义、对话历史、检索结果和执行反馈。Few-shot examples 可以指导模型输出所需的工具参数或数据结构。

```text
System instruction + Tool definitions + Examples + User task
                          ↓
                 LLM next-token prediction
                          ↓
                 Tool call / Text response
                          ↓
                   External tool execution
                          ↓
                   Tool result added to context
```

这里的工具执行由外部 Agent runtime 完成，不是模型自己在 GPU 上运行 Python 或 SQL。通过上下文适配任务不等于模型完成了新的参数训练；外部记忆、RAG、工具执行与模型参数分别承担不同职责。

---

# 11. Scaling Laws：为什么要训练更大的模型？（PDF 49–52）

## 11.1 Perplexity 与语言建模 Loss

对于平均 token NLL：

$$L=-\frac1T\sum_{t=1}^{T}\ln p_\theta(x_t\mid x_{<t})$$

困惑度（Perplexity, PPL）是

$$\operatorname{PPL}=\exp(L)$$

例如 $L=2.0$ 时 PPL 约为 7.39；$L=1.0$ 时 PPL 约为 2.72。越低代表模型平均给真实 token 分配的概率越高。

PPL 与 tokenizer、测试集以及 loss 统计方式有关。不同 tokenizer 下的 token-level PPL 不能直接作为公平横向排名。PPL 也不直接等于任务正确率、安全性或 Agent 执行成功率。

## 11.2 Scaling Laws 是经验规律，不是数学定理

课件第 49 页展示 test loss 随计算量、训练数据量与参数量扩大的经验曲线。在特定范围内，loss 的改善可以用近似幂律描述。

教学补充，常见的简化表达：

$$L(N,D)\approx L_\infty+\frac{A}{N^\alpha}+\frac{B}{D^\beta}$$

- $N$：模型参数数量。
- $D$：训练中处理的 token 数量（具体数据口径需按实验定义）。
- $L_\infty$：拟合的不可约损失项。
- $A,B,\alpha,\beta$：由实验拟合的系数，不是所有模型共享的常数。

增加模型或数据规模通常能降低 loss，但边际收益递减。数据质量、训练策略、架构与可用计算量都会影响曲线，不能把历史经验外推为无限有效的保证。

## 11.3 Compute-aware Scaling

课件第 50 页展示不同参数规模模型在训练计算量上的验证损失曲线，指出在一定预算下，不一定需要将单个模型训练到完全收敛。

第 51 页还用不同深度的模型与 LSTM/Transformer 曲线说明 scaling 实验可以指导架构选择。不过最优选择取决于比较的约束与任务；参数量一致并不自动等于延迟、显存或计算量一致。

## 11.4 Chinchilla：参数量和训练 token 数应该怎样分配？

课件第 52 页提出：大型 Transformer 的训练成本大致与参数量乘以训练 token 数成比例。

$$C\propto ND$$

教学补充：对稠密 Transformer 的训练 FLOPs，常用粗略估算为

$$C\approx 6ND$$

其中约 $2ND$ 来自前向矩阵乘法，约 $4ND$ 来自反向传播相关计算。它忽略或简化了 attention 的序列长度成本、embedding、硬件效率、重计算、通信等因素，不宜直接用于精确算力采购。

课件模型表：

| 模型 | 参数量 | 训练 tokens | tokens / parameter（计算） |
|---|---:|---:|---:|
| LaMDA | 137B | 168B | 1.23 |
| GPT-3 | 175B | 300B | 1.71 |
| Jurassic | 178B | 300B | 1.69 |
| Gopher | 280B | 300B | 1.07 |
| MT-NLG | 530B | 270B | 0.51 |
| Chinchilla | 70B | 1.4T | 20.00 |

这里 B = $10^9$，T = $10^{12}$。

对 Gopher 与 Chinchilla，使用 $ND$ 做粗略计算预算对比：

$$
N_GD_G=(280\times10^9)(300\times10^9)=8.4\times10^{22}
$$

$$
N_CD_C=(70\times10^9)(1.4\times10^{12})=9.8\times10^{22}
$$

两者粗略计算规模接近，但 Chinchilla 用更少的参数和更多的训练 token。课件强调 Chinchilla 在相关实验中优于许多更大的模型。这说明仅扩大参数而未配足数据，可能不是训练算力最优方案。

注意：20 tokens/parameter 是该历史研究设置下的代表性比例，并不是任何现代模型都必须满足的固定常数。训练最优、推理成本最优、总生命周期成本最优并不一定相同。

## 11.5 固定算力下的最优化推导（补充）

取 $C=kND$，得到

$$D=\frac{C}{kN}$$

代入前面的损失模型：

$$L(N)=L_\infty+AN^{-\alpha}+B\left(\frac{kN}{C}\right)^\beta$$

对 $N$ 求导并令导数为零：

$$-\alpha AN^{-\alpha-1}+\beta B\left(\frac{k}{C}\right)^\beta N^{\beta-1}=0$$

整理得到

$$N_{opt}=\left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha+\beta)}\left(\frac Ck\right)^{\beta/(\alpha+\beta)}$$

$$D_{opt}=\frac{C}{kN_{opt}}\propto C^{\alpha/(\alpha+\beta)}$$

在 $\alpha\approx\beta$ 的简化假设下，最优参数量和训练 token 数都大致随算力平方根增长。该推导用于理解平衡思路，并不声称课件给出了这些公式，也不意味着历史研究恰好使用了相同拟合系数。

---

# 12. 预训练到底学到了什么？（PDF 53–56）

## 12.1 学习语言的统计结构

第 54 页总结预训练可能学习的多种能力：事实知识、句法、指代关系、词汇语义、话题、情感及部分推理、算术模式。

以课件的角色推理为例：Iroh 进入厨房煮茶，Zuko 站在其旁边思考，Zuko 离开了哪里？模型需要结合多条上下文线索，可能预测 kitchen。与纯词汇共现相比，这种跨句推断通常更难。

课件对 Fibonacci 的措辞强调：给出合理的下一项不代表模型必然学习了真正的通用递推算法。应通过改变数列、输入长度、起始值与测试分布来验证泛化，而不是只测试一个熟悉序列。

## 12.2 参数知识、记忆与幻觉

语言模型训练目标是提高训练分布中真实 token 的概率，不是直接优化每条生成事实的真实性。模型可能学习可迁移的统计模式，也可能记住训练样本；在缺少证据或输入有歧义时还可能生成错误但流畅的内容。

参数量越大不代表它能够提供全部知识的来源，更不意味着模型内部有一个可以按事实 ID 查询的数据库。

## 12.3 Bias、版权与隐私

第 54 页提醒模型可能学习甚至放大训练数据中的种族、性别等偏见。第 55 页展示围绕 AI 训练和生成的版权争议。这些是课件中的风险例子，不代表相关诉讼的当前结论。

第 56 页展示隐私与训练数据泄露风险。为避免概念混淆，区分：

| 概念 | 含义 |
|---|---|
| Membership inference | 判断某个候选样本是否可能属于训练集 |
| Training data extraction | 从模型输出中尝试恢复部分训练文本 |
| Memorization | 模型记住部分特定训练样本的现象 |

课件文字把 membership inference 与恢复训练数据放在一起讨论；严格来说，成员推断和训练数据提取是相关但不同的攻击目标。课件所展示的潜在半私人信息包括地址、邮件等，不应在笔记中复现具体个人信息。

工程补充：数据去重、个人信息筛查、授权治理、污染检测、隐私评估与部署阶段的安全控制都需要单独考虑，不能依赖降低训练 loss 自动解决。

---

# 13. 与后续 LLM、Agent 课程的衔接（教学补充）

将本节放进整个大模型技术栈理解：

```mermaid
flowchart TD
    A[文本数据 + Tokenizer] --> B[Base model pretraining]
    B --> C[任务微调或指令微调]
    C --> D[可选的偏好或强化学习训练]
    D --> E[模型部署和推理]
    E --> F[Agent runtime]
    F --> G[Tools / RAG / Memory / Evaluation]
```

此图是常见的工程路径，不是唯一训练顺序，也不是课件中指定的完整 pipeline。很多系统可以直接使用现成模型，不需要自行执行上述训练阶段。

| 阶段 | 主要作用 | 是否更新模型参数 |
|---|---|---|
| Tokenizer training | 学习词表或分词规则 | 不更新 Transformer 参数 |
| Pretraining | 学习通用语言分布与表示 | 是 |
| SFT | 学习任务/指令与目标回答之间的对应关系 | 是，可能仅训练适配器 |
| Preference optimization / RL | 基于偏好、奖励等优化行为 | 通常是 |
| Prompting / ICL | 通过输入上下文指定任务 | 否 |
| RAG | 引入外部证据 | 通常否 |
| Tool use | 调用外部系统完成操作 | 单次执行通常否 |

对数据分析 Agent 而言，预训练模型提供文本和代码生成的基础能力，工具层提供真实数据访问、Python/SQL 执行，评估层衡量最终结果是否正确。不要仅仅因为一个 Agent 需要提高任务表现，就默认必须重新预训练模型；应先定位瓶颈在模型能力、上下文、工具、执行环境还是验证流程。

---

# 14. 核心公式速查

| 目标 | 数学公式 |
|---|---|
| 自回归联合概率 | $P(x_{1:T})=\prod_{t=1}^T P(x_t\mid x_{<t})$ |
| CLM loss | $-\frac1T\sum_t\log P_\theta(x_t\mid x_{<t})$ |
| MLM loss | $-\frac1{\lvert\mathcal M\rvert}\sum_{i\in\mathcal M}\log P_\theta(x_i\mid\tilde x)$ |
| Seq2Seq loss | $-\frac1U\sum_t\log P_\theta(y_t\mid y_{<t},H)$ |
| BERT input | $E_{token}+E_{segment}+E_{position}$ |
| BERT original loss | $\mathcal L_{MLM}+\mathcal L_{NSP}$ |
| Attention | $\operatorname{softmax}(QK^\top/\sqrt{d_k}+A)V$ |
| LM head | $z_t=W_{vocab}h_{t-1}+b$ |
| CE gradient | $\nabla_z\mathcal L=p-y$（单个 one-hot 样本） |
| Perplexity | $\exp(L)$（自然对数平均 NLL） |
| ICL | $P_\theta(y_*\mid D,x_*)$，固定 $\theta$ |
| Compute estimate | $C\approx6ND$（稠密模型近似） |

# 15. 课后复习与面试问题

### Q1. Pretraining 和 Fine-tuning 的区别是什么？

预训练使用大规模语料和自监督等训练目标学习通用表示或生成分布；微调以预训练参数为初始化，在具体任务数据上进行适配。两者都可能执行梯度更新，区别主要是训练数据、目标及阶段。

### Q2. BPE 是如何学习词表的？

统计当前语料中相邻符号的加权频率，重复合并最常见的一对，直到满足停止条件；训练好的合并规则在推理分词阶段复用。

### Q3. BERT 与 GPT 的核心区别是什么？

BERT 是双向 encoder，典型目标为 MLM；GPT 是 causal decoder，典型目标为 next-token prediction。BERT 更自然地进行双向文本表征，GPT 更自然地进行自回归生成。

### Q4. BERT 为什么不是所有 token 都参与直接 loss？

它要通过被选中的位置重建目标，避免任务变成直接复制整个输入。不过其他 token 仍可作为上下文参与计算，并通过共享参数及 attention 影响梯度。

### Q5. BERT 的 15% 与 80/10/10 有什么关系？

15% 是选为预测目标的比例，80/10/10 是在选中位置内决定替换方式的条件比例。实际替换成 MASK 的候选 token 期望比例约为 12%。

### Q6. SpanBERT 和 T5 都遮蔽 span，为什么架构不同？

遮蔽方式是数据构造/预训练目标的组成部分；SpanBERT 用 encoder 建立表示，T5 用 encoder 编码扰动输入并由 decoder 自回归生成丢失片段。遮蔽方式不决定网络必然属于哪种架构。

### Q7. Transformer 训练时为什么不会提前看见答案？

因果 attention mask 禁止访问未来位置，并通过 shift labels 让当前位置输出预测下一 token。仅进行 shift labels 而没有 causal mask 并不足以防止未来信息泄漏。

### Q8. GPT 为什么也可以做分类？

最后一个有效位置可以关注整个输入前缀，可接分类头输出类别，也可以通过生成类别文本完成分类。

### Q9. In-context Learning 是否更新权重？

标准 ICL 不执行梯度更新。示例改变了条件输入以及网络内部激活状态，而不是持久化模型参数。

### Q10. Scaling Laws 告诉我们什么？

在一定实验条件下，模型 loss 与参数、数据、算力之间存在可拟合的规模规律，可帮助预测收益和配置预算，但不等于任何任务性能都有同样规律。

### Q11. Chinchilla 为什么能比更大的模型表现好？

在相近的训练算力预算下，用较小模型配合更多训练 token，让参数量与数据量更均衡。具体结果依赖训练设置，并非无条件的“小模型更强”。

### Q12. 为什么模型需要 RAG？预训练不是已经学习知识了吗？

参数知识可能过时、不完整或无法溯源；RAG 让模型获得外部可更新证据。但是 RAG 的正确性仍取决于检索质量和生成对证据的使用。

### Q13. 模型成功预测 Fibonacci 的下一项意味着它掌握算法吗？

不一定。它可能记住了常见模式，也可能执行了可泛化推理。需要在不同初值、长度和未见设置上测试，才能区分记忆与算法泛化。

### Q14. Attention mask 与 loss mask 有什么不同？

前者控制网络的信息可见性，后者控制哪些预测位置计入损失。它们作用于不同环节，可以同时使用。

# 16. 建议学习顺序与自测任务

第一轮：理解预训练动机与 BPE，亲自运行 BPE 示例并打印合并规则。

第二轮：对照三种架构的 attention 和 loss，手写一个 4×4 causal mask，并手算 BERT 与 CLM 的交叉熵。

第三轮：运行 TinyTransformerLM，观察张量形状和训练 loss，与此前 TinyRNNLM 的 forward 对比。

第四轮：使用未见过的输入验证因果性和模型泛化；理解 ICL、RAG 与微调分别如何改变模型行为。

第五轮：复习 Scaling Laws，计算不同模型的 $ND$ 训练量，理解为什么参数数量不是唯一指标。

完成后应能够不查笔记画出 Encoder-only、Encoder-Decoder、Decoder-only 的信息流，并写出三种典型预训练目标函数。

# 17. 原课件提及的阅读材料

以下是课件中涉及的代表性工作，按主题归纳，供后续查阅。课件中少数论文年份标签可能与正式发表年份不同，此处不依赖其年份进行结论推导，也未另行联网核实版本。

- Sennrich et al.：Neural Machine Translation of Rare Words with Subword Units（BPE）。
- Dai and Le：Semi-supervised Sequence Learning（语言模型预训练）。
- Devlin et al.：BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding。
- Liu et al.：RoBERTa: A Robustly Optimized BERT Pretraining Approach。
- Joshi et al.：SpanBERT: Improving Pre-training by Representing and Predicting Spans。
- Raffel et al.：Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer（T5）。
- Radford et al.：Improving Language Understanding by Generative Pre-Training（GPT-1）；Language Models are Unsupervised Multitask Learners（GPT-2）。
- Brown et al.：Language Models are Few-Shot Learners（GPT-3）。
- Chinchilla：Training Compute-Optimal Large Language Models（算力最优训练）。

---

**本课最终结论：** 预训练是通过可规模化的训练目标在大规模语料中学习神经网络参数的过程。BERT、T5、GPT 的差别可以从信息可见性与预测目标两个角度统一理解；ICL 则展示了固定参数模型利用上下文适配任务的能力。Scaling Laws 为模型、数据、计算预算的配置提供经验依据，但语言建模性能并不自动保证事实正确性、隐私、安全和下游 Agent 的任务成功率。
