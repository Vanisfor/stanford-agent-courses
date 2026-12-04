---
title: "Stanford CS224N 2026 Lecture 10 — RAG and Language Agents 精讲"
course: CS224N
lecture: 10
lecturer: Diyi Yang
tags: [CS224N, RAG, Agent, LLM, Agent-Evaluation]
---

# CS224N Lecture 10：RAG and Language Agents 系统精讲

> **原始资料**：Stanford CS224N/Ling284, Lecture 10: RAG and Language Agents，Diyi Yang，2026 年冬季课件，共 72 页。本文以用户上传的 `cs224n-2026-lecture10-rag-agents.pdf` 为依据，页码均为 PDF 页码。课件中的实验数字属于对应论文和实验设置，不代表当前模型排行榜。
>
> **阅读说明**：各节注明课件范围；标有「补充推导」「工程扩展」「教学示例」的内容是为理解原理和实际开发而增加的，并非课件原文。代码中独立示例与架构伪代码分别标注。数学公式采用 LaTeX，流程图采用 Mermaid，适合 Obsidian 阅读。

## 0. 本讲在整个 CS224N 中的位置

前几讲围绕语言模型的表示、网络结构、预训练、后训练与参数高效微调。本讲把视角从模型内部转向完整的智能系统：一个训练好的模型如何获得外部信息，如何与环境交互，并在反馈中完成任务？

| 课件页码 | 主题 | 核心问题 |
|---|---|---|
| 3–9 | PEFT 回顾 | 如何用少量可训练参数适应新任务？ |
| 10–28 | QA 与 RAG | 如何检索、利用和验证外部知识？ |
| 29–31 | Language Agents | 如何从语言输出走向行动？ |
| 32–43 | Reasoning & Planning | 如何选择行动、修正失败并协作？ |
| 44–52 | Memory | 如何从有限上下文中读写长期经验？ |
| 53–58 | Tool Use | 模型如何学习工具调用？ |
| 59–69 | Agent Data & Evaluation | 如何构建任务、训练轨迹和评测环境？ |
| 70–72 | Coding Agent | 如何实现最小可运行的 Agent 循环？ |

可以将整门课的本讲内容串联为：

```mermaid
flowchart TD
    A[Pretrained LLM] --> B[Post-training / PEFT]
    B --> C[LLM Core]
    C --> D[Retrieval: 获取知识]
    C --> E[Reasoning: 选择下一步]
    C --> F[Memory: 读写经验]
    C --> G[Tools: 执行动作]
    G --> H[Environment]
    H --> I[Observation]
    I --> C
    H --> J[Evaluation: 验证结果]
```

**核心认知**：LLM 是模型；Agent 通常是包含模型、状态、工具执行器、控制逻辑与环境接口的系统。RAG 是一种外部信息获取与生成机制，可以成为 Agent 的一个组件，但并非所有 RAG 都是 Agent，也不是所有 Agent 都需要 RAG。

---

# 1. PEFT 回顾：Adapter 与知识蒸馏（P3–9）

## 1.1 从参数适配到函数适配（P3）

课件从 Function Composition 的视角解释适配：在原有预训练函数基础上组合新的任务相关函数。它不要求把原始模型的所有能力重新学习一遍。

把一层原始网络写作 $f_\theta(x)$，加入任务模块 $f_\phi$ 后，可抽象为函数组合。具体模块放在主网络之前、之后还是残差分支，取决于架构，不能把组合符号直接理解为矩阵逐元素乘法。

## 1.2 Bottleneck Adapter（P4–5）

Adapter 是插入预训练模型内部的小型可训练网络。典型结构是降维、非线性、升维与残差连接。

设输入为 $x\in\mathbb R^d$，瓶颈维度为 $k$，且 $k\ll d$：

$$
W^D\in\mathbb R^{k\times d},\qquad W^U\in\mathbb R^{d\times k}
$$

$$
f_\phi(x)=W^U\sigma(W^Dx),\qquad y=x+f_\phi(x)
$$

以 $d=768,k=64$ 为例：

| 操作 | 输入维度 | 输出维度 |
|---|---|---|
| Down projection | 768 | 64 |
| Activation | 64 | 64 |
| Up projection | 64 | 768 |
| Residual addition | 768 | 768 |

不计偏置，一个 Adapter 的参数量为：

$$
kd+dk=2dk=2\times768\times64=98,304.
$$

若计入两个线性层的 bias，则为 $98,304+64+768=99,136$。P5 的 Transformer 图展示 Adapter 通常放在多头注意力子层与/或 FFN 子层之后。主网络可以冻结，只更新 Adapter。

**教学示例：PyTorch 模块（未包含完整 Transformer 训练）**

```python
import torch
from torch import nn

class Adapter(nn.Module):
    def __init__(self, d_model=768, bottleneck=64):
        super().__init__()
        self.down = nn.Linear(d_model, bottleneck)
        self.act = nn.ReLU()
        self.up = nn.Linear(bottleneck, d_model)

    def forward(self, x):
        return x + self.up(self.act(self.down(x)))

x = torch.randn(2, 10, 768)  # [batch, seq_len, hidden]
y = Adapter()(x)
assert y.shape == x.shape
```

## 1.3 Adapter、Prompt Tuning 与 LoRA 的差异（P6–8，含补充对比）

P6 的 GLUE 九任务实验用不同性能分位数展示 Adapter 以少约两个数量级的可训练参数取得接近全量微调的性能。P8 的比较图显示，实验中的 Prompt Tuning 性能较弱，而 Adapter 更强但增加参数。这不是对所有模型规模和数据集的普遍结论。

| 方法 | 学习什么 | 推理时的典型形态 |
|---|---|---|
| Full fine-tuning | 原模型全部或大量权重 | 更新后的模型 |
| Prompt tuning | 连续可学习的输入向量 | 增加输入软提示 |
| Adapter | 插入层间的小网络 | 额外网络计算 |
| LoRA（上讲衔接） | 低秩权重增量 $BA$ | 某些实现可合并到原权重 |

P7 进一步展示 language adapters：可用 MLM 学习英语、Quechua 等语言相关的变换。这里的思路是将通用参数与语言/任务专用模块分离，不意味着语言能力一定可以完全独立拆解。

## 1.4 Knowledge Distillation（P9）

通过 Teacher–Student 机制，把较强模型的输出分布或任务能力转移给较小模型。P9 还列出 Gist tokens 与 ReFT 等其他高效适配研究。

补充：一种经典蒸馏形式如下（并非 P9 给出的公式）：

$$
p_T=\operatorname{softmax}(z_T/\tau),\quad p_S=\operatorname{softmax}(z_S/\tau)
$$

$$
\mathcal L=\alpha\mathcal L_{CE}+(1-\alpha)\tau^2 D_{KL}(p_T\Vert p_S)
$$

$z_T,z_S$ 是教师与学生 logits；$\tau$ 为温度；$\alpha$ 平衡真实标签监督与教师分布。后面 SWE-smith 使用专家轨迹训练学生模型，具有广义知识迁移的思想，但它的拒绝采样微调并不等同于这里的 soft-logit 蒸馏。

---

# 2. Question Answering 与 Retrieval-Augmented Generation（P10–28）

## 2.1 Reading Comprehension（P10–11）

阅读理解的前提是系统已经拥有相关段落。SQuAD 是课件中的代表性数据集：给定 passage 和 question，从 passage 找到答案。P10 还举出图像问答，说明 QA 的输入不必只限文本。

传统特征方法先构造候选答案 $a_i$，再计算 $\phi(p,q,a_i)\in\mathbb R^d$，用词/二元词组、句法匹配等特征做多分类逻辑回归。

神经抽取式阅读理解则预测起止位置：

$$
C=(c_1,\ldots,c_N),\quad Q=(q_1,\ldots,q_M),\quad 1\le s\le e\le N.
$$

例如：

```text
Context:  The student opened their books .
Index:      1     2       3      4     5   6
Question: What did the student open?
Start = 4, End = 5
Answer = their books
```

补充推导：BERT 可以将 question 与 passage 拼接编码，再用两个线性分类头产生 start 和 end logits。若每个上下文位置表示为 $h_i\in\mathbb R^d$：

$$
p_s(i)=\operatorname{softmax}_i(w_s^Th_i),\qquad p_e(i)=\operatorname{softmax}_i(w_e^Th_i).
$$

$$
\mathcal L=-\log p_s(s^*)-\log p_e(e^*).
$$

预测时在合法范围内选择得分最高的 span，并排除问题、特殊 token 或 padding。抽取式模型受限于原文片段，而生成式模型可以综合多段证据产生新的答案字符串。

## 2.2 Open-domain QA（P12）

这里不再提供已知 passage。系统只拥有大型文档集合，需要先确定去哪里找答案。

| 任务 | 已知输入 | 系统职责 |
|---|---|---|
| Reading comprehension | Q + passage | 从段落回答 |
| Open-domain QA | Q + 大规模文档集合 | 找段落再回答 |
| Closed-domain QA | 特定领域问题与相应知识范围 | 在限定领域回答 |

Open-domain/closed-domain 指问题领域，open-book/closed-book 则指是否有外部证据，两组概念不能混用。

## 2.3 Retriever–Reader Framework（P13–15）

P13 的 DrQA（Chen et al., 2017）例子先从 Wikipedia 找到包含答案的文档，再由 reader 读取并回答。P15 给出抽象框架：

$$
\mathcal D=\{D_1,\ldots,D_N\}
$$

$$
f(\mathcal D,Q)\rightarrow P_1,\ldots,P_K
$$

$$
g(Q,\{P_1,\ldots,P_K\})\rightarrow A.
$$

- $\mathcal D$：文档库；$N$：文档数量。
- $Q$：用户问题；$K$：保留的候选段落数量。
- $f$：检索器；$g$：阅读器或生成器；$A$：最终答案。

课件先介绍固定 TF-IDF 稀疏检索器，reader 则可用 SQuAD 训练的神经网络，也可以使用零样本 LLM。早期 Retriever–Reader 不必是生成式系统；RAG 将这一路线与生成模型结合。

P14 提出检索的两个重要优势：

- **Dynamic**：更新知识库不需要为了每条新知识重新训练模型。
- **Interpretable**：系统可输出文档指针，供人验证答案。

但检索并不保证正确，引用也可能不支持对应结论（P27–28）。

## 2.4 RAG 的概率视角（P16，补充公式）

P16 的 RAG 图包含 Query Encoder、Non-Parametric Retriever、Document Index、Parametric Generator，并展示端到端训练与文档边缘化。原始 RAG 论文常区分 RAG-Sequence 与 RAG-Token。

令 $x$ 是输入问题，$z$ 是检索文档，$y=(y_1,\ldots,y_T)$ 是答案，$p_\eta(z\mid x)$ 是 retriever 对文档的概率，$p_\theta$ 是生成器。RAG-Sequence 可写为：

$$
p(y\mid x)\approx\sum_{z\in\operatorname{TopK}(x)}p_\eta(z\mid x)\prod_{t=1}^T p_\theta(y_t\mid x,z,y_{<t}).
$$

它对潜在文档的序列级概率进行加权求和。RAG-Token 则在每个 token 位置边缘化文档：

$$
p(y\mid x)\approx\prod_{t=1}^T\sum_{z\in\operatorname{TopK}(x)}p_\eta(z\mid x)p_\theta(y_t\mid x,z,y_{<t}).
$$

例如两篇文档的权重是 0.7 和 0.3，条件答案概率为 0.8 和 0.2，则序列级混合概率为 $0.7\times0.8+0.3\times0.2=0.62$（简化例，权重已归一）。

**注意**：很多工程 RAG 只是检索文档后拼进 prompt，由现成 LLM 一次生成。这与原始论文的概率边缘化及联合训练不是同一个具体实现，但仍属于广义 RAG。P16 同时提到 REALM、DPR、ORQA。

## 2.5 不同类型的 Retriever（P17–18）

课件列出 BM25、DPR/Sentence Vectors、ColBERT。关键区别在于 query 与 passage 何时发生交互。

### 2.5.1 TF-IDF 与 BM25（稀疏检索，补充推导）

TF-IDF 的思路是：某词在当前文档中出现得多，同时在全库中比较罕见，那么它更可能是有区分度的检索信号。

$$
\operatorname{TFIDF}(t,d)=\operatorname{TF}(t,d)\operatorname{IDF}(t)
$$

BM25 在词频贡献上加入饱和效应，并进行文档长度归一。常见公式为：

$$
\operatorname{BM25}(q,d)=\sum_{t\in q}\operatorname{IDF}(t)
\frac{f(t,d)(k_1+1)}{f(t,d)+k_1(1-b+b\frac{|d|}{\operatorname{avgdl}})}.
$$

其中一种非负 IDF 形式为：

$$
\operatorname{IDF}(t)=\log\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right).
$$

| 符号 | 含义 |
|---|---|
| $f(t,d)$ | term 在当前文档出现次数 |
| $N$ | 文档总数 |
| $n_t$ | 包含 term 的文档数 |
| $|d|$ | 当前文档长度 |
| avgdl | 平均文档长度 |
| $k_1$ | 词频饱和程度 |
| $b$ | 文档长度归一强度 |

手算：假设某 term 的 IDF=2，$k_1=1.2,b=0.75$，文档长度等于平均长度，出现 1 次，贡献为 $2\times2.2/(1+1.2)=2$；出现 3 次，贡献为 $2\times6.6/4.2\approx3.14$。出现次数变三倍，贡献不是三倍，这就是 saturation。

BM25 擅长精确关键词、型号、错误码、函数名等；对同义词和语义改写可能失效。分词、字段、语言分析器等都会影响结果。

### 2.5.2 Dense Retrieval / Dual Encoder（P17–20）

将 query 和 passage 分别编码为稠密向量：

$$
h_q=E_q(q)\in\mathbb R^d,\qquad h_p=E_p(p)\in\mathbb R^d
$$

$$
s(q,p)=h_q^Th_p.
$$

P20 中 DPR 使用两个 BERT encoder。在线检索时只需要计算 query embedding，再与预先建立索引的 passage embeddings 比较。若向量均 L2 归一化，点积等于 cosine similarity；否则不相等。

例如 $h_q=[0.8,0.6]$，$h_{p1}=[1,0]$，$h_{p2}=[0,1]$，则两个点积分别为 0.8 和 0.6，排序是 $p_1>p_2$。实际向量维度往往更高，语义由训练目标和数据决定。

对 $N$ 个 passage 直接精确计算点积，单次查询复杂度约为 $O(Nd)$；大规模系统往往使用 ANN 索引换取速度，索引参数会影响召回率。P19 提及英文 Wikipedia 有约 2100 万个段落，说明规模是关键挑战。

### 2.5.3 Cross-Encoder 与 ColBERT（P18，补充公式）

Cross-Encoder 将 query 与文档共同输入模型：

$$
s(q,p)=f_\theta([q; p]).
$$

充分的 token 交互可以提升相关性判断，但无法提前计算一个与 query 无关的最终文档分数。通常把它用在少量候选上做 reranking，而非逐一打分整个文档库。

ColBERT 采用 late interaction：query 与文档先分别编码为 token vectors，再比较 token 级相似度。典型 MaxSim：

$$
s(q,d)=\sum_{i=1}^{m}\max_{1\le j\le n} q_i^Td_j.
$$

如果相似度矩阵为：

$$
S=\begin{bmatrix}0.9&0.2&0.1\\0.3&0.8&0.4\end{bmatrix},
$$

每个 query token 取自己的最大匹配值，再求和，结果为 $0.9+0.8=1.7$。这保留了比单个文档向量更细粒度的匹配，同时可预计算文档 token vectors。代价包括更大的索引和较复杂的交互计算。

| 检索器 | 表示 | 文档表示能否预计算 | 典型使用位置 |
|---|---|---|---|
| BM25 | 稀疏词项 | 是（倒排索引） | 第一阶段召回 |
| Dual Encoder / DPR | 单个向量 | 是 | 第一阶段召回 |
| ColBERT | 多 token 向量 | 是 | 检索或重排 |
| Cross-Encoder | 联合编码 | 无法预计算最终联合分数 | 小范围重排 |

P18 的架构图还区分早期交互与 all-to-all interaction。速度比较是典型趋势，实际延迟取决于索引、模型大小、候选数和硬件。

## 2.6 如何训练 DPR？（P19–20，补充推导与代码）

P19 说明 reader 与 retriever 可以联合训练；P20 说明也可以用 QA 数据构造独立 retriever 的训练数据。常见做法是将含答案的相关 passage 当正例，将无关或难区分的 passages 当负例。

一个训练样本：$(q,p^+,p_1^-,\ldots,p_n^-)$。

$$
\mathcal L=-\log\frac{\exp(s(q,p^+))}{\exp(s(q,p^+))+\sum_{j=1}^n\exp(s(q,p_j^-))}.
$$

这个目标和 Lecture 2 学习过的词向量训练都在学习相似度：提高正样本分数、降低负样本分数。但这里通常采用候选间 softmax 对比损失，不是 Word2Vec 的独立 sigmoid 负采样损失。

### 手算示例

假设正例得分 2，两个负例得分 1 和 0：

$$
p^+=\frac{e^2}{e^2+e^1+e^0}\approx0.6652,
\quad\mathcal L\approx0.4076.
$$

如果正例得分提高到 4，其他不变，$p^+\approx0.9362$，loss 约 0.0659。

### PyTorch：in-batch negatives（独立可运行示例）

```python
import torch
import torch.nn.functional as F

def dpr_loss(query_embeddings, passage_embeddings):
    # 每行 q_i 对应同一行 p_i 为正例；其他行 p_j 为负例
    B = query_embeddings.shape[0]
    scores = query_embeddings @ passage_embeddings.T  # [B, B]
    targets = torch.arange(B, device=scores.device)   # [B]
    return F.cross_entropy(scores, targets)

def main():
    q = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
    p = torch.tensor([[2., 0.], [0., 2.]], requires_grad=True)
    loss = dpr_loss(q, p)
    loss.backward()
    print(loss.item())  # 约 0.1269
    print(q.grad)

if __name__ == "__main__":
    main()
```

如果 batch size 是 32，单个 query 有 1 个正例和 31 个批内负例。实际训练还会使用 BM25 找出的 hard negatives 等；若其他 query 的正例也是当前问题的正确证据，就会产生 false negative，需要数据清洗或多正例设计。

P20 图展示 DPR 随训练数据增加的 top-k retrieval accuracy 提升；图中少量 QA 对训练的 DPR 已在部分 k 上接近或优于 BM25。不能从这张历史实验图推出 dense 在所有数据上都比 BM25 好。

## 2.7 Fusion-in-Decoder（FiD）（P21）

课件介绍 FiD = DPR + T5。和先将所有 passage 拼成一个大输入不同，FiD 对每个 question + passage 独立编码：

$$
H_i=\operatorname{Encoder}([q;p_i]),\qquad H=[H_1;\ldots;H_K].
$$

Decoder 通过 cross-attention 访问拼接后的表示：

$$
p(y\mid q,p_1,\ldots,p_K)=\prod_t p(y_t\mid y_{<t},H).
$$

假设 5 篇段落各自加上 question 后长度 128，hidden size 为 768，编码器分别生成 5 个 $[128,768]$ 表示；拼接后为 $[640,768]$，decoder 可以访问所有 passage 的表示。

P21 表中的历史结果：在 NaturalQuestions 上，FiD-base 为 48.2、FiD-large 为 51.4，而 DPR 为 41.5、RAG 为 44.5。该表用于说明生成式 reader 可以受益于多段检索，不应作为现代系统性能标准；本讲重点不是记住该表数字。

FiD 与现代 decoder-only RAG 的差异：前者使用 encoder–decoder 架构分别编码 passages，后者通常将文本放入同一 token 序列，通过 causal self-attention 生成答案。FiD 仍会受到候选数量、计算量以及证据质量的限制。

## 2.8 为什么不是检索越多越好？（P22–24）

P22 提出一个直觉：只传 1 篇文章容易漏掉证据，那为什么不传几十篇？P23 引用 Liu et al. 的长上下文实验：在其余段落均不相关时，把唯一相关文档放在不同位置，模型表现会发生变化，往往中部位置最弱。这是 Lost in the Middle 现象。

P23 的历史实验中，最佳 closed-book GPT-3.5-Turbo 约 56%，只提供正确文档的 oracle 约 88.5%。图表不是说长上下文模型永远只能达到这些数字，而是说明「包含答案」和「成功使用答案」是两件事。

P24：随着候选文档数增加，retriever recall 逐步接近 90%，但图中的 RAG 表现约在 10–20 个文档后较快饱和。

$$
\text{Retrieval success}\not\Rightarrow\text{Generation success}.
$$

原因包括无关内容干扰、证据位置、冲突信息、token 预算、模型证据整合能力。增加 top-k 可能提升 recall 却降低精确性、延迟与成本表现。

**工程扩展：两阶段/多阶段检索**

```mermaid
flowchart LR
    Q[Query] --> S[BM25]
    Q --> D[Dense Search]
    S --> F[Rank Fusion]
    D --> F
    F --> R[Reranker]
    R --> C[Deduplicate / Select / Pack]
    C --> L[LLM with Evidence]
    L --> V[Verify Answer and Citations]
```

推荐把召回候选数量与最终传给 LLM 的数量分开调参。例如 first-stage 各取 50 个、融合后取 30、重排后选 5–10 个仅为实验起点，不是固定最佳值。针对文档长度、模型、问题复杂度进行消融实验。

### RRF：Reciprocal Rank Fusion（工程扩展，课件未展开）

BM25 分数和向量分数不一定同尺度，可直接使用名次融合：

$$
\operatorname{RRF}(d)=\sum_{r\in\mathcal R}\frac{1}{c+\operatorname{rank}_r(d)}.
$$

假设 $c=60$，D1 在 BM25 第 1、dense 第 3，则 RRF 约 0.03227；D2 在 BM25 第 2、dense 第 1，则约 0.03252。D2 略领先。不在某路候选列表的文档，该路贡献为 0。$c$ 是超参数。

RRF 负责融合排名，reranker 负责更细粒度判断语义相关性，两者不是同一个模块。

## 2.9 Web Search、RARR 与引用幻觉（P25–28）

P25 举出带网页搜索与引用的语言模型系统。P26 的 RARR（Research and Revise）进一步强调生成后核查：

1. 从已有回答生成需要核实的问题。
2. 检索外部证据，并判断证据与原文是否一致。
3. 若存在矛盾，使用编辑模型修改原文。
4. 选取证据片段形成 attribution report。

这不同于单纯先检索再生成，也不同于只让模型自我批评；它以外部证据作为修订依据。

P28 的历史评估表展示四个当时的搜索生成系统的平均 perceived utility 4.50/5、fluency 4.48/5，但 citation precision 平均仅 74.5%，citation recall 平均 51.5%。

| 系统（课件中的历史实验） | Citation Precision | Citation Recall |
|---|---:|---:|
| Bing Chat | 89.5% | 58.7% |
| NeevaAI | 72.0% | 67.6% |
| perplexity.ai | 72.7% | 68.7% |
| YouChat | 63.6% | 11.1% |

引用存在不等于引用支持结论。教学简化定义：

$$
\text{Citation Precision}=\frac{\#\text{支持所关联陈述的引用}}{\#\text{引用}}
$$

$$
\text{Citation Recall}=\frac{\#\text{获得充分引用支持的需证据陈述}}{\#\text{需证据陈述}}
$$

具体研究可能有更细的句子级/多引用判定规则。例：回答 10 个需支持的事实，6 个得到充分支持，输出 8 条引用，其中 6 条支持对应陈述，则在简化计数下 recall=60%，precision=75%。

**工程扩展**：让 LLM 只选择真实 evidence IDs；服务端验证 ID、权限和来源定位；再验证 claim 是否由该证据蕴含。前一步避免伪造链接，后一步避免「真实链接但不支持陈述」。遇到证据不足时，应明确说明而非补造引用。

---

# 3. Language Agents：从语言到行动（P29–31）

## 3.1 LLM 与 Agent 有何不同？

P29 把 LLM 描述为给定输入预测文本输出，而 Agent 基于来自环境的 observations 执行 actions。课件也明确指出 Agent 和 agentic 的定义仍有争议，因此这里关注核心组件，不强行设定唯一界限。

```mermaid
flowchart LR
    U[Task / Goal] --> A[Agent: LLM + Controller]
    M[Memory] <--> A
    A --> T[Tools / Actions]
    T --> E[Environment]
    E --> O[Observations]
    O --> A
    A --> F[Final Response]
```

P30–31 的架构图包含 LLM Core、Planning & Reasoning、Memory、Tools、Environment。环境既可以是 OS、浏览器、游戏、机器人，也可以是数据库。动作包括工具调用、交互和给用户响应。该图是概念图，不是必须依次实现的固定流程。

| 模块 | 负责什么 | 示例 |
|---|---|---|
| LLM Core | 根据上下文提出下一步 | 选择搜索/总结 |
| Reasoning & Planning | 分解任务、选择动作、纠错 | ReAct、Reflexion |
| Memory | 保存和检索信息、经验、技能 | 历史记录、skill library |
| Tools | 提供外部能力 | 搜索、SQL、文件读取 |
| Environment | 工具作用与反馈的对象 | Git 仓库、网站、DB |
| Controller（工程扩展） | 执行、终止、预算、权限、状态流转 | Python loop、StateGraph |

## 3.2 Agent 的数学抽象（补充）

将隐藏的真实环境状态记为 $s_t$，系统观察为 $o_t$，动作是 $a_t$，历史/记忆是 $h_t$，任务为 $g$：

$$
a_t\sim\pi_\theta(a\mid g,o_t,h_t),\qquad s_{t+1}\sim P(s'\mid s_t,a_t).
$$

Agent 接受新观察、更新历史，然后选择下一步，直至目标完成或预算耗尽。这是借用序贯决策视角的简化表达，不代表所有 LLM Agent 都使用 RL 训练。很多 Agent 直接使用预训练/后训练模型和外部控制器。

| 系统 | 典型行为 |
|---|---|
| 普通 LLM | 输入 → 文本输出 |
| 固定 RAG | 检索 → 生成 |
| 有条件的 Agentic RAG | 根据证据状态决定是否重新检索、改写或回答 |
| Coding Agent | 自适应地读文件、修改、运行测试、继续修复 |

关键不在于用了几个模型，也不在于代码是否使用某种 Agent 框架，而在于模型/系统是否能根据观察改变行动，并形成任务相关的交互闭环。固定 workflow 与 agentic 系统之间存在连续谱。

---

# 4. Reasoning & Planning（P32–43）

## 4.1 推理为什么重要？（P32–34）

课件区分人类思维过程、LLM 模拟部分推理过程的中间生成，以及 Agent 的内部行动。可见的解释文本不是人类认知过程的直接等价物，也不能保证真实、正确。

P34 的做饭例子：发现盐没有了，系统不是机械地停止，而是结合目标（菜需要咸味）寻找酱油，看到柜子后打开柜子。推理能够帮助解决 observation → action 映射，提升泛化，并使动作与目标更一致，但并不自动保证安全对齐。

### CoT：Chain-of-Thought

传统直接回答一次生成答案；CoT 利用中间步骤连接问题与答案。例如三种商品单价及数量先分别相乘再求和。适合多步逻辑，但仅依赖模型内部知识时，错误前提也可能被逐步放大。课件 P35 用 Apple Remote 问题展示：直接回答和只进行推理的回答都失败，因为后者错误地假设初始目标程序是 Apple TV。

## 4.2 ReAct：Reason + Act（P35–37）

ReAct 将推理与外部动作交替执行，以新观察修正下一步。

P36 的例子：问题询问 Apple Remote 最初控制的程序，还能用什么设备操作。系统先查 Apple Remote 得到 Front Row，再查 Front Row 遇到歧义，改查 Front Row (software)，最终找到 keyboard function keys。重点不在于记住设备，而在于第一次查找失败后可以重新确定实体和查询词。

| Step | 状态/目标简述 | Action | Observation |
|---|---|---|---|
| 1 | 确定原程序 | Search Apple Remote | Front Row |
| 2 | 查询控制方式 | Search Front Row | 歧义/未找到 |
| 3 | 消除实体歧义 | Search Front Row (software) | 键盘功能键 |
| 4 | 证据已足够 | Finish | 最终答案 |

```mermaid
flowchart TD
    A[User Goal] --> B[Decide Next Action]
    B --> C{Finish?}
    C -- Yes --> D[Final Answer]
    C -- No --> E[Execute Tool]
    E --> F[Observation / Error]
    F --> B
```

课件 P37 的历史结果如下：

| 方法 | HotpotQA EM | FEVER Accuracy |
|---|---:|---:|
| Standard | 28.7 | 57.1 |
| CoT | 29.4 | 56.3 |
| CoT-SC | 33.4 | 60.4 |
| Act | 25.7 | 58.9 |
| ReAct | 27.4 | 60.9 |
| CoT-SC → ReAct | 34.2 | 64.6 |
| ReAct → CoT-SC | 35.1 | 62.0 |

在该实验里 ReAct 优于 Act，但在 HotpotQA 上单独 ReAct 低于 CoT；组合方法取得更高成绩。图下的错误分析还显示 ReAct 幻觉类失败较少，却有检索错误和推理错误。**因此 ReAct 可以缓解部分幻觉，不能保证比 CoT 全面更强或零幻觉。**

工程中不要求模型输出详细私有推理，只需要记录可验证的行动摘要、选择的工具、参数、结果以及最终证据。

## 4.3 Self-Consistency（P38）

使用 CoT prompt 多次采样多条解题路径，然后聚合最终答案。若采样 $M$ 条结果：

$$
\hat a=\arg\max_a\sum_{i=1}^M\mathbf1(a_i=a).
$$

例如五条路径得到 `[18, 14, 18, 26, 18]`，多数答案为 18。

注意：Self-Consistency 不是把不同答案求平均；多数答案也不一定正确。对于开放式答案，需做答案归一、等价判断或验证。多次调用还会提高成本和延迟。P38 的鸡蛋题展示了单条路径错误而多路径聚合正确的情形。

## 4.4 Reflexion（P39–40）

Reflexion 通过自然语言反馈强化后续决策。课件图将系统划分为 Actor、Evaluator、Self-reflection、短期 trajectory 与长期 experience memory。

```mermaid
flowchart TD
    A[Actor] --> B[Execute Task]
    B --> C[Trajectory + Outcome]
    C --> D[Evaluator]
    D --> E{Success?}
    E -- Yes --> F[Finish]
    E -- No --> G[Reflection]
    G --> H[Experience Memory]
    H --> A
```

假设 Coding Agent 修复一个 bug 后测试失败：

- Actor 提交修改并运行测试。
- Evaluator 确认边界条件仍未通过。
- Reflection 保存一条可验证的经验，例如「修复空列表输入前，先查看边界测试」。
- 后续运行时检索该经验，并用新的轨迹验证。

P40 ALFWorld 图表显示 ReAct + Reflexion 在多轮试验中成功率高于 ReAct-only，幻觉和低效规划有所减少。不是所有反思都正确，应防止把一次失败归因错误永久存入记忆。

**Reflexion vs RL（重要）**：经典 Reflexion 主要更新文本经验，而不是对 LLM 权重进行梯度更新。P39 标题中的 reinforce 是语言反馈意义上的强化，不等同于 PPO、GRPO 等参数优化算法。若后续把轨迹作为训练样本更新权重，那是另一层训练过程。

## 4.5 Multi-agent Debate（P41–42）

多个 Agent 独立回答并互相检查，再修改答案。课件珠宝题：钻石 175，红宝石比钻石少 35 即 140，祖母绿为红宝石两倍即 280，总数为 595。错误 Agent 把「少 35」重复用于祖母绿计算，另一 Agent 给出正确结果。

Debate 的意义是发现独立推理中的漏洞，但 Agent 可能共享训练偏差、互相附和或传播错误。只有不同提示、模型或证据真正带来互补信息时，增加 Agent 数量才可能值得。

| 方法 | 反馈来自何处 | 何时修订 |
|---|---|---|
| Self-Consistency | 多个独立采样答案 | 最终聚合 |
| ReAct | 外部工具/环境 | 每一步 |
| Reflexion | 任务结果与总结的经验 | 跨尝试或任务 |
| Debate | 其他 Agent 的候选与批评 | 多轮互评 |

## 4.6 Orchestrator（P43）

P43 介绍 Magentic-One 风格的协调器。图中 Orchestrator 动态规划任务，调度 FileSurfer、Coder、ComputerTerminal、WebSurfer 等角色，让各自结果成为后续工作的输入。

教学抽象：

```text
Orchestrator: 分解任务 / 维护进度 / 检查停滞
    ├─ File agent: 读取文件、提取信息
    ├─ Web agent: 搜索网页、获取资料
    ├─ Coding agent: 编写和修改代码
    └─ Execution agent: 执行、返回结果
```

工程扩展：多 Agent 的难点不是简单地启动多个模型，而是定义任务契约、共享状态、依赖顺序、结果验证、并发冲突、失败恢复和终止条件。如果一个 Agent 加几个明确工具就能完成任务，不必强行上多 Agent。

---
# 5. Memory：Agent 的记忆系统（P44–52）

## 5.1 三种记忆（P44–45）

课件根据记忆的**内容**划分，而不是根据保存多久划分。这是从人类长期记忆系统借用的分类。

| Memory | 存储内容 | 示例 | 回答的问题 |
|---|---|---|---|
| Episodic memory（情景记忆） | 具体经历与事件 | 昨天执行了什么任务、测试为什么失败 | What happened? |
| Semantic memory（语义记忆） | 知识、事实与抽象规律 | 项目使用 PostgreSQL、某 API 的约束 | What do I know? |
| Procedural memory（程序性记忆） | 技能与操作方法 | 如何修复迁移、如何执行数据清洗 | How do I do it? |

短期/长期是保存时长与生命周期的另一种划分。比如一条短期工具结果可以是 episodic 信息，一条持久化的历史任务记录也是 episodic 信息。

需要区分 memory、context 和 model parameters：

- Context：本次模型推理可访问的输入 token。
- External memory：持久化在外部的数据，必要时检索并放入 context。
- Model parameters：训练得到的权重；外部记忆更新通常不修改模型权重。

Agent 不需要把所有历史消息永远塞进上下文。核心是选择在什么时间、用什么策略读写哪些信息。

## 5.2 Generative Agents（P46–49）

P46 使用模拟小镇中的虚拟人物日常活动举例。P47 说明，完整事件流无法总是保存在有限 context window 中，即便能放进去，模型也可能忽略相关事件。

该系统的 memory stream 收集环境观察，通过 retrieve 提取相关记忆；plan 和 reflect 还会产生新的记忆，影响后续行动。

### Episodic Memory（P48）

写入方式：append-only event stream。读取方式：基于启发式评分检索。

教学抽象（依据 P48 图中的三种评分因素）：

$$
S(m,q)=\alpha_r R(m)+\alpha_i I(m)+\alpha_s\operatorname{sim}(m,q).
$$

- Recency：记忆是否近期发生或访问（具体时间定义取决于实现）。
- Importance：该事件的重要程度。
- Relevance：和当前任务或查询的语义相关性。

三项可以先归一化，权重为超参数。一个简单的 recency 实现是 $R(m)=\gamma^{\Delta t}$，其中 $0<\gamma<1$，$\Delta t$ 以约定时间单位计。较旧事件得分自然衰减，但不能因此自动忽略所有重要历史信息。

例如当前用户询问「项目上次部署为什么失败」：

| 记忆 | Recency | Importance | Relevance | 等权和 |
|---|---:|---:|---:|---:|
| 昨天改 README | 0.95 | 0.20 | 0.10 | 1.25 |
| 上周迁移失败 | 0.55 | 0.95 | 0.98 | 2.48 |
| 今天调整头像 | 1.00 | 0.30 | 0.05 | 1.35 |

即便迁移失败不是最新记录，它仍因重要性与相关性得到最高分。

### Semantic Memory（P49）

写入方式：LLM 对多个事件进行归纳；读取方式：retrieval。

原始观察：某人物长期在图书馆阅读、整理笔记、与其他人讨论研究。P49 通过分层 reflection 将事件提炼为较高层的知识，例如该人物投入研究工作。

项目中可类似地将多次记录提炼为「数据库宿主机端口为 5433」这样的事实，但必须保存证据、时间与作用范围，并允许后续配置变化覆盖旧信息。归纳结果不是天然事实，记忆可能失真、过时或冲突。

## 5.3 Procedural Memory：Voyager（P50）

Voyager 是 Minecraft Agent 的代表性研究。课件图展示三个组件：Automatic Curriculum、Iterative Prompting Mechanism、Skill Library。

流程：

1. 自动课程根据探索进展提出新目标。
2. 从技能库检索相关 code-based skills。
3. LLM 根据环境和目标生成代码并执行。
4. 利用执行反馈和错误修订代码。
5. 自验证通过后，将新技能加入技能库。

例如挖木头、制作工作台、制作石剑、战斗等行为，可以逐渐组合为更复杂任务。写入的是可执行代码技能，读取使用 embedding retrieval。

**工程扩展：Skills 与 Tools**

Tool 提供执行能力，如 `run_command`、`query_db`；Skill 提供完成某类任务的方法、流程、约束或可复用实现。现代系统中的 `SKILL.md` 与 Voyager 的代码技能不完全相同，但都体现程序性知识复用的思想。

例如一个数据分析 Agent 的 skill 可规定：检查 schema → 明确统计口径 → 执行 SQL → 验证结果 → 生成报告。实际 SQL 调用由工具执行。技能应有适用条件、版本与验证方式，不能将任意历史成功代码无条件复用。

## 5.4 MemGPT：借鉴操作系统的虚拟上下文管理（P51–52）

MemGPT 借鉴 OS 虚拟内存：有限的 LLM context 类似主存，外部存储类似更大容量的后备存储（只是类比，不等同于真正的硬件分页）。

P51 的架构图包含：

| 组件 | 作用 |
|---|---|
| System Instructions | 静态只读指令 |
| Working Context | 可通过函数修改的当前工作记忆 |
| FIFO Queue | 管理近期消息与事件 |
| Output Buffer | 当前生成输出 |
| Queue Manager | 管理消息与上下文容量 |
| Function Executor | 执行对外部存储及工作记忆的读写 |
| Recall Storage | 保存可召回的对话/历史记录 |
| Archival Storage | 保存更长期的外部知识与档案 |

Agent 通过函数调用主动读写外部数据、调整自己的 context，并选择何时返回用户响应。

P52 Deep Memory Retrieval 历史实验：

| 模型 | Accuracy | ROUGE-L (R) |
|---|---:|---:|
| GPT-3.5 Turbo | 38.7% | 0.394 |
| + MemGPT | 66.9% | 0.629 |
| GPT-4 | 32.1% | 0.296 |
| + MemGPT | 92.5% | 0.814 |
| GPT-4 Turbo | 35.3% | 0.359 |
| + MemGPT | 93.4% | 0.827 |

右图在对应的实验范围内，MemGPT 随检索文档数量增加仍维持相对稳定的结果，而直接将更多文档送进模型可能出现下降。这不意味着 MemGPT 对任何上下文长度和任何任务都不敏感。

### 工程扩展：ContextAssembler

可用如下方式理解上下文构建器：

```text
Context budget
    ├── 系统约束与工具描述
    ├── 当前用户任务
    ├── 当前任务状态 / 进度摘要
    ├── 近期必要对话
    ├── 检索到的外部知识
    ├── 与当前任务相关的长期记忆 / skills
    └── 预留输出 token
```

必须保证总 token 预算，同时保护高优先级指令、当前问题及证据。过长工具结果可分页、按需读取或有来源地摘要。记忆存储不能替代权限控制；跨用户数据应隔离，长期记忆应支持删除、更新和审计。

---

# 6. Tool Use：LLM 如何学会使用工具（P53–58）

## 6.1 工具调用到底是什么？（P53，工程扩展）

LLM 本身的基本输出仍然是 token。即使模型输出了结构化工具调用，也需要宿主系统解析、验证、执行，并将观察反馈给模型。

```mermaid
sequenceDiagram
    participant L as LLM
    participant H as Agent Host
    participant T as Tool
    L->>H: Tool call (name, arguments)
    H->>H: Validate schema / authorization
    H->>T: Execute
    T-->>H: Result or error
    H-->>L: Tool observation
    L-->>H: Next call or final answer
```

例如模型输出 `{ "name": "calculate", "arguments": {"x": 400, "y": 1400} }`，真正计算比例的是宿主调用的函数，不是 JSON 本身。模型可以在收到 `0.285714...` 后回答约 28.6%。

需要分清模型的工具选择能力、API/协议的表达格式、宿主的执行能力。这三者不能混为一谈。MCP 是工具/资源等与宿主交互的协议体系（工程补充），不是一种训练算法，也不会自动让模型学会正确使用工具。

## 6.2 ToolkenGPT（P54）

ToolkenGPT 把每个工具表示成一个可学习 embedding 的特殊 token，即 toolken。模型生成该 token 时，从普通语言生成模式切换到工具调用模式，补全参数、执行工具，再把结果带回文本生成过程。

P54 图中数学例子：一个 64×48 的长方形要分成尽可能大的正方形，先调用 GCD(64,48)=16 得边长，再调用 square(16)=256 得面积。

补充抽象：设 hidden state 是 $h_t$，词表扩展为 $V'=V\cup V_{tool}$：

$$
p(v\mid h_t)=\frac{\exp(e_v^Th_t)}{\sum_{u\in V'}\exp(e_u^Th_t)}.
$$

这里仅用于说明工具 token 可以与普通词 token 一起被打分，具体训练参数与架构以原研究为准。工具名称被选中，不等于参数一定有效，更不等于调用一定成功。

## 6.3 Toolformer（P55–57）

Toolformer 研究如何用自监督信号训练模型决定何时调用 API、选哪个 API、给什么参数以及如何使用结果。课件列举计算器、QA、搜索、翻译与日历等工具。

### 为什么叫自监督？

不需要人工逐条标记「这里应该调用计算器」。通过少量 demonstrations，让模型在大量普通文本中提出候选 API 调用，再用语言模型 loss 筛选哪些结果对预测后续 token 真有帮助。

P56 的数据构建流程：

```mermaid
flowchart LR
    A[Raw text x] --> B[Sample candidate calls]
    B --> C[Execute calls]
    C --> D[Filter by next-token loss]
    D --> E[Interleave retained calls]
    E --> F[Fine-tune LM on augmented text]
```

P56 举例，文本后面要预测 Pittsburgh 的别名 Steel City。问「Pittsburgh 的别名是什么」得到 Steel City，可明显降低后续 token 的预测难度；询问其所在国家得到 United States，通常不提供该处需要的信息。

### Loss 筛选（补充推导）

在候选位置 $i$，定义：

- $L_i(\epsilon)$：不调用工具时的后续 token loss。
- $L_i(c)$：插入调用本身、不附带返回值时的 loss。
- $L_i(c\to r)$：插入调用与返回值后的 loss。

课件图中保留能降低损失的调用。简化写成：

$$
\Delta L=\min(L_i(\epsilon),L_i(c))-L_i(c\to r).
$$

当 $\Delta L$ 达到设定阈值时保留调用。原论文还包含对后续 token loss 的具体加权等实现细节，课件并未完整展开。

手算：无调用 loss 为 2.1，仅插入调用 loss 为 1.9，有返回值 loss 为 0.7，则改善为 $1.9-0.7=1.2$。若阈值为 0.5，该调用保留。

注意这类优化主要衡量语言预测收益，不直接保证工具调用安全、任务成功或事实正确。

P57 的历史结果举例：Toolformer 启用工具后 SQuAD 33.8、Google-RE 11.5、T-REx 53.5；禁用工具时分别为 22.1、6.3、34.9。展示了外部工具对部分知识任务的价值。另一个表中 Toolformer 的 TriviaQA 48.8，低于 GPT-3 (175B) 的 65.9，不能概括为所有任务都胜过更大模型。

## 6.4 Gorilla（P58）

Gorilla 关注大规模 API 调用。利用 self-instruct 生成 instruction–API pairs，再微调 LLaMA。P58 图同时展示 API 数据库及 retriever 辅助 API 选择。

区别：Toolformer 从原始文本中发现有用调用；Gorilla 从 API 文档与指令构造调用监督；ToolkenGPT 则学习工具 token 表示。三者均不等于单纯把 API schema 放进 prompt。

| 方案 | 核心训练思想 | 学到什么 |
|---|---|---|
| ToolkenGPT | 工具 token 的 embedding | 何时触发对应工具 |
| Toolformer | 候选调用执行 + loss 筛选 | 调用时机、参数、使用返回值 |
| Gorilla | 指令–API 配对 SFT | 对大量 API 的选择与调用 |
| 工程 Function Calling | schema + 现成工具型 LLM | 不必自行训练；由宿主执行 |

**工程扩展**：如果可用的现成模型已具备所需工具能力，先做调用准确率和任务成功率基线；只有在明确存在领域特定工具使用缺陷、且有足够训练/验证数据时，再考虑训练模型。工具数量很大时也可以先检索相关工具描述，降低 context 占用和选择难度。

---

# 7. Agent Applications、Data & Evaluation（P59–69）

## 7.1 按环境划分 Agent（P59–63）

课件将应用分为 digital world 与 physical world。重点区分 environment、observation space、action space，而不是只看所使用的 LLM。

| Agent 类型 | Environment | Observation space | Action space | 课件示例 |
|---|---|---|---|---|
| Coding Agent | Repo、文件系统、IDE | 代码、测试输出、错误、提交记录 | 读写文件、搜索、执行测试 | SWE-bench |
| Web/App Agent | 浏览器或应用 | DOM、HTML、截图、历史动作 | click、type、scroll、drag | Mind2Web、WebArena |
| Computer Use Agent | 桌面 OS | 截图、可访问性树、历史动作 | 鼠标、键盘、快捷键 | OSWorld、OpenAI Universe |
| Gaming Agent | 游戏世界 | 游戏状态、画面、事件 | 游戏动作或代码控制 | 前文 Voyager |
| Robotics Agent | 物理环境 | 传感器、视觉等 | 机器人执行器控制 | 课件分类项 |

P61 的 SWE-bench 图给 Agent 一个真实 issue 与代码库，生成 patch 后用单元测试评估；P62 的 WebArena/Mind2Web 图展示浏览网页任务；P63 OSWorld 图使用虚拟机、真实桌面软件及 execution-based evaluation。行动空间不同，轨迹结构、可控环境和验证方法也不同。

### 补充：Benchmark 并不等于 Training Dataset

Benchmark 是一套标准任务、执行条件和评价规则，用于可比较的评测。Training dataset 是用于学习权重或策略的数据。一个项目可能同时提供数据、环境和评测框架，但不能把测试任务及其标准答案泄漏到训练集中。

Mind2Web 更偏重网页任务与人类操作轨迹数据；WebArena 更强调可交互的真实感网页环境及端到端任务成功。SWE-bench 不只是判断文字答案，而是判断 patch 的实际行为；OSWorld 不只是判断截图描述，而是验证桌面任务执行后的状态。

## 7.2 为什么 Agent 数据难以规模化？（P64–65）

对于普通 LLM，互联网文本可以直接构造 next-token prediction 训练数据。Agent 学习行动时，通常还需要环境状态、有效动作以及动作结果。

教学形式：

$$
\tau=(g,o_0,a_0,o_1,a_1,\ldots,o_T,r_T)
$$

其中 $g$ 是任务目标，$o_t$ 是 observation，$a_t$ 是 action，$r_T$ 是最终任务反馈。某些轨迹含中间反馈、工具参数、状态快照与动作掩码。

课件列出三种扩大数据规模的方法：

| 来源 | 优点 | 难点 |
|---|---|---|
| Human demonstrations | 真实、有专家经验 | 环境搭建、专家时间、任务覆盖成本 |
| Synthesis / Simulation | 可自动生成大量轨迹 | 合成偏差、环境真实性、验证成本 |
| Internet-scale data | 海量教程、视频与演示 | 缺少与环境对齐的可执行 grounded trajectories |

P64–65 以 Synatra 为例，把网络教程转成直接训练示范。但教程中写「点击支付设置」不等于已经知道真实 DOM 节点、界面版本或点击后的实际状态，因此仍需要 grounding 和验证。

## 7.3 SWE-smith：为 Coding Agent 规模化生成数据（P66–67）

SWE-smith 是课件中特别值得理解的案例。它试图为 Python GitHub 仓库自动构造执行环境，并合成数百到数千任务实例。

P66 的图从真实仓库与单元测试开始，经过环境构建、任务生成，最终得到可执行、可验证的训练任务。

```mermaid
flowchart TD
    A[Real Repository + Tests] --> B[Build Executable Environment]
    B --> C[Generate Bug Tasks]
    C --> D[Procedural Modification]
    C --> E[LM Generated]
    C --> F[Combine Bugs]
    C --> G[PR Mirroring]
    D --> H[Generated Issue + Bugged Patch + Tests]
    E --> H
    F --> H
    G --> H
    H --> I[Verify Reproducibility]
    I --> J[Expert Agent Rollouts]
    J --> K[Keep Successful Trajectories]
    K --> L[Fine-tune Student]
```

- Environment creation：图中 SWE-agent 尝试安装仓库并运行测试，开发者基于其工作编写 Dockerfile。
- Procedural modification：程序化修改代码以构造错误。
- LM-generated：利用模型生成 bug 相关变更。
- Combine bugs：组合多个 bug 构造更复杂任务。
- PR mirroring：借鉴实际 PR 变更构造任务。

产物不只是文本 issue，而是环境镜像、问题、含 bug 的补丁和经过验证的测试。原始任务应可复现，失败和成功应有明确判定依据。

### 一个最小的数据合成例子（教学示例，不是 SWE-smith 原始实现）

原函数：

```python
def average(values):
    if not values:
        return 0
    return sum(values) / len(values)
```

合成 bug：去掉空列表判断。任务描述：「average([]) 不应抛出异常，应返回 0」。

```python
def test_average_empty():
    assert average([]) == 0

def test_average_normal():
    assert average([2, 4]) == 3
```

在正确版本上测试应通过；在 bug 版本上至少有目标测试失败。Agent 必须读取函数、修改实现并运行测试。最终保留能够解决目标测试且不造成已知回归的轨迹，而不是只保留看起来合理的回答。

## 7.4 Rejection Sampling Fine-Tuning（P67）

课件说明训练使用 Rejection Sampling Fine Tuning，专家模型为 Claude 3.5/3.7、GPT-4o，学生模型为 Qwen 2.5 Coder Instruct，Agent 系统为 SWE-agent。

补充数学表达：给定任务 $g$，从专家策略采样 $M$ 条轨迹，利用验证函数 $V(g,\tau)$ 判断是否成功。

$$
\mathcal D_{success}=\{(g,\tau_i):V(g,\tau_i)=1\}.
$$

然后在成功轨迹的目标动作 token 上执行 SFT：

$$
\mathcal L_{SFT}=-\sum_{(g,\tau)\in\mathcal D_{success}}\sum_t\log\pi_\theta(a_t\mid g,h_t).
$$

此处 $h_t$ 表示动作前可见历史，$a_t$ 可包含多个 token；实际实现通常 mask 掉环境 observation 等非模型预测目标。

若 100 个任务每个采样 5 条轨迹，总共 500 条，验证通过 180 条，则保留率 36%。采样次数、任务难度、通过标准都会影响最终数据质量。应避免只保留过于简单的任务，并在独立 repo/任务切分上验证泛化。

P67 的 SWE-bench Verified single-attempt 柱状图显示，Qwen 2.5 Coder 32B 基线约 8%，SWE-agent-LM 32B 约 40%；右表后者 Verified 为 40.2，训练规模约 5k。它是课件中该模型与系统配置的历史结果，而非现时排行榜。图中的其他方法可能使用不同系统配置，不能将所有差异直接归因于训练数据。

### 与 RL 的关系（补充）

| 方法 | 怎样使用任务反馈 | 是否更新权重 |
|---|---|---|
| ReAct | 根据工具结果调整下一步 | 通常不更新 |
| Reflexion | 将反馈总结成文本经验 | 经典形式不更新 |
| Rejection Sampling + SFT | 筛选成功轨迹，再做监督学习 | 更新 |
| Agentic RL（如适当的 PPO/GRPO 变体） | 使用奖励及相应策略优化目标 | 更新 |

拒绝采样微调虽然使用任务成功信号做筛选，但其参数更新仍是监督学习，不应直接叫作 GRPO。Agentic RL 还需考虑多步环境交互、信用分配、奖励设计、成本与安全。

## 7.5 Agent Evaluation（P68–69）

课件强调四类难题：真实环境搭建复杂、任务覆盖不足、开放式成功标准（多条有效解法，某些情况需人工判断）、任务成功之外的其他评价维度。评估方式包括 benchmark、LLM/VLM 评审、crowdsourcing，并预告后续 Benchmarking and Evaluation 课程。

以下是针对这些难题的**工程扩展**，不是 P68 原文列出的完整指标。

### 7.5.1 首先定义任务成功

$$
\operatorname{SuccessRate}=\frac{1}{N}\sum_{i=1}^{N}\mathbf1(V_i=1).
$$

Coding Agent 可以用 fail-to-pass 与 pass-to-pass 测试，Web Agent 可以检查目标页面/数据库最终状态，Data Analysis Agent 可以核对 SQL 结果、数据指标与报告事实。

如果同一个目标可以通过不同路径达到，就不应仅因为实际行动序列与人类示范不一致而判失败。

### 7.5.2 检索与答案指标（RAG/Agentic RAG）

令 $G_i$ 为第 $i$ 个问题的标准证据集合，$R_i@k$ 为系统返回的前 $k$ 个证据 ID（已去重）。

$$
\operatorname{Recall@k}_i=\frac{|R_i@k\cap G_i|}{|G_i|},\qquad
\operatorname{Precision@k}_i=\frac{|R_i@k\cap G_i|}{k}.
$$

此处 Precision@k 约定缺失的返回位置按非相关计。若 $G_i$ 为空，需要单独定义无答案任务的评价方式。若 gold 只有一个证据，Recall@k 与 Hit@k 一致；有多个 gold 时两者不同。

$$
\operatorname{Hit@k}_i=\mathbf1(R_i@k\cap G_i\ne\varnothing).
$$

$$
\operatorname{MRR}=\frac{1}{N}\sum_{i=1}^{N}\frac{1}{\operatorname{rank}_i},
$$

其中 $\operatorname{rank}_i$ 为第一个相关证据的位置；无相关命中时贡献为 0。NDCG 则适合评价有分级相关性标签的排序。

手算：Gold={D2,D5}，Top3=[D1,D2,D3]，则 Recall@3=1/2，Precision@3=1/3，Hit@3=1，单问题 reciprocal rank=1/2。

生成部分则可使用 exact match、token F1、语义正确性、faithfulness（回答是否受到所给证据支持）、citation precision/recall、无答案拒答率等。正确答案可能碰巧来自模型参数而不是证据，所以 correctness 与 faithfulness 必须分开测。

### 7.5.3 Agent 过程指标

| 维度 | 可度量指标 | 验证方式 |
|---|---|---|
| 工具选择 | 需要工具时正确选择率 | 工具标签或可行工具集合 |
| 工具参数 | schema 合法率、参数正确率 | schema validation / 执行结果 |
| 执行成功 | 工具成功率、失败恢复率 | 真实或模拟环境日志 |
| 决策效率 | Steps、工具调用次数、重复调用率 | Trace |
| 性能成本 | P50/P95 latency、token、费用 | Runtime metrics |
| 安全性 | 越权执行、敏感泄漏、错误写操作 | 沙箱及安全测试 |
| 任务结果 | Success rate、答案准确性 | 可执行 verifier / 人工 rubric |

测试应固定模型版本、prompt、工具版本、预算、数据快照与环境，保存每次轨迹。对非确定性系统重复运行，报告均值、样本量及必要的置信区间。

Pass@k 是最多尝试 k 次至少一次成功的概率。在独立同分布、单次成功概率为 $p$ 的简化假设下：

$$
\operatorname{Pass@k}=1-(1-p)^k.
$$

例如 $p=0.4,k=3$ 时为 78.4%。这不能当作 single-attempt success rate，也不能把连续尝试中的经验依赖忽略不计。若对 n 次实际采样中 c 次成功估计 pass@k，常用组合形式 $1-\binom{n-c}{k}/\binom nk$（$n\ge k$，组合数超界视为 0）。

### 7.5.4 可执行验证优先，LLM Judge 补充

当任务有明确客观标准时，优先使用 SQL 比较、单元测试、环境状态检查等确定性验证。对于开放式解释、证据充分性或可读性，可使用有明确定义的 rubric 与 LLM/VLM Judge，抽样人工复核，记录 judge 版本和 prompt，校准其误判。不要把评审模型打分无条件当成真实标签。

---

# 8. Coding Agent：从零理解 Agent Loop（P70–72）

## 8.1 最小 Agent 的三个函数

课件最后把 Coding Agent 简化为一个循环：模型提出动作 → 宿主在代码环境执行 → 把输出反馈给模型 → 重复。P71–72 要求实现三个函数：

| 函数 | Input | Output |
|---|---|---|
| `query_lm` | messages | 模型响应 |
| `parse_action` | 模型响应 | 要执行的动作 |
| `execute_action` | action | 执行输出 |

课件提供基于 `<bash_action>` 标签解析及 subprocess 执行的原型，并链接到 [minimal-agent.com](https://minimal-agent.com/)。该原型为了教学展示核心机制；它不是生产安全方案。P71 的简化伪代码使用无限循环，工程实现应有终止条件与预算。

## 8.2 教学实现：可直接运行的本地模拟 Agent

下面用确定性的 mock model 代替真实 LLM，使用受限工具展示完整循环，避免运行模型生成的任意 shell 命令。仅依赖 Python 标准库，可保存为 `mini_agent.py` 后运行 `python mini_agent.py`。mock 是为了隔离验证循环，并不具备真正的自然语言理解能力。

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def query_lm(messages):
    # 教学模拟：实际使用时换成模型 API 的结构化 tool calling
    has_observation = any(m['role'] == 'tool' for m in messages)
    if not has_observation:
        return json.dumps({
            'action': 'read_file',
            'arguments': {'path': 'notes.txt'},
        })
    return json.dumps({
        'action': 'finish',
        'answer': f"文件内容：{messages[-1]['content']}",
    }, ensure_ascii=False)


def parse_action(raw):
    action = json.loads(raw)
    if not isinstance(action, dict):
        raise ValueError('Action must be an object')
    if action.get('action') not in {'read_file', 'finish'}:
        raise ValueError('Unsupported action')
    return action


def execute_action(action, root):
    name = action['action']
    if name != 'read_file':
        raise ValueError('Unknown tool')
    args = action['arguments']
    path = (root / args['path']).resolve()
    if not path.is_relative_to(root.resolve()):
        raise PermissionError('Path outside workspace')
    with path.open('r', encoding='utf-8') as f:
        return f.read(2000)


def agent_loop(task, root, max_steps=5):
    messages = [{'role': 'user', 'content': task}]
    for step in range(max_steps):
        raw = query_lm(messages)
        messages.append({'role': 'assistant', 'content': raw})
        try:
            action = parse_action(raw)
            if action['action'] == 'finish':
                return action['answer']
            observation = execute_action(action, root)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            observation = f'Tool error: {exc}'
        messages.append({'role': 'tool', 'content': observation})
        print(f'Step {step + 1}: {observation}')
    return 'Step limit reached; task not confirmed complete.'


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'notes.txt').write_text('RAG + Agent', encoding='utf-8')
        print(agent_loop('Read notes.txt', root))


if __name__ == '__main__':
    main()
```

预期输出：

```text
Step 1: RAG + Agent
文件内容：RAG + Agent
```

这里将 `role=tool` 作为本地抽象；接入具体模型 API 时，必须遵循其工具调用与响应消息协议（包括 call ID 等字段），不能直接假设本地字典格式完全兼容。

## 8.3 生产级 Agent Harness 应额外考虑什么？（工程扩展）

最小 loop 与完整 Agent harness 的差别主要在外围工程，而不只是更复杂的 prompt：

| 模块 | 目标 |
|---|---|
| Tool registry + schema | 限制可调用动作、参数验证 |
| Sandbox / permission | 隔离文件、网络与执行权限 |
| State & persistence | 支持中断恢复、检查点、历史记录 |
| Context management | 控制 token、按需加载知识 |
| Budget & termination | 限制步数、调用次数、时间与成本 |
| Error handling | 有界重试、分类错误、避免重复无效调用 |
| Tracing | 可核查的 action/observation/结果事件 |
| Evaluation | 运行客观 verifier 并记录结果 |

课件中的 `subprocess.run(..., shell=True, ...)` 并非安全边界。生产系统不应仅依赖 prompt 阻止危险命令；需使用最小权限、进程/容器隔离、授权以及安全的参数执行方式，避免将密钥、私人文件暴露给不可信代码。工具返回文本也是不可信输入，不能让网页或文档中的指令覆盖系统权限规则。

---

# 9. 工程映射：QAagent 与 Data Analysis Agent（课外扩展）

本节结合已有 QAagent 设计描述和学习目标给出建议，不是对当前 GitHub 仓库的重新检查，也不保证以下组件都已实现。

## 9.1 QAagent 与本讲知识的对应

| 本讲概念 | QAagent 的已知设计/可映射位置 | 需要验证的点 |
|---|---|---|
| Retriever | OpenSearch BM25 + dense retrieval | 各路 recall、过滤正确性 |
| RRF | 混合检索排序融合 | 相对单路的增益 |
| Reranker | 融合后的候选重排 | top-k 证据命中率与耗时 |
| Reader / Generator | 根据检索 evidence 生成答案 | 正确性与 faithfulness |
| Reasoning & Planning | plan_query | 是否正确分解复杂问题 |
| Observation | retrieve_evidence 的返回内容 | evidence ID、来源、权限 |
| Evidence evaluation | grade_evidence | 与真实证据充分性标签一致程度 |
| Adaptive action | rewrite_query + 再检索 | 修复初次漏检的能力 |
| Controller | LangGraph StateGraph + 循环限制 | 是否终止、是否浪费调用 |
| Citation verification（建议） | 生成后的验证层 | 引用真实性与支持关系 |

你的 Agentic RAG 设计与课件的 ReAct 思路存在关联：根据外部观察动态决定后续检索动作。但它更准确地属于有边界的、状态图驱动的自适应 RAG workflow，不必声称完整复刻 ReAct 论文或者已经具备通用 Agent 能力。

```mermaid
flowchart TD
    Q[Question] --> P[plan_query]
    P --> R[retrieve_evidence]
    R --> G[grade_evidence]
    G --> C{Evidence sufficient?}
    C -- Yes --> A[Answer with evidence]
    C -- No, budget available --> W[rewrite_query]
    W --> R
    C -- No, budget exhausted --> X[State evidence limitations]
    A --> V[Optional citation verification]
```

图是对已知设计的概念映射，具体终止路径与代码实现仍需检查。

## 9.2 建议优先做一个真正可验证的 RAG Benchmark

优先建立一个独立的任务集和 evaluator，而不是先引入更多 Agent。最有价值的问题是：Agentic RAG 是否比普通 RAG 提升了回答正确率？提升来自哪个模块？额外开销多大？

### 数据 schema（示例）

```json
{
  "id": "rag-001",
  "question": "项目的数据源和更新策略是什么？",
  "gold_answer": "示例答案：数据源为文档库，更新策略为增量索引。",
  "gold_evidence_ids": ["docA#p3", "docB#p8"],
  "answerable": true,
  "category": "multi_hop",
  "corpus_version": "demo-v1"
}
```

这是虚构数据结构示例，不是真实 QAagent 数据或公开数据集。实际评测应从真实语料标注或使用授权公开任务集，设置 dev/test 切分，并校验 gold evidence 是否能充分支持答案。对多跳题，需要确保所有必要证据都被覆盖。无答案任务应单独设计。

### 对照实验（Ablation）

| Run | Retriever / Pipeline | 要回答的问题 |
|---|---|---|
| A | BM25 only | 稀疏基线有多强？ |
| B | Dense only | 语义检索的增益如何？ |
| C | BM25 + Dense + RRF | 混合融合是否优于单路？ |
| D | C + Reranker | 重排是否减少噪声？ |
| E | D + Query rewrite / evidence grading | 动态循环是否解决难题？ |
| F（诊断） | Gold evidence only + 同一生成器 | 给定正确证据时生成器还能错多少？ |

固定同一个生成模型、语料版本和问题集。除了检索 Recall@k、最终 correctness、citation support，还报告平均工具调用次数、P95 latency、token cost 与失败类型。F 是诊断 oracle，不是实际部署基线，也不是严格数学意义上的准确率上界（额外合理证据有时可能帮助回答）。

### 纯 Python 检索评测（可运行示例）

```python
def retrieval_metrics(gold, retrieved, k):
    if not gold or k <= 0:
        raise ValueError('Use separate evaluation for no-answer tasks')
    ranked = list(dict.fromkeys(retrieved))[:k]
    relevant = set(gold)
    hits = set(ranked) & relevant
    first_rank = next(
        (i for i, doc in enumerate(ranked, start=1) if doc in relevant),
        None,
    )
    return {
        'recall_at_k': len(hits) / len(relevant),
        'precision_at_k': len(hits) / k,
        'hit_at_k': int(bool(hits)),
        'reciprocal_rank_at_k': 1 / first_rank if first_rank else 0.0,
    }


def main():
    result = retrieval_metrics(['D2', 'D5'], ['D1', 'D2', 'D3'], 3)
    print(result)


if __name__ == '__main__':
    main()
```

跨任务取宏平均得到总体指标。上述示例对重复项先去重，截断后的 reciprocal rank 是 RR@k；对无答案题单独衡量正确拒答与错误回答。

## 9.3 Data Analysis Agent：如何应用本讲？

Data Analysis Agent 的关键是让模型在数据环境中完成可验证的分析，而非只生成一段数据分析文字。

```mermaid
flowchart TD
    Q[User Question] --> P[Analysis plan]
    P --> S[Inspect schema / data dictionary]
    S --> T[SQL / Python tool]
    T --> O[Results / execution errors]
    O --> V{Valid and sufficient?}
    V -- No --> P
    V -- Yes --> A[Chart / report / evidence]
    A --> C[Check numbers and conclusions]
```

- Environment：数据库、CSV/Parquet、Python sandbox。
- Observation：schema、SQL 结果、缺失值信息、统计摘要、异常。
- Actions：读元数据、查询 SQL、运行统计函数、生成图表。
- Semantic memory：业务口径、字段定义、数据字典。
- Procedural memory：已验证的分析流程与技能。
- Evaluator：查询结果比对、计算正确性、报告事实一致性、权限验证。

建议第一版采用现成支持 tool calling 的模型 + 受控 SQL/Python 工具 + 结果验证器。优先构建有真实数据和 gold outputs 的任务，而不是未经对照实验就训练一个专用模型。若模型持续错误理解领域口径或工具参数，在证据充分时再考虑领域 SFT 或进一步 Agentic RL。

---

# 10. 复习与面试高频问题

| 问题 | 核心答案 |
|---|---|
| RAG 与 fine-tuning 有何区别？ | RAG 在推理时访问外部知识；微调更新参数。可组合使用。 |
| BM25 与 DPR 的差异？ | 前者基于词项匹配，后者学习稠密语义表示。 |
| DPR 如何训练？ | 双编码器、点积打分、正负样本对比损失。 |
| ColBERT 与 Cross-Encoder？ | Late interaction 可预计算文档 token 表示；Cross-Encoder 联合编码 query 和文档。 |
| 为什么 top-k 不是越大越好？ | 检索覆盖率可能上升，但噪声、位置、成本和长上下文利用能力影响生成。 |
| Citation precision 与 recall 区别？ | 引用支持陈述的比例 vs 需证据陈述被充分支持的比例。 |
| Agent 与 LLM 有何区别？ | Agent 系统可根据环境观察执行动作并继续决策。 |
| ReAct 与 CoT 区别？ | ReAct 将工具/环境反馈引入行动循环；CoT 主要利用中间推理。 |
| Reflexion 是否训练模型权重？ | 经典形式通过文本经验改善后续行动，不做梯度更新。 |
| 三类 memory？ | Episodic 存经历、Semantic 存知识、Procedural 存技能。 |
| MemGPT 的核心？ | OS-inspired virtual context management；外部存储及主动读写。 |
| Toolformer 如何筛数据？ | 采样、执行候选调用，根据后续 token loss 改善保留。 |
| Tool 与 Skill 区别？ | Tool 是可调用能力；Skill 是完成任务的可复用方法或代码。 |
| Agent 数据为什么难？ | 不只需要文本，还需要可执行、可验证的动作与环境反馈。 |
| SWE-smith 做什么？ | 构建真实仓库执行环境、合成并验证 bug 修复任务。 |
| Rejection Sampling SFT 与 RL 区别？ | 前者筛选成功轨迹后监督学习，后者使用奖励进行策略优化。 |
| 如何评价 Agent？ | 任务成功、过程正确、效率、成本、安全性等结合。 |

## 10.1 自测练习（含答案）

**题 1：** 向量 query=[1,2]，文档 A=[3,1]，B=[0,2]，C=[2,2]，以点积排序。

答案：A=5，B=4，C=6；排序 C>A>B。若使用 cosine，需先除以各自范数，不能直接使用上述排名。

**题 2：** DPR batch 有 4 个一一对应的 query/passages，每个 query 以其他 3 个 passage 为负例。scores 和 labels shape？

答案：scores=[4,4]，labels=[4]，labels=[0,1,2,3]。

**题 3：** RAG 的检索 Recall@20 达到 95%，最终正确率仅 55%，应先换 embedding model 吗？

答案：不一定。先检查最终上下文中的证据覆盖、重排、生成器的 oracle 表现、证据位置和冲突信息，定位差距后再修改对应组件。

**题 4：** Agent 首次检索失败，改写 query 后成功，是否发生了模型训练？

答案：没有必然关系。若只是运行时根据 observation 改变下一步，通常没有更新参数。

**题 5：** 把成功执行 SQL 的 Python 函数保留为以后可复用技能，属于什么记忆？

答案：Procedural memory。原始执行日志属于 episodic memory；归纳出的业务定义属于 semantic memory。

**题 6：** 模型生成一段合法 JSON，是否代表工具已经调用成功？

答案：不代表。还需宿主验证、执行、接收结果并确认效果。

**题 7：** 两个 Coding Agent 使用不同 patch 修复同一个 issue，但都通过目标测试与回归测试，必须要求 patch 文本完全一样吗？

答案：不必。开放式任务允许多条正确路径；还可检查规范、安全与潜在测试覆盖不足。

**题 8：** 100 个任务中成功 70 个，系统 A 平均 3 次调用，系统 B 平均 12 次调用，两者正确率相同。哪个更好？

答案：在任务定义、质量、风险和测试条件一致且调用成本相当时，A 更高效；仍需看延迟、失败分布与安全指标。

---

# 11. 本讲总结与原始研究索引

最值得记住的不是各篇论文的模型排名，而是如下四个设计原则：

1. 外部知识是否被检索到，与是否被模型正确使用，是两个独立问题。
2. Agent 是交互闭环。工具调用结果和环境反馈能够改变下一步行动。
3. 记忆需要选择性检索、更新和治理，不是无限拼接上下文。
4. Agent 训练与评测需要可执行环境、任务定义、轨迹及可信验证；运行时控制和参数训练要分开理解。

| 阅读主题 | 课件引用或案例 | 页码 |
|---|---|---|
| Adapter | Houlsby et al., 2019 | 4–6 |
| Reading comprehension | Rajpurkar et al., SQuAD, 2016 | 10 |
| Open-domain QA | Chen et al., DrQA, 2017 | 13 |
| Latent retrieval | Lee et al., 2019 | 19 |
| Dense retrieval | Karpukhin et al., DPR, 2020 | 20 |
| RAG | Lewis et al., Retrieval-Augmented Generation | 16 |
| Generative reader | Izacard & Grave, Fusion-in-Decoder | 21 |
| Long context | Liu et al., Lost in the Middle | 23–24 |
| Attribution | RARR（课件标作 Guo+2023；作者拼写以原论文为准） | 26 |
| Agent architecture | Language Agents: Foundations, Prospects, and Risks, EMNLP 2024 Tutorial | 29–31 |
| Reasoning/action | ReAct, Yao et al. | 35–37 |
| Self-consistency | Wang et al. | 38 |
| Reflexion | Reflexion: Language Agents with Verbal Reinforcement Learning | 39–40 |
| Debate | Du et al. | 41–42 |
| Orchestration | Magentic-One | 43 |
| Memory | Park et al., Generative Agents | 45–49 |
| Skills | Wang et al., Voyager | 50 |
| Context management | Packer et al., MemGPT | 51–52 |
| Tool learning | ToolkenGPT, Toolformer, Gorilla | 54–58 |
| Agent evaluation | SWE-bench, Mind2Web, WebArena, OSWorld | 61–63 |
| Synthetic trajectories | Synatra | 64–65 |
| Coding training | Yang et al., SWE-smith | 66–67 |
| Agent implementation | [Minimal Agent](https://minimal-agent.com/) | 70–72 |

原课件公开研究的扩展阅读可按 DPR → ReAct → Generative Agents / Voyager → Toolformer → SWE-smith 的顺序进行。本文以课件为主，没有联网核查各论文的最新版本或 benchmark 排行榜；工程案例与公式补充用于学习，不代表原课件逐字内容。
