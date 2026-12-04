# Stanford CS224N 2026 — Lecture 6：Final Projects & Practical Tips

> 课程期末项目要求、实验方法及个人学习路线
>
> 来源：Diyi Yang, *CS224N/Ling284 Lecture 6: Final Projects & Practical Tips*（2026）。本文区分课件要求与个人项目建议。

## 1. 期末项目概述

期末项目是一个完整的 NLP / Deep Learning 研究型项目，涵盖模型实现、数据处理、实验设计、性能评估、方法改进和研究报告。项目占课程总成绩的 **49%**，可以独立完成，也可以由 1–3 人组队。

| 对比维度 | Default Final Project (DFP) | Custom Final Project (CFP) |
|---|---|---|
| 项目类型 | 默认项目 | 自定义项目 |
| 研究方向 | 小型 GPT 与下游任务 | 自主选择 NLP 研究方向 |
| 初始代码 | 提供 PyTorch Starter Code | 自行寻找或编写 |
| 数据集 | 指定基础任务及数据 | 自行选择 |
| 创新要求 | 在现有模型基础上扩展 | 自主提出研究问题或改进方法 |
| 项目审批 | 默认选题 | 需要课程团队审批 |
| 工作量 | 相当 | 相当 |

默认项目只是提供更加明确的起点，并不意味着工作量更小。允许使用已有代码与资源，但必须记录来源，评分重点在于自己的贡献（Value-add）。

**课件依据：第 12–18 页。**

## 2. 默认项目：实现一个小型 GPT-2

### 2.1 完成 GPT-2 模型的实现

课程提供 PyTorch Starter Code，需要补全 GPT-2 的 Attention 和 Transformer Block 等核心实现。

下面是用于理解模型的通用 Decoder-only 架构示意，并非正式 Starter Code 的精确函数清单。

```mermaid
graph TD
    A[Input Token IDs] --> B[Token Embedding]
    B --> C[Add Position Embedding]
    C --> D[Transformer Blocks]
    D --> E[Layer Normalization]
    E --> F[Linear / LM Head]
    F --> G[Logits]
    G --> H[Softmax]
    H --> I[Next Token Prediction]
```

| 模块 | 需要掌握的知识 |
|---|---|
| Token Embedding | 将 Token ID 转换为向量 |
| Position Embedding | 为 Token 提供位置信息 |
| Causal Self-Attention | 防止模型看到未来 Token |
| Multi-Head Attention | 多头注意力机制 |
| Residual Connection | 残差连接 |
| Layer Normalization | 层归一化 |
| Feed Forward Network | 前馈神经网络 |
| Transformer Block | 将上述模块组合起来 |
| Language Model Head | 输出词表对应的 Logits |

这里并不是要求从零预训练完整的 GPT-2，而是完成课程提供的小型模型实现，并进行后续实验。具体需要补全哪些函数，应以正式 Project Handout 和 Starter Code 为准。

### 2.2 Fine-tuning：情感分析

完成基础模型后，将 GPT-2 微调用于 Sentiment Analysis（情感分析）。

课件提供了 Rotten Tomatoes 电影评论的例子：

```text
Input:
Light, silly, photographed with colour and depth,
and rather a good time.

Output:
Sentiment: 4 (Positive)
```

目标是理解如何将原本用于语言建模的 GPT 转化为能够执行下游分类任务的模型。以下是通用分类微调流程示意：

```mermaid
graph TD
    A[Movie Review] --> B[Tokenizer]
    B --> C[GPT-2]
    C --> D[Hidden States]
    D --> E[Classification Head]
    E --> F[Sentiment Prediction]
    F --> G[Cross Entropy Loss]
    G --> H[Backpropagation]
    H --> I[Update Parameters]
```

### 2.3 扩展与改进模型

完成基础任务之后，选择自己感兴趣的方向进行扩展。

| 扩展方向 | 具体任务 |
|---|---|
| Paraphrasing | 文本复述相关任务 |
| Sonnet Generation | 莎士比亚十四行诗生成 |
| Hardware Efficiency | 提高模型运行效率，降低资源消耗 |

此外，可以考虑比较不同微调方法、修改 Attention 机制或者研究模型量化。这些是可选的个人探索建议，并非课件明确规定的必做内容。

**课件依据：第 15 页、第 38 页。**

## 3. 自定义项目：Custom Final Project

自定义项目允许自行提出研究问题、选择模型和数据集，并设计实验，但必须实质性地同时涉及人类自然语言（Human Language）和神经网络（Neural Networks）。

### 3.1 五类研究项目

| 类型 | 具体内容 | 示例（个人举例） |
|---|---|---|
| Application | 使用已有模型解决实际问题 | Data Analysis Agent |
| Implementation | 实现复杂的神经网络架构 | 手写 Transformer |
| Model Innovation | 提出或改进模型及方法 | 改进 Attention 机制 |
| Model Analysis | 研究模型行为、能力及错误 | LLM Agent 失败原因分析 |
| Theoretical Research | 研究模型或数据的理论性质 | 语言模型泛化能力研究 |

前三类项目应包含量化实验和消融实验（Ablation Study）。

### 3.2 课程建议的研究方向

| 方向 | 研究内容 |
|---|---|
| AI Agents | 智能体能力与表现 |
| Hallucination | 大模型幻觉 |
| Factuality | 模型输出的事实准确性 |
| Reasoning | 大模型推理能力 |
| Sycophancy | 模型迎合用户的行为 |
| Robustness | 模型鲁棒性 |
| Explainability | 模型可解释性 |
| Transfer Learning | 迁移学习 |
| Model Quantization | 模型量化 |
| Model Pruning | 模型剪枝 |
| Generalization | 模型泛化能力 |

不一定需要自己训练一个全新的模型。使用已有 LLM 进行研究和实验同样可行，但评分依据是自己的研究贡献，而非模型本身的出色表现。

**课件依据：第 17、24、34–38 页。**

## 4. 项目交付物与评分

以下日期为 2026 年课程课件中的历史安排，并非个人自学截止日期。

| 提交内容 | 2026 年课程截止日期 | 占课程总成绩 |
|---|---|---:|
| Project Proposal（项目提案） | 2 月 10 日 | 8% |
| Project Milestone（中期报告） | 2 月 24 日 | 6% |
| Poster / Web Summary（海报或网页总结） | 此处未列明 | 3% |
| Final Report（最终研究报告） | 此处未列明 | 32% |
| **合计** | | **49%** |

### 4.1 Project Proposal

撰写 3–4 页项目提案，包括关键相关论文及其总结、自己的研究计划与创新点、预期中期里程碑等。

- **Research Question**：研究什么问题？
- **Related Work**：相关论文做了什么？有哪些不足？
- **Methodology**：准备采用什么方法？
- **Dataset**：数据从哪里来？
- **Baseline**：使用什么作为对照组？
- **Evaluation**：如何衡量项目是否成功？
- **Innovation**：自己的创新点是什么？

尤其需要确保数据能够获得、实验能够执行、评价指标具有实际意义，并准备合理的基线或消融实验。

### 4.2 Project Milestone

项目中期检查时，预计项目应该已经完成一半以上。需要展示：

- 已实现的基础系统；
- 已运行的实验；
- 初步实验结果；
- 剩余时间的工作计划。

### 4.3 Final Report

最终提交一份类似学术论文的研究报告。建议结构如下：

```text
Final Report
├── 1. Abstract
├── 2. Introduction
├── 3. Related Work
├── 4. Methodology / Model
├── 5. Dataset
├── 6. Experiments
├── 7. Results
├── 8. Analysis
└── 9. Conclusion
```

课件特别强调研究报告的写作质量对最终成绩非常重要。

**课件依据：第 12、19–22 页。**

## 5. 研究型项目的实验流程

下图是根据课程要求整理的建议工作流程。

```mermaid
graph TD
    A[Define Research Question] --> B[Collect Dataset]
    B --> C[Implement Baseline]
    C --> D[Design Improved Method]
    D --> E[Run Experiments]
    E --> F[Compare Results]
    F --> G[Ablation Study]
    G --> H[Error Analysis]
    H --> I[Research Conclusion]
```

| 概念 | 含义 |
|---|---|
| Baseline | 建立一个基础方法作为对照组 |
| Benchmark | 使用统一数据集及评价标准测试系统 |
| Ablation Study | 移除某个模块，验证该模块的贡献 |
| Error Analysis | 分析模型为什么产生错误 |
| Generalization | 验证模型在未见过的数据上的表现 |
| Hyperparameter Tuning | 寻找合适的模型超参数 |

先实现最简单的模型，通过少量样本验证模型是否能够学习，再扩大数据规模、加入新的功能，并严格区分训练集、验证集和测试集。

之前实现的 TinyRNNLM 在一条句子上训练到接近 100% 的预测概率，属于小样本过拟合调试的思路。它只能验证模型能够学习，不能证明模型具有泛化能力。

## 6. 结合个人职业方向的自定义项目建议

以下内容是结合 Data Analysis Agent、Agent Evaluation 和 LLM 学习方向设计的个人项目建议，不是 Stanford 官方指定选题。

| 项目 | 学习价值 | 简历价值 | 相对难度（主观估计） |
|---|---|---|---|
| Mini GPT-2 from Scratch | 很高 | 中等 | ★★★ |
| Data Analysis Agent | 高 | 很高 | ★★★★ |
| Agent Evaluation Framework | 高 | 很高 | ★★★★ |
| Agentic RAG Evaluation | 高 | 高 | ★★★ |
| LLM Tool-use Fine-tuning | 很高 | 高 | ★★★★★ |

### 6.1 推荐选题

**Data Analysis Agent: Evaluation and Optimization of LLM-based Analytical Reasoning**

基于大语言模型的数据分析智能体评估与优化。

### 6.2 Research Question

不同的 Agent 架构、工具调用机制和结果验证机制，是否能够提高 LLM 完成数据分析任务的准确率与可靠性？

### 6.3 系统架构

```mermaid
graph TD
    A[User Question] --> B[LLM Planner]
    B --> C[Tool Selection]
    C --> D[Python Executor]
    C --> E[SQL Executor]
    D --> F[Execution Result]
    E --> F
    F --> G[Result Verification]
    G -->|验证失败且未达重试上限| B
    G -->|验证成功| H[Final Answer]
    G -->|达到重试上限| I[Report Failure]
```

### 6.4 实验设计

| 实验组 | 实现方法 |
|---|---|
| Baseline 1 | LLM 直接回答 |
| Baseline 2 | LLM + Python Tool |
| Experiment 1 | ReAct Agent |
| Experiment 2 | Planning Agent |
| Experiment 3 | Planning + Result Verification |
| Experiment 4 | Planning + Verification + Error Recovery |

实验应尽可能控制基础模型、测试样本、工具权限及预算等变量，确保组间比较公平。

### 6.5 评价指标

| 指标 | 衡量内容 |
|---|---|
| Answer Accuracy | 最终答案准确率 |
| Task Success Rate | 任务完成率 |
| Execution Success Rate | 代码执行成功率 |
| Tool Call Accuracy | 工具调用正确率（需要可判定的工具调用标准） |
| Token Consumption | Token 消耗量 |
| Latency | 任务执行耗时 |
| Recovery Rate | 错误恢复成功率 |

### 6.6 消融实验

| 移除的模块 | 研究目的 |
|---|---|
| Planner | 验证任务规划是否有效 |
| Verifier | 验证结果校验是否提高准确率 |
| Error Recovery | 验证错误恢复机制的贡献 |
| Tool Selection | 验证工具选择策略的贡献 |

正式实施前，需要先确定真实 Benchmark、可获得的数据集、评价标准及实验预算。不能预先假设某一模块必然提高性能。

## 7. 建议的个人学习路线

| 阶段 | 项目 | 核心目标 |
|---|---|---|
| 第一阶段 | Mini GPT-2 | 掌握 LLM 底层原理 |
| 第二阶段 | GPT-2 Fine-tuning | 掌握模型训练与下游任务适配 |
| 第三阶段 | Data Analysis Agent | 掌握 Agent 系统开发 |
| 第四阶段 | Agent Evaluation | 掌握科学实验与智能体评测 |
| 第五阶段 | Research Report | 形成可展示的研究成果 |

在学习 Word2Vec、神经网络、RNN、Attention 和 Transformer 之后，完成默认 GPT-2 项目是自然的知识衔接。后续的 Data Analysis Agent 项目则可以按照 CS224N 自定义项目的研究标准开展。

**最终目标不是单纯做出一个能运行的 Agent，而是通过真实数据与可复现的实验，证明它为什么有效、哪些模块有效，以及它在什么情况下会失效。**

## 8. 相关资源

- [Stanford CS224N 课程主页](https://web.stanford.edu/class/cs224n/)
- [Lecture 6 课件](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture06-final-project.pdf)
- [ACL Anthology](https://aclanthology.org/)
- [arXiv](https://arxiv.org/)
- [Hugging Face Datasets](https://huggingface.co/datasets)

说明：本文根据上传课件及上一次讲解整理，未另行核验正式项目 Handout、Starter Code 或外部资源的当前可访问性。个人项目难度、实验设计和学习路线均为建议，并非官方课程规定。
