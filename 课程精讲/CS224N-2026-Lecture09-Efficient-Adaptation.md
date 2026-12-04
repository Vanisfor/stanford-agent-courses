---
title: 'CS224N 2026 Lecture 09 — Efficient Adaptation 精讲'
course: CS224N
lecture: 9
source: cs224n-2026-lecture09-peft.pdf
lecturer: Diyi Yang
tags: [CS224N, LLM, DPO, GRPO, PEFT, LoRA, QLoRA, Prompt-Tuning, Adapter]
---

# CS224N Lecture 09：Efficient Adaptation（高效模型适配）

> 来源：Stanford CS224N/Ling284, Lecture 9: Efficient Adaptation, Diyi Yang，用户上传 PDF，共 67 页。本文按 PDF 实际页码定位（从 1 开始；部分幻灯片页脚编号与 PDF 页码相差 1）。
> 说明：课件图表结论均限定在原实验设置；额外数学推导、手算例子、PyTorch 代码和工程实践标记为「补充」。本文不是逐字翻译，也不包含原图。历史实验不代表所有现有模型的普遍表现。

## 0. 本节课的核心问题与知识地图（P1–2）

前几讲讨论如何获得一个语言模型：预训练学习语言分布，监督微调让模型学习任务示范，偏好优化让模型更符合指定评价标准。本讲讨论如何让这个过程更高效。

```mermaid
flowchart TD
    A[Pretrained Language Model] --> B[无需梯度更新]
    A --> C[需要训练]
    B --> D[Hard prompting / ICL / CoT]
    C --> E[训练目标]
    C --> F[参数更新方式]
    E --> G[SFT / DPO / PPO / GRPO]
    F --> H[Full fine-tuning]
    F --> I[PEFT]
    I --> J[Sparse subnetwork / LoRA / QLoRA]
    I --> K[Prompt / Prefix tuning]
    I --> L[Bottleneck Adapter]
    A --> M[Knowledge distillation: student model]
```

注意：训练目标和参数更新方式是两个正交维度。DPO + LoRA、GRPO + LoRA、SFT + QLoRA 都是可以组合的方式。蒸馏则通常训练另一个学生模型，不必然属于 PEFT。

| PDF 页 | 内容 | 学习目标 |
|---|---|---|
| 3–8 | PPO、DPO、GRPO | 理解偏好目标、参考策略、组内优势 |
| 9–12 | Preference data | 理解数据质量与偏差 |
| 13–34 | Prompting / CoT | 理解不更新参数的任务适配 |
| 35–44 | PEFT / Pruning | 区分参数更新稀疏性和模型稀疏性 |
| 45–54 | LoRA / QLoRA | 手算矩阵、参数量、梯度、量化 |
| 55–58 | Prompt / Prefix Tuning | 理解虚拟 token |
| 59–66 | Adapters / Unified view | 理解函数组合与隐藏状态修正 |
| 67 | Distillation / Other methods | 理解小模型知识迁移 |

---

# 第一部分：DPO、GRPO 与人类偏好数据（P3–12）

## 1. 为什么要改进 PPO？（P3）

RLHF（Reinforcement Learning from Human Feedback）通常可以拆成：

1. Pretraining：得到基础语言模型。
2. SFT（Supervised Fine-Tuning）：用高质量示范训练指令模型。
3. Reward Modeling：从人类偏好数据学习评分函数。
4. RL Optimization：通过 PPO 等算法更新策略，提升预期奖励，同时避免过度偏离参考模型。

课件 P3 的流程图展示了 PPO 涉及多个组件：policy model、reference model、reward model、value model，以及 advantage estimation（图中 GAE）。

| 组件 | 含义 | 典型状态 |
|---|---|---|
| Policy $\pi_\theta$ | 正在训练的语言模型，生成回答 | 更新 |
| Reference $\pi_{\rm ref}$ | 固定的参考策略，通常来自 SFT checkpoint | 冻结 |
| Reward model $R_\phi$ | 给回答打分 | PPO 阶段通常冻结 |
| Value model $V_\psi$ | 估计状态的预期未来回报 | 更新 |

PPO 的难点：在线生成样本耗时、训练 value model 需要资源、超参数敏感、多个模型同时存在导致计算复杂。

> 补充：PPO 的 critic 并不直接给最终答案评判好坏，而是估计未来回报，辅助得到 advantage；reward model 才是提供偏好奖励的组件。参考模型与旧策略 $\pi_{\rm old}$ 也不同：前者通常贯穿训练保持固定，后者是最近一轮采样所用策略。

## 2. DPO：Direct Preference Optimization（P4–7）

### 2.1 问题定义

给定同一 prompt $x$ 的两个回答：

- $y_w$：winner / chosen，偏好的回答。
- $y_l$：loser / rejected，不偏好的回答。

偏好数据集为 $\mathcal D=\{(x_i,y_{w,i},y_{l,i})\}_{i=1}^N$。

举例（补充）：

```json
{
  "prompt": "什么是 RAG？",
  "chosen": "RAG 先检索外部信息，再将相关证据交给语言模型生成回答。",
  "rejected": "RAG 是把数据库的所有内容永久写入模型参数。"
}
```

DPO 直接使用这样的偏好对优化语言模型，不需要在标准训练流程中显式训练独立奖励模型，也不需要 PPO 式在线 rollout 和 critic。

### 2.2 从 RLHF 的目标函数开始（P4）

课件把参考分布写成 $p^{PT}$，策略写成 $p_\theta^{RL}$。下文统一写成 $\pi_{\rm ref}$ 和 $\pi_\theta$，这里的参考模型是训练时固定的分布，并不限定必须是未经 SFT 的 base model。

$$
\max_\pi \; \mathbb E_{x}\left[\mathbb E_{y\sim\pi(\cdot|x)}[r(x,y)]-\beta D_{KL}(\pi(\cdot|x)\Vert\pi_{\rm ref}(\cdot|x))\right]
$$

其中：

$$
D_{KL}(\pi\Vert\pi_{\rm ref})=\sum_y\pi(y|x)\log\frac{\pi(y|x)}{\pi_{\rm ref}(y|x)}
$$

所以对一个固定的 $x$，目标可写成：

$$
J(\pi)=\sum_y\pi(y|x)\left[r(x,y)-\beta\log\frac{\pi(y|x)}{\pi_{\rm ref}(y|x)}\right]
$$

第一项希望回答获得更高奖励，第二项惩罚策略偏离参考分布。$\beta>0$ 控制 KL 正则强度。

### 2.3 为什么最优策略有闭式解？（补充推导，对应 P4）

要求概率之和为 1：$\sum_y\pi(y|x)=1$。用拉格朗日乘子 $\lambda$：

$$
\mathcal L=\sum_y\pi_y\left(r_y-\beta\log\frac{\pi_y}{q_y}\right)+\lambda\left(\sum_y\pi_y-1\right)
$$

这里 $q_y=\pi_{\rm ref}(y|x)$。求偏导并令其为零：

$$
\frac{\partial\mathcal L}{\partial\pi_y}=r_y-\beta\left(\log\frac{\pi_y}{q_y}+1\right)+\lambda=0
$$

整理后有 $\pi_y\propto q_y\exp(r_y/\beta)$。归一化得到：

$$
\boxed{\pi^*(y|x)=\frac{\pi_{\rm ref}(y|x)\exp(r(x,y)/\beta)}{Z(x)}}
$$

$$
Z(x)=\sum_{y'}\pi_{\rm ref}(y'|x)\exp(r(x,y')/\beta)
$$

$y'$ 表示对所有可能回答求和的临时索引，而 $y$ 是正在计算概率的特定回答。这个式子假设参考分布在考虑的回答上有正概率，且归一化常数有限。

直觉：原本参考模型觉得合理的答案，若奖励高，就被指数放大；奖励低，就被相对压低。$Z(x)$ 使所有概率重新加起来等于 1。

### 2.4 反过来用语言模型表示奖励

从目标奖励 $r(x,y)$ 往回推：对上式取对数。

$$
\log\pi^*(y|x)=\log\pi_{\rm ref}(y|x)+\frac{r(x,y)}{\beta}-\log Z(x)
$$

$$
\boxed{r(x,y)=\beta\log\frac{\pi^*(y|x)}{\pi_{\rm ref}(y|x)}+\beta\log Z(x)}
$$

把最优策略替换成可训练的 $\pi_\theta$，即可构造隐式奖励（差一个只依赖 $x$ 的常数）：

$$
r_\theta(x,y)=\beta\log\frac{\pi_\theta(y|x)}{\pi_{\rm ref}(y|x)}+\beta\log Z(x)
$$

核心突破：奖励可以由策略和参考模型的 log probability 差表示，不必额外维护一个独立神经网络来表示奖励。

### 2.5 Bradley–Terry 偏好模型（P5）

偏好不是简单规定 $r_w=1,r_l=0$，而是假设奖励差决定一个回答胜过另一个回答的概率：

$$
P(y_w\succ y_l|x)=\frac{e^{r_w}}{e^{r_w}+e^{r_l}}=\sigma(r_w-r_l)
$$

$$
\sigma(z)=\frac1{1+e^{-z}}
$$

对观察到的 winner 最大化 log likelihood，相当于最小化：

$$
\mathcal L=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D}\log\sigma(r_\theta(x,y_w)-r_\theta(x,y_l))
$$

将隐式奖励代入。由于两条回答共享同一个 $x$，$\beta\log Z(x)$ 相减抵消。

$$
\boxed{\mathcal L_{DPO}=-\mathbb E_{\mathcal D}\log\sigma\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{\rm ref}(y_w|x)}-\beta\log\frac{\pi_\theta(y_l|x)}{\pi_{\rm ref}(y_l|x)}\right)}
$$

这是本讲第一个必须掌握的公式。它只需要四个序列 log probability：当前模型对 chosen/rejected 的概率，参考模型对 chosen/rejected 的概率。

### 2.6 手算 DPO Loss（补充）

假定只有两个可能回答（方便手算），$\beta=0.5$：

| 回答 | Policy 概率 | Reference 概率 | Policy / Reference |
|---|---:|---:|---:|
| chosen | 0.6 | 0.4 | 1.5 |
| rejected | 0.4 | 0.6 | 0.6667 |

$$
z=0.5(\log1.5-\log0.6667)=0.405465
$$

$$
\sigma(z)=0.6,\quad L=-\log0.6\approx0.510826
$$

如果 policy 与 reference 完全一致，则 $z=0$，$L=\log2\approx0.693147$。

特别注意：DPO 优化的是相对于参考模型的偏好 margin，并不保证 chosen 的绝对概率每一步都升高、rejected 每一步都降低；概率归一化与共享参数会耦合其他回答。

### 2.7 序列概率与梯度（补充）

语言模型输出不是一个整体的概率，而是逐 token 的条件概率。

$$
\log\pi_\theta(y|x)=\sum_{t=1}^{|y|}\log\pi_\theta(y_t|x,y_{<t})
$$

例如回答由 3 个 token 构成，对应概率 0.5、0.4、0.8，则序列概率 0.16，序列 log probability 约 -1.8326。实际训练应排除 prompt token 和 padding，只累加目标回答 token。

记 $z=\beta[(\log\pi_\theta(y_w)-\log\pi_{ref}(y_w))-(\log\pi_\theta(y_l)-\log\pi_{ref}(y_l))]$，单样本损失 $L=-\log\sigma(z)$。

$$
\frac{\partial L}{\partial z}=\sigma(z)-1
$$

$$
\nabla_\theta L=-\beta\sigma(-z)\left[\nabla_\theta\log\pi_\theta(y_w|x)-\nabla_\theta\log\pi_\theta(y_l|x)\right]
$$

当偏好预测错误时，$z$ 小，$\sigma(-z)$ 较大；模型已经非常符合偏好时，权重变小。这解释课件 P6 为什么把它描述为类似加权最大似然的简单目标。

### 2.8 PyTorch 最小 DPO 实现（补充）

```python
import torch
import torch.nn.functional as F


def sequence_logps(logits, input_ids, response_mask):
    # logits: [B, T, V]; input_ids/mask: [B, T]
    # decoder-only: position t predicts token t+1
    shifted_logits = logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    mask = response_mask[:, 1:].bool()
    logps = F.log_softmax(shifted_logits, dim=-1)
    token_logps = logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token_logps.masked_fill(~mask, 0.0).sum(dim=-1)


def dpo_loss(policy_chosen, policy_rejected,
             ref_chosen, ref_rejected, beta=0.1):
    chosen_ratio = policy_chosen - ref_chosen.detach()
    rejected_ratio = policy_rejected - ref_rejected.detach()
    margin = beta * (chosen_ratio - rejected_ratio)
    return -F.logsigmoid(margin).mean()


def main():
    pc = torch.log(torch.tensor([0.6])).requires_grad_()
    pr = torch.log(torch.tensor([0.4])).requires_grad_()
    rc = torch.log(torch.tensor([0.4]))
    rr = torch.log(torch.tensor([0.6]))
    loss = dpo_loss(pc, pr, rc, rr, beta=0.5)
    loss.backward()
    print(f'loss={loss.item():.6f}')  # 0.510826
    print(pc.grad, pr.grad)  # -0.2, +0.2


if __name__ == '__main__':
    main()
```

这是损失函数级演示，不包含实际 tokenizer、模型加载、数据 collator 和 optimizer。真实实现中 reference forward 应使用 `torch.no_grad()` 并确保参考模型冻结；数据的 attention mask 和 response mask 必须正确。

### 2.9 DPO 的实验和局限（P6–7）

P6 用 TL;DR 摘要任务、GPT-4 judge 与人工摘要比较，展示 DPO 在论文实验中的竞争力；曲线还反映采样温度会改变胜率。P7 展示一批历史开源模型采用 DPO 或模型合并等做法。不要把这个历史快照理解为现在所有开源 LLM 都使用 DPO。

DPO 优点：流程简化、可离线训练、无需显式 reward model 和 critic。局限：依赖偏好对覆盖、偏好标签质量、参考模型选择及 $\beta$；不能自动发现训练集中不存在的新策略，也不能保证所有推理任务都优于在线 RL。课件另提及 KTO、IPO，未展开它们的目标。

## 3. GRPO：Group Relative Policy Optimization（P8）

P8 引用 DeepSeekMath（Shao et al., 2024）的 PPO/GRPO 对比图。GRPO 的主要变化是通过同一问题的多个回答的组内相对奖励估计 advantage，移除独立 value model。

```text
同一问题 q
    │
    ├── Policy 生成 o1 → Reward r1 ─┐
    ├── Policy 生成 o2 → Reward r2 ─┤
    ├── Policy 生成 o3 → Reward r3 ─┼─ Group normalization → A1,A2,A3,A4
    └── Policy 生成 o4 → Reward r4 ─┘
                         Reference model 提供 KL 约束
```

### 3.1 组内优势手算（补充）

对同一 prompt 采样 $G$ 个答案，获得奖励 $r_1,\ldots,r_G$。对于 outcome reward 的简化情形：

$$
\mu=\frac1G\sum_i r_i,\qquad s=\sqrt{\frac1G\sum_i(r_i-\mu)^2}
$$

$$
\boxed{A_i=\frac{r_i-\mu}{s+\epsilon}}
$$

例如 $r=[1,0,1,0]$，均值为 0.5，整体标准差为 0.5，忽略 $\epsilon$：

| 回答 | 奖励 | Advantage | 更新倾向 |
|---|---:|---:|---|
| o1 | 1 | +1 | 提高其采样 token 概率 |
| o2 | 0 | -1 | 降低其采样 token 概率 |
| o3 | 1 | +1 | 提高其采样 token 概率 |
| o4 | 0 | -1 | 降低其采样 token 概率 |

若一组全对或全错，组内优势都为 0（忽略 KL 等项），这组没有相对奖励信号。这个例子使用总体标准差；具体框架的标准差约定与归一化方式可能不同。

### 3.2 GRPO 训练目标（补充；课件仅给流程图）

定义对第 $i$ 个回答第 $t$ 个 token 的概率比：

$$
\rho_{i,t}=\frac{\pi_\theta(o_{i,t}|q,o_{i,<t})}{\pi_{old}(o_{i,t}|q,o_{i,<t})}
$$

简化的原始 GRPO token-level surrogate（outcome reward、每序列 token 平均）可写成：

$$
J(\theta)=\mathbb E\left[\frac1G\sum_{i=1}^G\frac1{|o_i|}\sum_{t=1}^{|o_i|}\left(\min\{\rho_{i,t}A_i,\operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)A_i\}-\beta\widehat D_{KL,i,t}\right)\right]
$$

其中 KL 项针对固定参考模型；原论文采用的单 token 估计形式为 $u-\log u-1$，$u=\pi_{ref}(o_{i,t}|q,o_{i,<t})/\pi_\theta(o_{i,t}|q,o_{i,<t})$。这是最大化目标，若用梯度下降则取负号作为 loss。实际变体可能改变 loss 归一化、clipping 或 KL 设置。

PPO/GRPO 都利用旧策略产生 rollout，概率比用于控制更新；reference 则用于约束偏离参考分布。GRPO 没有 critic，不代表没有 reward signal，也不代表无需采样。

### 3.3 DPO、PPO、GRPO 对照

| 维度 | PPO（典型 RLHF） | DPO（标准离线） | GRPO（原始形式） |
|---|---|---|---|
| 数据 | 在线 rollout | chosen/rejected 对 | 同 prompt 多个在线 rollout |
| 奖励 | 显式 reward | 隐式偏好奖励 | reward model 或可计算规则 |
| Value model | 通常有 | 无 | 无 |
| Reference | 常用 | 有 | 原始形式有 |
| 优化信号 | GAE / advantage | 偏好 log-ratio margin | 组内相对 advantage |
| 计算瓶颈 | rollout + critic + policy | policy/ref 前向和反向 | 多回答 rollout + reward |

### 3.4 与 Agentic RL 的关系（工程补充）

例如数据分析 Agent 的同一个问题可以采样四条工具调用轨迹，每条包含 Python/SQL 调用及最终回答。用可执行的验证器判断 SQL 结果是否正确、是否有非法操作、是否完成任务，再计算组内 advantage。此时训练的对象仍是策略模型，而工具执行器属于环境，不是 LoRA 参数的一部分。奖励应覆盖任务正确性与安全约束，不应只奖励格式或长度；长轨迹也需要考虑 credit assignment，不能把简单 outcome reward 当成完整解决方案。

## 4. 偏好数据的来源和风险（P9–12）

- P9：课件以人工标注产业报道提醒，RLHF 的人类标签来自真实劳动者，存在薪酬和工作条件问题。
- P10：OpinionQA（Santurkar et al., 2023）提示，标注者的人口统计背景及价值判断可能影响模型输出；不能把一组标注者的偏好等同于所有人的偏好。
- P11：Starling 7B reward model 对不同国家名称的相同回答模板给出不同奖励，图中显示地理差异。这是奖励模型产生非预期偏差的例子，而不是对国家客观价值的评价。
- P12：课件提出 RLAIF、基于模型自身输出微调等方向，强调偏好优化仍需要数据，且不能自动解决模型规模和幻觉等全部问题。

工程补充：偏好集应定义明确 rubric；进行多标注者一致性分析、领域分层评估、数据去重与污染检查；保留一组未参与训练的偏好测试对。用 LLM judge 时也要检查 position bias、verbosity bias 与自我偏好。

---

# 第二部分：Prompting 与 In-Context Learning（P13–34）

## 5. GPT 系列与涌现能力（P13–22）

| 模型（课件历史数据） | 参数规模 | 训练数据描述 | 本讲关注点 |
|---|---:|---|---|
| GPT（2018） | 117M | BooksCorpus，约 4.6 GB，7000+ 本书 | 预训练后适配下游任务 |
| GPT-2（2019） | 1.5B | WebText，约 40 GB | Zero-shot |
| GPT-3（2020） | 175B | 课件称超过 600 GB | Few-shot / ICL |

这些数字是课件采用的历史数据量描述，不能直接当作训练 token 数或独立样本数。

P13：GPT 的自然语言推理例子将 premise 与 hypothesis 拼接，利用预训练表示进行 entailment 分类。P14–16：GPT-2 可以直接把任务写成序列预测，例如文档末尾加 `TL;DR:` 诱导摘要；也能比较候选句的概率做指代消解。P16 的 ROUGE 表中 GPT-2 TL;DR 为 29.34/8.27/26.58（R-1/R-2/R-L），低于监督方法 Bottom-Up Sum 的 41.22/18.68/38.34。它说明 zero-shot 能做任务，并不等于超越当时所有专门训练的模型。

## 6. Zero-shot、One-shot 和 Few-shot（P15–23）

### 6.1 Zero-shot

直接给出任务说明，没有输入输出示范。

```text
Translate English to French:
cheese =>
```

### 6.2 One-shot

```text
Translate English to French:
sea otter => loutre de mer
cheese =>
```

### 6.3 Few-shot

```text
Translate English to French:
sea otter => loutre de mer
peppermint => menthe poivrée
plush giraffe => girafe en peluche
cheese =>
```

示例在输入上下文中建立任务规律。模型可能生成 `fromage`。

课件 P19–21 的 SuperGLUE 曲线显示，对 175B GPT-3，在该实验中从零示例增加到一个及多个示例能提升表现，但后续示例的收益有递减趋势。P22 比较 100-shot 字母重排任务：规模变大时部分任务提升明显，而反转单词任务依然很差。这里的涌现能力是对这些实验曲线的描述，不意味着所有能力都在特定规模突然出现。

### 6.4 ICL 到底有没有学习？

在本讲定义下，In-Context Learning（ICL）是无梯度更新的任务适配。

$$
\hat y\sim\pi_\theta(\cdot|D_{demo},x),\qquad \theta\text{ remains fixed}
$$

补充直觉：Transformer 的 attention 可以利用上下文中的示例 token 来改变当前 hidden states，从而改变后续 token 的条件概率。但变化的是激活和上下文条件，而非权重矩阵。模型不会因为一次 few-shot 推理就永久存储任务规则。

| 对比项 | Few-shot Prompting | Fine-tuning |
|---|---|---|
| 示范数据放在哪 | 推理输入上下文 | 训练数据 |
| 是否 backward | 否 | 是 |
| 是否更新参数 | 否 | 是 |
| 下次新请求 | 需重新提供上下文（除非系统另行保存/复用） | 使用更新后的权重 |

## 7. Chain-of-Thought Prompting（P24–30）

P24 提出：多步算术只给输入输出示范不一定足够。P25 通过网球、苹果文字题展示显式中间步骤帮助模型得到正确结果。P26 的 GSM8K 曲线展示 CoT 在论文中的较大模型效果更明显。

### 7.1 Standard prompting vs CoT

```text
Q: 原有 23 个苹果，使用 20 个，又买 6 个，还剩多少？
A: 9
```

标准提示示范答案即可；CoT 示范中间计算：先算 $23-20=3$，再算 $3+6=9$。生成可检查的中间步骤有助于某些任务，但不保证这些文字忠实反映模型内部计算，也不保证结论正确。

### 7.2 Zero-shot CoT（P27–30）

无需提供完整推理示范，只通过指令要求分步处理。P28 使用 16 个球、其中一半是高尔夫球、其中一半为蓝色的例子，答案为 4。

P29 原实验表（准确率 %）：

| 方法 | MultiArith | GSM8K |
|---|---:|---:|
| Zero-shot | 17.7 | 10.4 |
| Few-shot（8 examples） | 33.8 | 15.6 |
| Zero-shot CoT | 78.7 | 40.7 |
| Few-shot CoT（8 examples） | 93.0 | 48.7 |

P30 还比较不同触发措辞，模型生成的一种分步提示达到 82.0%，原常见提示达到 78.7%。这说明提示的措辞影响结果；不是所有模型和任务都适用同一最优措辞。

## 8. Prompting 的局限（P31–34）

课件归纳了四个主要问题：重复处理提示带来的效率成本、在部分实验中低于 fine-tuning 的效果、对措辞和示例顺序敏感、难以解释到底从示例中学到了什么。

P31 左图中，部分分类与多选实验的随机标签示范仍比无示范更有效，说明示范可能通过输出空间、格式或输入分布提供信息，不一定只是正确的输入输出映射。右图则显示不同模型、话题和重述形式带来的不一致。

P32–33 展示 prompt engineering 与指令覆盖风险，也提示分步生成可能放大偏见和有害输出。工程补充：应测试 prompt paraphrase、示例顺序、输出结构和工具安全。Prompt caching 可以减少重复前缀的 prefill 开销，但不等于消除上下文容量与推理成本。对精确算术、SQL 等任务，调用计算工具与验证输出通常比单纯修改措辞更可靠。

---

# 第三部分：PEFT 与 Sparse Subnetwork（P35–44）

## 9. Parameter-Efficient Fine-Tuning（P35–39）

PEFT：只优化一小部分任务相关参数，包括原模型已有参数的子集，或者额外引入的参数，而不是更新所有权重。

$$
\theta_{full}=\theta_0+\Delta\theta,\qquad \theta_{PEFT}=\theta_0+\Delta\theta(\phi),\quad |\phi|\ll|\theta_0|
$$

上式适合解释参数增量类方法；对于 prefix 或非线性 adapter，更准确的通用表达是 $f_{\theta_0,\phi}(x)$，而不必能写成简单的权重相加。

P35 图比较 full fine-tuning 与 PEFT。动机包括大模型参数多、全量更新难、过参数化使低维任务适配可能成立。P36–37 还强调计算能源和研究可及性，引用 Stanford CS234 的课堂实验估计：若超过 200 名学生选择同等效果但更高效的算法，合计可节省约 880 kWh。这是该示例的估计，不是 PEFT 的能耗测量。

P38 的三种视角：

| 视角 | 方法 | 主要改变对象 |
|---|---|---|
| Parameter | Pruning / LoRA | 权重或权重更新空间 |
| Input | Prompt / Prefix Tuning | 连续输入或注意力前缀 |
| Function | Adapter | 层之间新增的任务函数 |

### 9.1 为什么全量微调如此昂贵？（补充）

假设 7B 参数，BF16/FP16 权重每个 2 bytes，FP32 Adam 的一阶、二阶状态各 4 bytes：

| 项目 | 粗略占用（十进制 GB） |
|---|---:|
| 模型权重 | 14 |
| 低精度梯度（假定 2 bytes） | 14 |
| Adam 两个 FP32 状态 | 56 |
| 可选 FP32 master weights | 28 |
| 小计 | 84 或 112 |

尚未计 activations、临时张量、allocator 碎片和其他模型。实际使用 FSDP/ZeRO、低精度优化器、checkpointing、offload 等会改变每张卡的需求。这不是任意 7B 模型训练的固定显存要求。

PEFT 主要减少可训练参数的梯度与 optimizer states，并允许多个任务共享 base model；仍需加载 base weights，仍可能需要穿过冻结层计算输入梯度与保存 activation。因此 1% 的 trainable parameters 不等于 1% 的显存和 FLOPs。

## 10. Sparse Subnetworks / Pruning（P40–44）

### 10.1 二值掩码 Binary mask

令参数向量 $\theta\in\mathbb R^n$、掩码 $b\in\{0,1\}^n$：

$$
\theta'=\theta\odot b
$$

$\odot$ 是逐元素相乘（Hadamard product），不是矩阵乘法。

例：$\theta=[0.9,0.02,-0.8,-0.01,0.4]$，按绝对值剪掉两个最小权重：$b=[1,0,1,0,1]$，得到 $[0.9,0,-0.8,0,0.4]$。稀疏率为 2/5=40%。负数权重的大小按绝对值计算。

P41 描述 one-shot pruning 与 iterative pruning：先训练，剪掉低 magnitude 权重，重新训练剩余权重；迭代剪枝重复剪枝和恢复性能。一次剪掉太多连接可能难以恢复。

### 10.2 剪枝与稀疏参数更新不同（P42）

稀疏更新：

$$
\theta'=\theta+\phi,\qquad \phi_i=0\text{ if }b_i=0
$$

这里没有更新的位置仍保留原来的 $\theta_i$，所以最终模型可能仍然是 dense。

若最终模型本身需要稀疏：

$$
\theta'=\theta\odot b+\phi,\qquad \phi_i=0\text{ if }b_i=0
$$

Diff pruning（Guo et al., 2021）是学习稀疏的任务参数增量 $\phi$，针对增量而不是整个更新后的权重进行 sparsification。与低秩更新不同，稀疏更新的约束在于非零元素数量。

### 10.3 Lottery Ticket Hypothesis（P43）

彩票假说（Frankle & Carbin, 2019）：随机初始化的密集网络中，存在某些子网络及其原始初始化，在单独训练时可用相近训练迭代数达到类似测试准确率。

P43 还指出 BERT 等预训练模型的研究发现了 winning tickets，SQuAD 实验可有约 40% 稀疏率，QQP/WNLI 可达约 90%；通用 MLM 任务找到的子网络迁移性更好。这些是特定研究观察，并不保证任意网络剪枝 90% 都不掉点。

补充：把权重置零并不自动加速 GPU 推理。Unstructured sparsity 可能需要专用稀疏格式和 kernel；structured pruning 删除整个 head、channel 或 layer 更容易转化为实际计算量下降，但也有精度风险。

# 第四部分：LoRA 与 QLoRA（P45–54）

## 11. 从全量微调到低秩更新（P45–47）

给定上下文与目标回答对 $\mathcal D=\{(x_i,y_i)\}_{i=1}^N$，全量监督微调的条件语言建模目标为：

$$
\max_{\phi}\sum_{(x,y)\in\mathcal D}\sum_{t=1}^{|y|}\log P_\phi(y_t|x,y_{<t})
$$

$\phi_0$ 是预训练参数，微调后为 $\phi=\phi_0+\Delta\phi$。全量微调允许每个参数独立变化，因而每个任务都可能需要存储一整套权重。

LoRA（Low-Rank Adaptation，Hu et al., 2021）将任务增量编码为更小的参数集合 $\Theta$：

$$
\max_{\Theta}\sum_{(x,y)\in\mathcal D}\sum_{t=1}^{|y|}\log P_{\phi_0+\Delta\phi(\Theta)}(y_t|x,y_{<t})
$$

其中 $\phi_0$ 固定，$|\Theta|\ll|\phi_0|$。重点不是缩小训练数据集，而是约束可学习的权重更新空间。

## 12. LoRA 的数学原理（P48–50）

### 12.1 Rank 是什么意思？（补充）

矩阵的 rank（秩）是线性无关行或列的最大数量。例如：

$$
M=\begin{bmatrix}1&2\\2&4\end{bmatrix}
$$

第二行是第一行的两倍，rank 为 1。它虽然有四个元素，但不是四个完全独立的自由方向。

LoRA 的假设是预训练模型已经学习了大量通用表示，在不少下游任务中，权重更新可以在较低维空间中近似表达。**低秩的是增量 $\Delta W$，不要求预训练矩阵 $W_0$ 本身低秩。** 课件将这一动机与 intrinsic dimension/rank 的研究联系起来；两种概念有关联，但全模型内在维度小并非每一个权重增量必然低秩的证明。

### 12.2 权重矩阵分解

沿用课件 P48 的列向量记法：

$$
W_0\in\mathbb R^{d\times k},\quad x\in\mathbb R^{k\times1}
$$

全量更新：$h=(W_0+\Delta W)x$。LoRA 约束：

$$
\boxed{\Delta W=sBA},\quad B\in\mathbb R^{d\times r},\quad A\in\mathbb R^{r\times k},\quad r\ll\min(d,k)
$$

$$
\boxed{h=W_0x+sB(Ax)}
$$

这里使用 $s$ 统一表示缩放因子。课件把它写作 $\alpha$；原始 LoRA 常见约定为 $s=\alpha/r$，即 `lora_alpha / r`，不要把两种写法再重复除一次 $r$。

```text
x [k,1] ─────────── W0 [d,k] ─────── h_base [d,1] ─┐
  │                                                 ├─ add ─ h [d,1]
  └── A [r,k] ── z [r,1] ── B [d,r] ── scale ──────┘
        trainable          trainable
          W0 is frozen
```

从目标输出维度 $d$ 往回看：$B$ 把 $r$ 维向量恢复至 $d$ 维，所以是 $d\times r$；$A$ 要把 $k$ 维输入压至 $r$ 维，所以是 $r\times k$。两者相乘得到与原权重相同的 $d\times k$。由矩阵秩的性质 $\operatorname{rank}(BA)\le r$。

P50 代码图采用行向量约定 `x @ W`，将 A 记作 `[input_dim, rank]`，B 记作 `[rank, output_dim]`，所以是 `x @ A @ B`。本文列向量约定及 PyTorch `nn.Linear` 的 weight 则用 `B @ A`。两者是转置约定差异，不是两种 LoRA 算法。

### 12.3 训练参数量

全量矩阵：$dk$；LoRA：$r(k+d)$，不计 bias。

以 $d=k=4096,r=8$ 为例：

$$
N_{full}=4096^2=16,777,216
$$

$$
N_{LoRA}=8(4096+4096)=65,536
$$

$$
\frac{N_{LoRA}}{N_{full}}=0.390625\%,\qquad \frac{N_{full}}{N_{LoRA}}=256
$$

| Rank | LoRA 参数量（单个 4096×4096 矩阵） | 占全量比例 |
|---:|---:|---:|
| 1 | 8,192 | 0.0488% |
| 4 | 32,768 | 0.1953% |
| 8 | 65,536 | 0.3906% |
| 16 | 131,072 | 0.7813% |
| 64 | 524,288 | 3.125% |

这是单层矩阵的可训练参数量比例，而非整个模型的压缩比例。若 32 个 block 各对两个 4096×4096 投影使用 r=8，则共有 $32\times2\times65,536=4,194,304$ 个 LoRA 参数（假设等维 Q/V，实际 GQA 的 V 投影可能较小）。

### 12.4 完整手算 Forward（补充）

设 $k=3,d=2,r=1,s=1$：

$$
x=\begin{bmatrix}1\\2\\3\end{bmatrix},\quad W_0=\begin{bmatrix}1&0&1\\0&1&1\end{bmatrix}
$$

$$
A=\begin{bmatrix}1&0&-1\end{bmatrix},\qquad B=\begin{bmatrix}0.2\\-0.1\end{bmatrix}
$$

先计算主分支：$W_0x=[4,5]^T$。

低秩分支先降维：$Ax=1-3=-2$，再升维：$BAx=[-0.4,0.2]^T$。

$$
h=W_0x+BAx=\begin{bmatrix}3.6\\5.2\end{bmatrix}
$$

如果直接合并权重：

$$
BA=\begin{bmatrix}0.2&0&-0.2\\-0.1&0&0.1\end{bmatrix}
$$

$$
W_{merged}=\begin{bmatrix}1.2&0&0.8\\-0.1&1&1.1\end{bmatrix}
$$

验证 $W_{merged}x=[3.6,5.2]^T$。两个分支的计算等价于合并后的一次矩阵乘法（精确算术下）。

### 12.5 为什么 A 随机初始化，B 初始化为 0？（P48，补充梯度）

初始化 $A$ 为随机值，$B=0$，则 $BA=0$，训练开始时 $h=W_0x$，不会立即改变预训练模型行为。

如果两个矩阵都初始化为 0，就可能出现两个矩阵的梯度同时为 0，无法从训练开始获得更新信号。

设上游梯度 $g=\partial L/\partial h\in\mathbb R^{d\times1}$，$z=Ax\in\mathbb R^{r\times1}$。

$$
\frac{\partial L}{\partial B}=s\,g z^T\quad[d,r]
$$

$$
\frac{\partial L}{\partial A}=s\,(B^Tg)x^T\quad[r,k]
$$

$$
\frac{\partial L}{\partial x}=W_0^Tg+sA^TB^Tg\quad[k,1]
$$

B=0 时，A 的初始梯度为零，但只要 $g$ 和 $Ax$ 非零，B 就可以获得梯度；后续 B 更新之后 A 也能学习。$W_0$ 冻结并不代表 $W_0^Tg$ 消失，前面层的参数仍可能依赖这个输入梯度。

沿用前面的例子，若 $g=[1,-2]^T$、$s=1$：

$$
\frac{\partial L}{\partial B}=\begin{bmatrix}-2\\4\end{bmatrix},\qquad \frac{\partial L}{\partial A}=\begin{bmatrix}0.4&0.8&1.2\end{bmatrix}
$$

这里的 B 是前面手算中已经非零的 B，不是零初始化状态。

## 13. 从零实现 LoRA Linear（PyTorch 补充，对应 P50）

以下代码独立演示冻结 base linear、低秩分支、参数更新及合并验证。使用 CPU 即可，无需下载 LLM。

```python
import math
import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank=2, alpha=4):
        super().__init__()
        if rank <= 0:
            raise ValueError('rank must be positive')
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank

        k = base.in_features
        d = base.out_features
        self.A = nn.Parameter(base.weight.new_empty(rank, k))
        self.B = nn.Parameter(base.weight.new_zeros(d, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        # x: [..., k]
        h_base = self.base(x)       # [..., d]
        z = F.linear(x, self.A)     # [..., r]
        delta = F.linear(z, self.B) # [..., d]
        return h_base + self.scale * delta

    @torch.no_grad()
    def merged_weight(self):
        return self.base.weight + self.scale * (self.B @ self.A)


def main():
    torch.manual_seed(42)
    base = nn.Linear(3, 2, bias=False)
    model = LoRALinear(base, rank=1, alpha=1)
    x = torch.tensor([[1.0, 2.0, 3.0]])
    target = torch.tensor([[1.0, -1.0]])

    # 初始化时 LoRA 增量为 0
    torch.testing.assert_close(model(x), base(x))
    old_weight = base.weight.detach().clone()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=0.01
    )

    initial = F.mse_loss(model(x), target).item()
    for _ in range(200):
        optimizer.zero_grad()
        loss = F.mse_loss(model(x), target)
        loss.backward()
        optimizer.step()

    final = F.mse_loss(model(x), target).item()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('trainable params:', trainable)  # 3 + 2 = 5
    print('loss:', initial, '->', final)
    assert final < initial
    assert base.weight.grad is None
    torch.testing.assert_close(base.weight, old_weight)
    torch.testing.assert_close(
        model(x), F.linear(x, model.merged_weight(), base.bias)
    )
    print('base frozen, merge verified')


if __name__ == '__main__':
    main()
```

这是一层线性回归的教学实验，不是语言模型微调基准。真实 LLM 中可替换多个 projection 并使用 token-level cross entropy 或 DPO/GRPO 的训练目标；示例没有 adapter dropout、多任务管理和 checkpoint 保存逻辑。

## 14. LoRA 应该应用到 Transformer 的哪里？（P49、51–52）

回顾 Lecture 05 的 self-attention（这里用列向量的单 token 记法）：

$$
q=W_Qx,\quad k=W_Kx,\quad v=W_Vx
$$

将 LoRA 加入 query projection：

$$
q=(W_{Q,0}+sB_QA_Q)x
$$

将 LoRA 加入 value projection：

$$
v=(W_{V,0}+sB_VA_V)x
$$

随后使用原来的 attention 运算：$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^T/\sqrt{d_k})V$（此处 Q/K/V 采用 token 为行的序列矩阵）。改变 projection 会改变注意力权重、内容表示或输出映射。也可对 $W_O$ 及 MLP 投影使用 LoRA。

P51 的 GPT-3 175B 表格：

| 方法 | 可训练参数 | WikiSQL Acc. | MNLI-m Acc. | SAMSum R1/R2/RL |
|---|---:|---:|---:|---|
| Full FT | 175,255.8M | 73.8 | 89.5 | 52.0 / 28.0 / 44.5 |
| LoRA | 4.7M | 73.4 | 91.7 | 53.8 / 29.8 / 45.9 |
| LoRA | 37.7M | 74.0 | 91.6 | 53.4 / 29.2 / 45.1 |

低参数量 LoRA 在 WikiSQL 略低于 full FT；更大 LoRA 配置则超过 full FT。整体表明在这些数据集、模型和调参设置下 LoRA 可以匹敌或超过 full FT，不是所有配置都必然更好。

P52 的等参数预算（18M）实验中，$W_Q+W_V$ 的 WikiSQL 73.7、MultiNLI 91.3；四个 attention 投影同时适配则为 73.7 和 91.7。在不同 rank 比较中，小 rank 已经有竞争力。不能从这张表推出只适配 Q/V 永远最优，或 rank=1 永远足够。

工程补充：初始可比较 Q/V 与全部 attention/MLP projections，rank 可设 4、8、16、32 做消融；需要控制学习率、训练 token 数和数据。增大 rank 扩展表示空间，但并不保证优化一定收敛到 full FT 的结果；只有当覆盖所有待更新矩阵且 rank 足够等条件成立时，表达能力才可涵盖全量增量。

### 14.1 合并与部署（P49）

$$
W_{merged}=W_0+sBA
$$

单任务部署可以将 LoRA 合并进密集权重，使额外低秩分支不再单独执行，因此课件称无额外推理延迟。这一说法针对合并后的同形状、同精度密集矩阵；未合并 LoRA、多 adapter 动态切换、量化与重新量化均可能带来额外开销。

切换任务时可保留独立 base model 与不同 A/B，按需加载，不必为每个任务存储完整模型。浮点反复 merge/unmerge 可能有舍入误差，实际部署应保留原始 checkpoint。

## 15. QLoRA（P53）

QLoRA（Dettmers et al., 2023）= Quantized Low-Rank Adaptation。其关键不是将 A/B 本身变为 4-bit，而是将冻结的 base weights 量化储存，并在较高精度计算中训练低秩增量。

$$
h\approx\operatorname{Dequantize}(W_{0,q})x+sBAx
$$

| 维度 | LoRA（常见 16-bit base） | QLoRA |
|---|---|---|
| Base weights | BF16/FP16 等 | 4-bit 量化储存，冻结 |
| LoRA 参数 | 可训练 | 可训练，通常高于 4-bit 精度 |
| 前向 | 普通线性计算 | 量化权重解量化后计算，通常 BF16/FP16 |
| 优化器 | Adam 等 | 论文使用 paged optimizer 等内存管理 |
| 主要节约 | 梯度、优化器状态、任务 checkpoint | 再进一步减少 base weight 存储 |

### 15.1 NF4（4-bit NormalFloat）

4 bit 可表示 16 个编码等级。NF4 使用针对近似正态分布权重设计的非均匀量化值，而非简单等间距整数；在相应分布假设和量化设计下提高表示效率。P53 明确强调 NF4 的正态分布动机。

补充：QLoRA 论文还有 double quantization，即进一步量化量化常数；paged optimizer 借助统一内存管理显存尖峰，可将部分 optimizer states 在 GPU/CPU 间分页。它不是让所有梯度计算在 CPU 上运行，也不保证永远不 OOM。

### 15.2 显存手算（补充）

7B base weights：16-bit 理想存储量为 $7\times10^9\times2=14$ GB；4-bit 理想存储量为 $7\times10^9\times0.5=3.5$ GB（十进制）。后者未包含量化 scale、metadata、非量化层、adapter、activation、临时反量化 buffer 等，所以实际显存不会正好是 3.5 GB。

QLoRA 也不一定比 LoRA 训练速度快：低比特权重节省显存，但反量化、kernel 性能和分页都会影响吞吐量。

## 16. LoRA 能用于 RL 吗？（P54）

P54 给出 Thinking Machines 的实验：Llama-3.1-8B 在 GSM/MATH 上比较不同学习率与 rank，LoRA 在所示 RL 设置中即使 rank=1 也能达到接近 full FT 的峰值；右图为 Qwen3-8B-base 在 DeepMath 上不同 rank 和 full FT 的学习曲线，整体接近。

含义：对这些 RL 任务，低秩参数化可能足够表达策略更新，而且学习率可用范围较宽。并不意味着所有 RL、SFT、领域知识学习或长程 agent 任务都只需 rank=1。选择 rank 应以 held-out reward、成功率、泛化和成本实测为准。

---

# 第五部分：Prompt-Tuning 与 Prefix-Tuning（P55–58）

## 17. 输入视角：Soft Prompt（P55、57）

Hard prompt 由离散 token 构成，例如 `Translate English to French:`。Soft prompt 则是直接优化一组连续向量，不需要对应真实词表 token。

令模型 embedding 维度为 $d$，输入长度 $T$，虚拟 token 数 $m$：

$$
E(x)\in\mathbb R^{T\times d},\quad P\in\mathbb R^{m\times d}
$$

$$
X'=\operatorname{concat}(P,E(x))\in\mathbb R^{(m+T)\times d}
$$

$$
\min_P\mathcal L(f_{\theta_0}(X'),y)
$$

只优化 P，base model 冻结。比如 $m=20,d=4096$，只有 $20\times4096=81,920$ 个 soft prompt 参数。

PyTorch 张量示意（补充）：

```python
# embeddings: [B, T, d]，来自冻结的 embedding table
# soft_prompt: nn.Parameter, [m, d]
prefix = soft_prompt.unsqueeze(0).expand(embeddings.size(0), -1, -1)
inputs_embeds = torch.cat([prefix, embeddings], dim=1)
# [B, m+T, d]
```

实际 decoder-only 训练中，attention mask 需扩展；label 应给虚拟 token、非目标 prompt token 和 padding 设 ignore index（通常 -100），并使用支持 `inputs_embeds` 的模型。代码只是 shape 演示，不是完整训练器。

## 18. Prefix-Tuning（P56）

Prefix-Tuning（Li & Liang, 2021）也冻结预训练模型，增加任务相关的连续前缀。与 Prompt-Tuning 的重要差异（实现补充）是，典型 Prefix-Tuning 将可学习前缀注入各 Transformer 层的 attention key/value，而不是仅拼接输入 embedding。

以一个 attention head 为例：$Q\in\mathbb R^{T\times d_h}$、$K,V\in\mathbb R^{T\times d_h}$；额外前缀 $P_K,P_V\in\mathbb R^{m\times d_h}$。

$$
K'=[P_K;K],\quad V'=[P_V;V]
$$

$$
H'=\operatorname{softmax}(Q(K')^T/\sqrt{d_h}+M)V'
$$

$M$ 是适当的 attention mask（decoder-only 中正常 token 不能看未来 token，前缀可见性按设计配置）。模型可利用任务前缀调整注意力分布。每层 K/V 均有前缀时，直接存储量粗略为 $2Lm d_{KV}$，其中 $L$ 为层数，$d_{KV}$ 为所有 KV heads 的总维度；具体重参数化实现的训练参数量可能更多。

P56 的图强调多任务共享一个冻结模型，并提供不同 prefix；理论上同 batch 可承载不同任务前缀，前提是服务实现支持。这有利于多任务适配。

## 19. 三种 Prompt 方法对比（P57–58）

| 方法 | 参数更新 | 提示类型/位置 |
|---|---|---|
| Prompt engineering | 否 | 人工或算法设计的离散输入 token |
| Prompt-Tuning | 是 | 输入 embedding 的连续虚拟 token |
| Prefix-Tuning | 是 | 通常在多层 attention 中注入连续 KV 前缀 |

P58 的 SuperGLUE 曲线显示，Lester et al. 的 T5 系列实验中，Prompt-Tuning 随规模增大逐渐接近 Model Tuning 的效果；小模型上的差距明显。这是特定论文的规模趋势，不代表小模型一定无法使用 soft prompt。

额外前缀通常占用有效上下文或 KV cache 容量，并增加 attention 计算，与 LoRA 可合并权重的部署特性不同。

---

# 第六部分：Adapter 与统一 PEFT 视角（P59–66）

## 20. Function Composition（P59）

参数视角修改权重增量，输入视角修改条件输入，而函数视角在原模型中插入新任务函数。课件用 function composition 表示模型函数可与任务模块组合；组合方式可以是串行、并行、残差或带 gating 的结构。

## 21. Bottleneck Adapter（P60–62）

Houlsby et al. (2019) 的 Adapter 使用瓶颈网络，常放在 multi-head attention 和/或 FFN 后面。对于隐藏状态 $x\in\mathbb R^d$、瓶颈维度 $k\ll d$：

$$
W_D\in\mathbb R^{k\times d},\qquad W_U\in\mathbb R^{d\times k}
$$

$$
f_\phi(x)=W_U\sigma(W_Dx)
$$

带残差连接的 adapter 输出：

$$
\boxed{h=x+W_U\sigma(W_Dx)}
$$

```text
x [d] ───── down projection ── [k] ── activation ── up projection ── [d] ─┐
  └────────────────────────── residual identity ────────────────────────┴─ add
```

若 $d=768,k=64$，忽略 bias，单 Adapter 参数量 $2\times768\times64=98,304$。如果 12 层、每层 2 个，则约 $2,359,296$ 参数（不含 bias、任务头和其他可训练项）。

最小 PyTorch 模块（补充）：

```python
from torch import nn

class BottleneckAdapter(nn.Module):
    def __init__(self, hidden_size, bottleneck=64):
        super().__init__()
        self.down = nn.Linear(hidden_size, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, hidden_size)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(self.act(self.down(x)))
```

注意此模块只定义新增层；插入现有 Transformer、冻结主干以及训练任务头仍需由外部代码处理。原始 Adapter 方法也可能训练 LayerNorm 或任务头，因此并非每种 adapter 配置只训练两个矩阵。

P62 展示 GLUE 九个任务的性能分位数；与仅微调顶部层的策略相比，Adapter 在较少参数下保持接近 full FT 的表现，课件概括为约两个数量级的可训练参数节约。

## 22. Language Adapter / Dialect Adapter（P63–64）

Adapter 不只能适配分类、问答等任务，也可以学习语言或方言特有的转换。例如 P63 用 MLM（Masked Language Modeling）在英语和 Quechua 上训练各自的语言模块；P64 将标准美式英语预训练模型与 dialect adapters 和 task adapters 组合，展示跨方言迁移以及 feature adapter/fusion 的方法。

核心思想是将语言/领域/任务知识分离成可组合模块，让多个应用共享主干。并不保证这些因素在学习到的表示中完全解耦，组合后仍需重新评估。

## 23. LoRA 与 Adapter 到底有什么区别？（P65）

二者都有降维、升维，但典型形式不同：

$$
\begin{aligned}
\text{LoRA:}\quad &h=W_0x+sBAx\\
\text{Adapter:}\quad &h=h_0+W_U\sigma(W_Dh_0)
\end{aligned}
$$

LoRA 是原线性映射的并联低秩增量；经典串行 Adapter 对原层输出 $h_0$ 再做带非线性的变换。通常不能把非线性 Adapter 等价合并进一个固定的线性权重。若特殊结构中去掉非线性且满足相应组合条件，则可能获得等价线性表示，这不适用于一般 Adapter。

P65 引用 He et al. (2022) 的统一视角：各种方法都可被描述为对隐藏表示 $h$ 的修改。一个概念表达式是：

$$
h'=h+\Delta h
$$

LoRA 的 $\Delta h=sBAx$；Adapter 的 $\Delta h=W_U\sigma(W_Dh)$。Prefix-Tuning 可通过 attention 将额外 prefix contribution 与原始 attention 输出按归一化质量加权组合。三者在注入位置、非线性、缩放/gating 与可训练结构方面不同。

P66 的性能-参数散点图显示该实验中 Prompt-Tuning 参数较少但性能偏低，Adapter 一类方法参数稍多而表现更强。不要把散点图当作跨模型通用排名；它与 P58 的规模效应并不矛盾，因为模型、设置和比较基准可能不同。

---

# 第七部分：Knowledge Distillation 与其他方法（P67）

## 24. 知识蒸馏（Knowledge Distillation）

P67 左图展示 teacher/student 框架；右图展示用大模型生成推理示范及问题分解等信号来训练更小模型的研究示例。

蒸馏目标是将教师的能力迁移给学生，而不是只减少原模型的可训练参数。典型形式（补充）：给定教师和学生 logits $z_T,z_S$，使用温度 $\tau$：

$$
p_T=\operatorname{softmax}(z_T/\tau),\quad p_S=\operatorname{softmax}(z_S/\tau)
$$

$$
\mathcal L=\lambda\mathcal L_{CE}(y,p_S^{(\tau=1)})+(1-\lambda)\tau^2 D_{KL}(p_T\Vert p_S)
$$

温度升高通常令分布变平滑，使学生学到教师对非目标 token 的相对偏好。该公式假设 teacher/student 的输出类别或词表能够对齐；不同 tokenizer 时可改用序列级文本蒸馏等策略。

- Logit distillation：需要教师概率或 logits。
- Sequence distillation：教师生成回答，学生以这些答案作为 SFT 数据。
- Reasoning distillation：使用可验证的中间步骤、分解和答案等监督信号；必须过滤错误示范。

蒸馏后的学生推理成本可能更低，但教师生成数据和学生训练仍需要成本；不能保证全面保留教师能力。

课件最后列出 Gist tokens 与 ReFT（Wu et al., 2024）作为延伸方向，没有详细公式。补充直觉：Gist tokens 旨在用更紧凑的表示承载提示信息；ReFT（Representation Fine-Tuning）学习对内部隐藏表示的干预。这里仅做概念定位，不把额外资料当成课件详细内容。

---

# 第八部分：工程总结与实验建议（课外补充）

## 25. 方法选择对照表

| 方法 | 更新对象 | Base model | 推理额外成本 | 是否减少基础权重存储 |
|---|---|---|---|---|
| Hard Prompt / ICL | 无 | 不变 | 上下文 token 与处理成本 | 否 |
| Full FT | 全部或几乎全部权重 | 更新 | 通常同架构无额外模块 | 否 |
| Diff Pruning | 稀疏增量 | 可共享 | 合并后通常无额外分支 | 不一定 |
| LoRA | 低秩 A/B | 冻结 | 合并后通常无额外分支 | 否 |
| QLoRA | 低秩 A/B | 冻结并低比特储存 | 依赖量化推理部署方式 | 是，训练时 |
| Prompt-Tuning | Soft prompt embeddings | 冻结 | 虚拟输入 token | 否 |
| Prefix-Tuning | 连续 attention prefixes | 冻结 | 额外 KV 与 attention | 否 |
| Bottleneck Adapter | 新增网络层 | 多数冻结 | 通常多一些算子 | 否 |
| Distillation | 学生模型参数 | 教师通常固定 | 取决于学生架构 | 学生通常更小 |

## 26. 对 Agent / RAG 系统的具体意义

以知识问答 Agent 为例，先确定失败来源，而不是直接训练模型。

| 失败现象 | 优先检查与解决手段 |
|---|---|
| 检索不到正确文档 | Chunking、embedding、BM25、reranking、query rewrite |
| 检索命中但模型引用错误 | 证据格式、引用约束、答案验证，再考虑 SFT/DPO |
| 工具 JSON 参数经常错误 | Schema、结构化输出、示范数据，再考虑 LoRA SFT |
| 多步任务策略不稳定 | Trace 分析、可验证奖励、离线偏好数据或 GRPO 实验 |
| 基础模型显存占用太高 | 量化、QLoRA、较小模型或蒸馏 |
| 文档内容不断更新 | RAG / 外部索引，而非反复微调写入知识 |

推荐最小实验：先构建固定任务集，再比较同一 base model 的 prompt-only、few-shot、LoRA SFT 三组。如果已经有可靠 chosen/rejected，再增加 DPO；如果任务有可执行验证器并能生成足够 rollout，再尝试 GRPO。不要把模型适配收益与检索链路变化混为一谈。

## 27. 建议的 LoRA 消融实验

目标：在同一个小型因果语言模型、同一数据集上测量 LoRA 的参数效率。

1. 固定 train/validation/test 划分，保留未见过的任务案例；建立 prompt-only baseline。
2. 对比 full FT（资源允许才执行）、LoRA rank=1/4/8/16/32；必要时加入 QLoRA。
3. 固定 target modules 或单独做 Q/V vs 全线性层消融。不同方法可在相同预算下分别调参，避免只为某一方法优化学习率。
4. 记录训练参数量、GPU 峰值显存、tokens/s、训练时长、checkpoint 体积、测试任务正确率和推理延迟。
5. 多随机种子评估，报告均值与波动；对错误类型做 trace 分析，避免用训练 loss 代替业务指标。

对于 Agent 工具调用，还需记录 task success rate、工具选择/参数正确率、执行失败次数、token cost 和环境副作用等指标。该方案是学习实验设计，不是课件要求提交的项目。

## 28. 常见误区与自测题

| 问题 | 答案 |
|---|---|
| DPO 是否仍需要奖励模型？ | 标准 DPO 用隐式奖励，不要求单独训练显式 RM，但需要偏好对。 |
| DPO 是否完全没有 RL 理论？ | 不是。目标从 KL 正则化 RL 的最优策略推导而来。 |
| 为什么 log Z 消失？ | 同一个 prompt 的 chosen/rejected 奖励相减，公共项抵消。 |
| GRPO 为什么不需要 value model？ | 以同问题多个 rollout 的组内相对奖励构造优势估计。 |
| GRPO 不需要生成样本吗？ | 需要；去掉 critic 并没有去掉 rollout。 |
| Prompting 和 Prompt-Tuning 有何区别？ | 前者不更新参数，后者通过梯度学习连续 prompt。 |
| LoRA 是否将 W0 分解为 A/B？ | 否，分解的是权重增量，W0 保持原样。 |
| A/B 为什么不能都零初始化？ | 双线性乘积导致两者梯度都可能为 0。 |
| LoRA rank=8 是否表示整个模型秩为 8？ | 否，只约束所选矩阵的增量秩不超过 8。 |
| LoRA 训练参数少 99%，显存也少 99% 吗？ | 否，base weights、activation 和临时张量仍存在。 |
| QLoRA 是否将所有训练参数都改成 4-bit？ | 否，主要将冻结 base weights 量化存储。 |
| LoRA 是否一定没有推理延迟？ | 合并后可避免额外分支；动态未合并时未必。 |
| Adapter 为什么通常不能像 LoRA 一样合并？ | 非线性变换无法一般性折叠进单个线性矩阵。 |
| Pruning 和 LoRA 是否等价？ | 否，前者关注稀疏连接或稀疏增量，后者关注低秩增量。 |

## 29. 手写笔记：必须掌握的公式

**DPO**

$$
L=-\log\sigma\left(\beta[(\log\pi_\theta(y_w|x)-\log\pi_{ref}(y_w|x))-(\log\pi_\theta(y_l|x)-\log\pi_{ref}(y_l|x))]\right)
$$

**GRPO（组内优势，简化）**

$$
A_i=(r_i-\bar r)/(s_r+\epsilon)
$$

**LoRA**

$$
h=W_0x+(\alpha/r)BAx,\quad N=r(d+k),\quad \operatorname{rank}(BA)\le r
$$

**Prompt-Tuning**

$$
X'=[P;E(x)]
$$

**Adapter**

$$
h=x+W_U\sigma(W_Dx)
$$

**稀疏子网络与稀疏更新**

$$
\theta'=\theta\odot b\qquad \text{vs.}\qquad \theta'=\theta+\phi,\;\phi_i=0\;\text{if }b_i=0
$$

最后记住：**DPO/GRPO 决定怎么优化，LoRA/QLoRA 决定如何参数化更新，RAG/工具决定如何引入外部信息与执行能力，蒸馏决定如何迁移能力给另一个模型。**

## 30. 参考阅读（课件列举的主要研究，未做外部版本核验）

- Rafailov et al. (2023), Direct Preference Optimization（P5–6）
- Shao et al. (2024), DeepSeekMath（P8，arXiv:2402.03300）
- Brown et al. (2020), Language Models are Few-Shot Learners（P17–22）
- Wei et al. (2022), Chain-of-Thought Prompting Elicits Reasoning in Large Language Models（P25–27）
- Kojima et al. (2022), Large Language Models are Zero-Shot Reasoners（P28–30）
- Frankle & Carbin (2019), The Lottery Ticket Hypothesis（P41–43）
- Guo et al. (2021), Diff Pruning（P42）
- Hu et al. (2021), LoRA: Low-Rank Adaptation of Large Language Models（P46–52）
- Dettmers et al. (2023), QLoRA: Efficient Finetuning of Quantized LLMs（P53，arXiv:2305.14314）
- Li & Liang (2021), Prefix-Tuning（P56）
- Lester et al. (2021), The Power of Scale for Parameter-Efficient Prompt Tuning（P57–58，arXiv:2104.08691）
- Houlsby et al. (2019), Parameter-Efficient Transfer Learning for NLP（P60–62）
- He et al. (2022), Unified View of Parameter-Efficient Transfer Learning（P65）

