---
title: "CS224N 2026 | Post-training 后训练系统精讲"
tags:
  - CS224N
  - LLM
  - Post-training
  - RLHF
  - PPO
  - DPO
  - GRPO
---

# CS224N 2026：Post-training（后训练）系统精讲

> 原始课件：`cs224n-2026-lecture08-posttraining.pdf`，共 64 页，授课教师 Diyi Yang。文件名为 Lecture 08，但封面标注 **Lecture 7: Post-training**；本文保留文件编号以便归档，页码均为 PDF 实际页码。
>
> 阅读说明：本文按课件主题顺序整理，不是逐字翻译。数学补全、手算例子、代码及 Agent 应用属于教学补充，并非课件原文。课件中的历史实验结论不应视为当下所有模型的通用结论。

## 0. 课程主线与知识地图（第 1–7 页）

上一阶段学习的语言模型，通过大量文本学习条件概率分布。但会预测下一个 token，不代表会按照人的要求完成任务。后训练（Post-training）的核心，就是在已有语言模型的基础上优化其任务行为、指令遵循和偏好表现。

```mermaid
flowchart TD
    A[大规模文本语料] --> B[Pretraining 预训练]
    B --> C[Base Model]
    C --> D[SFT 指令微调]
    D --> E[Instruction Model]
    E --> F[生成候选回答与收集偏好]
    F --> G[Reward Model]
    G --> H[PPO 策略优化]
    F --> I[DPO 直接偏好优化]
    E --> J[GRPO 分组采样与奖励]
    H --> K[后训练策略模型]
    I --> K
    J --> K
```

这张图是教学用的典型路径，不代表所有模型都必须依次执行这些阶段；DPO、PPO 和 GRPO 也可以在更复杂的训练流程中组合使用。

| 阶段/方法 | 主要训练信号 | 核心目的 |
|---|---|---|
| Pretraining | 文本本身的下一个 token 等自监督目标 | 获得通用语言与知识能力 |
| SFT / Instruction Fine-tuning | 指令与示范回答 | 学习任务格式和期望行为 |
| Reward Modeling | 人类或其他评估者提供的回答比较 | 学习偏好评分函数 |
| PPO-based RLHF | 策略采样、奖励、优势估计 | 提高期望奖励，控制策略更新 |
| DPO | 固定的 chosen/rejected 偏好对 | 直接优化相对参考策略的偏好 |
| GRPO | 同一问题的一组回答及奖励 | 通过组内相对表现构造优势，省去独立价值模型 |

贯穿整讲的三个问题：

1. 为什么监督微调还不够？
2. 如何把不可直接求导的人类偏好转化成可优化的训练目标？
3. 为什么 DPO 可以不显式训练奖励模型，而 GRPO 可以不训练独立的价值模型？

---

# 第一部分：Instruction Fine-tuning（指令微调）

## 1. 为什么 Pretraining 不等于 Assistant？（第 3–11 页）

课件先展示模型训练规模的历史增长，并用 BERT、RoBERTa、GPT-3、Chinchilla 的训练 token 数量示意数据规模。第 5 页展示数学、代码和问答等能力，第 6 页则提出从文本补全到多任务助手的转变。

对于 decoder-only 语言模型，回忆上一讲的自回归概率分解：

$$
p_\theta(y_{1:T})=\prod_{t=1}^{T}p_\theta(y_t\mid y_{<t})
$$

训练通常最小化负对数似然（Negative Log-Likelihood, NLL）：

$$
\mathcal L_{\text{PT}}=-\sum_{t=1}^{T}\log p_\theta(y_t\mid y_{<t})
$$

这里的 $\theta$ 是模型的可训练参数，例如 Transformer 中的 embedding、attention、MLP 和输出层参数。

### 1.1 课件中的登月案例（第 8–9 页）

指令：向一个六岁儿童用几句话解释登月。

- Base GPT-3 的示例继续生成其他类似指令，例如解释重力、相对论等。
- 人类示范则直接解释宇航员如何乘坐火箭前往月球并返回地球。

Base model 没有违背它的训练目标。假如训练语料中的上下文是一份问题列表，续写下一个问题可能完全合理。但用户想要的是执行指令而不是延续文本格式。

**Language modeling ≠ assisting users。**

模型的架构不必因此改变，主要改变的是训练数据和优化目标。第 10–11 页把传统的单任务 fine-tuning 扩展到大量任务的 fine-tuning：从预训练参数出发，学习多种任务行为。

## 2. Instruction Fine-tuning 如何工作？（第 12–13 页）

训练数据由多种任务的 `(instruction, output)` 配对组成，并在未见过的任务上评估泛化能力。

教学示例：

```json
{"instruction":"判断情感倾向","input":"The movie was amazing.","output":"positive"}
```

```json
{"instruction":"翻译成中文","input":"I love deep learning.","output":"我喜欢深度学习。"}
```

对于输入指令 $x$ 和正确示范 $y^*=(y_1^*,\ldots,y_T^*)$，decoder-only SFT 的常见目标是：

$$
\boxed{\mathcal L_{\text{SFT}}(\theta)=-\mathbb E_{(x,y^*)\sim\mathcal D}\left[\sum_{t=1}^{T}\log p_\theta(y_t^*\mid x,y_{<t}^*)\right]}
$$

- $x$：prompt（指令、上下文、输入、历史消息等）。
- $y^*$：示范回答。
- $y_{<t}^*$：训练时使用的真实回答前缀，而不是模型刚采样的前缀（teacher forcing）。
- $p_\theta$：当前模型对目标 token 给出的条件概率。

实现中通常对有效目标 token 的 loss 求平均；上式采用序列求和表述。对聊天模型常用 response-only masking，即不对 prompt 的 token 计算直接监督损失（但 prompt 仍参与前向计算），具体是否包含角色标记、结束 token 和历史助手消息取决于数据模板。

### 2.1 一个具体的 token 预测例子

简化序列（假设每个词都是一个 token）：

```text
[USER] Capital of France? [ASSISTANT] Paris [EOS]
```

假设模型在真实上下文下给出：

$$
p_\theta(\text{Paris}\mid x)=0.25,\qquad
p_\theta(\text{EOS}\mid x,\text{Paris})=0.8
$$

则回答序列概率是 $0.25\times0.8=0.2$，总 NLL 为：

$$
-\log 0.25-\log 0.8=-\log 0.2\approx1.6094
$$

按两个目标 token 平均得到约 $0.8047$。优化会增加示范序列的条件概率。它不会直接比较模型生成的其他回答是否也正确。

### 2.2 PyTorch：SFT 中的 shift 与 mask（教学补充）

```python
import torch
import torch.nn.functional as F


def response_only_sft_loss(logits, input_ids, response_mask):
    # logits: [B, T, V], input_ids: [B, T]
    # response_mask: [B, T], True 表示该位置 token 是监督目标
    labels = input_ids.clone()
    labels[~response_mask.bool()] = -100

    # 位置 t 的 logits 预测位置 t+1 的 token
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    return F.cross_entropy(
        shift_logits.reshape(-1, logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )
```

`-100` 是 PyTorch `cross_entropy` 默认忽略的标签值；实际训练还需排除 padding，保证每个训练 batch 存在有效监督目标。若 Hugging Face causal LM 已经在内部 shift labels，则不要重复 shift。

与之前 TinyRNNLM 代码的 `inputs = ids[:, :-1]`、`targets = ids[:, 1:]` 同理，SFT 仍然是在训练 next-token prediction，只是训练语料和监督位置发生变化。

## 3. 多任务指令训练及评测（第 12–22 页）

### 3.1 数据规模与 unseen tasks

课件第 13 页的 Super-NaturalInstructions 包含 1.6K 以上任务、300 万以上样本，覆盖分类、序列标注、改写、翻译与问答等。

为什么强调 unseen tasks，而不是仅仅随机划分同一任务的样本？

因为多任务指令模型需要学会从自然语言理解一个新任务。如果训练和测试都只是同样的情感分类，模型可能只是学到了单个任务，而不是通用指令遵循能力。

### 3.2 MMLU 与 BIG-Bench（第 14–17 页）

| Benchmark | 课件介绍 | 主要考察 |
|---|---|---|
| MMLU | 57 个知识密集型任务 | 多学科知识与选择题能力 |
| BIG-Bench | 200+ 任务 | 常识、逻辑推理、阅读理解、数学、生成等广泛能力 |

第 15 页给出天文学和高中生物学题目示例；第 16 页展示历史上的 MMLU 性能提升趋势。这些图反映的是课件所引用时期的实验与榜单，而不是当前模型排名。

评测补充：MMLU 可以测知识与某些推理表现，却不能单独衡量开放式指令遵循、安全性、工具调用或真实 Agent 的任务完成率。应避免测试数据污染和训练/测试任务泄漏。

### 3.3 FLAN-T5 的结果（第 18–20 页）

T5 是 encoder-decoder 模型，预训练采用 span corruption，即遮盖一段连续文本后让模型恢复。FLAN-T5 在此基础上使用约 1.8K 额外任务进行指令微调。

第 18 页表格中的 BIG-Bench + MMLU 归一化平均分提升：

| 参数量 | T5 → FLAN-T5 的分数变化 |
|---|---:|
| 80M | +6.1 |
| 250M | +11.6 |
| 780M | +18.8 |
| 3B | +23.2 |
| 11B | +26.6 |

这是课件特定实验的归一化分数差，不是普通准确率百分点。该实验中，大模型从指令微调得到的提升更明显，但不能据此断言任何模型都满足这一规律。

第 19–20 页展示代词消歧问题：记者和厨师将讨论他们最喜欢的菜。`their` 的指代存在歧义。微调前模型重复、改写句子而未选择答案；微调后模型识别出歧义并选择相应选项。这说明指令训练能够改善任务行为。

### 3.4 Alpaca、Self-Instruct 与 LIMA（第 21–22 页）

课件用这些研究说明，指令数据也可以由模型生成，而且优质小数据集在某些条件下可以取得较好的对齐表现。

- Self-Instruct：从种子任务出发，让 LM 生成新的指令、输入和输出，再筛选训练样本。
- Alpaca：用约 52K 个指令遵循样本微调 LLaMA 7B。
- LIMA：探索仅使用约 1,000 条高质量示范进行对齐（不意味着 1,000 条样本可以替代所有后训练）。

需要区分两个问题：预训练是否已经提供所需能力，以及后训练数据能否有效引出、塑造这些能力。SFT 可能引入新行为与知识，但不保证小规模数据能从零创造任意能力。

---

# 第二部分：RLHF 与强化学习基础

## 4. 为什么 SFT 不够？（第 24–26 页）

课件提出三类困难：人工示范昂贵；开放式任务没有唯一正确答案；token 级似然与人类对完整回答的评价并不一致。

例如，同一条翻译指令可以有多种语义正确的表达。SFT 仅给定其中一种示范，并不会自动将所有其他正确表达都作为正例。它对每个监督 token 使用相同形式的交叉熵目标；实际 loss 大小因模型概率而异，并非每一个错误的数值惩罚都相等。但该目标没有显式指定事实错误、措辞差异和标点错误之间的语义严重程度。

课件第 25 页的地震摘要示例中，忠实的摘要获得 8.0，偏离原文的内容获得 1.2。课件想优化的是**整条生成序列的奖励**，而不仅是与某个标准答案一致的 token 概率。

## 5. 将 LLM 视为强化学习策略（第 25–27 页，术语补充）

| RL 概念 | LLM 中的对应关系 |
|---|---|
| State $s_t$ | prompt 与当前生成前缀 |
| Action $a_t$ | 选择下一个 token |
| Policy $\pi_\theta(a_t\mid s_t)$ | LM 给出的下一个 token 概率分布 |
| Trajectory | 从开始到结束的回答 token 序列 |
| Reward | 对回答或过程的评分 |
| Value $V(s_t)$ | 从当前状态继续生成的预期回报 |
| Advantage $A_t$ | 当前动作相对于基准预期的好坏 |

注意：课件前半部分使用 $s$ 指完整 LM sample，并不是这里的 RL state。为避免混淆，下文统一使用 $x$ 表示 prompt、$y$ 表示完整回答、$\pi_\theta$ 表示策略。

$$
\pi_\theta(y\mid x)=\prod_{t=1}^T\pi_\theta(y_t\mid x,y_{<t})
$$

在一次问答的简化设定中，令 $R(x,y)\in\mathbb R$ 表示最终回答奖励，训练目标就是：

$$
\boxed{J(\theta)=\mathbb E_{x\sim\mathcal D,\ y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]}
$$

期望表示对可能产生的回答按其采样概率加权。假设只有两种回答：A 奖励 8，生成概率 0.3；B 奖励 1.2，生成概率 0.7，则：

$$
J=0.3\times8+0.7\times1.2=3.24
$$

若更新后 A 的概率变成 0.8，B 变为 0.2，则 $J=6.64$。RL 的目标是提高期望奖励，而不是要求模型记住某一条唯一正确的示范。

## 6. REINFORCE / Policy Gradient（第 27–29 页）

这是本讲第一段关键数学推导。奖励可能来自人工选择、程序运行成功、单元测试等，不一定能对模型参数求导。如何训练？

### 6.1 从目标函数出发

暂时固定 prompt $x$，省略条件 $x$：

$$
J(\theta)=\mathbb E_{y\sim\pi_\theta}[R(y)]=\sum_y\pi_\theta(y)R(y)
$$

假设奖励函数在本次策略更新中固定，不直接依赖 $\theta$。梯度为：

$$
\nabla_\theta J(\theta)=\sum_y R(y)\nabla_\theta\pi_\theta(y)
$$

理论上所有可能回答都参与求和。但语言模型的回答空间随长度指数增长，不能枚举。

### 6.2 Log-derivative trick（对数导数技巧）

回忆神经网络中学过的链式法则。令 $f(\theta)=\pi_\theta(y)>0$：

$$
\nabla_\theta\log f(\theta)=\frac{1}{f(\theta)}\nabla_\theta f(\theta)
$$

两边乘回 $f(\theta)$：

$$
\boxed{\nabla_\theta\pi_\theta(y)=\pi_\theta(y)\nabla_\theta\log\pi_\theta(y)}
$$

代入原来的梯度：

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\sum_y R(y)\pi_\theta(y)\nabla_\theta\log\pi_\theta(y)\\
&=\boxed{\mathbb E_{y\sim\pi_\theta}[R(y)\nabla_\theta\log\pi_\theta(y)]}
\end{aligned}
$$

这就是 REINFORCE 的核心。梯度从奖励函数外部转移到了模型自身的 log probability 上。只要模型概率可微，就可以利用一个不可微的固定奖励函数训练策略。

### 6.3 Monte Carlo sampling（蒙特卡洛采样）

从当前模型独立采样 $m$ 个回答 $y_1,\ldots,y_m$，以样本均值近似期望：

$$
\nabla_\theta J(\theta)\approx\frac1m\sum_{i=1}^m R(y_i)\nabla_\theta\log\pi_\theta(y_i)
$$

梯度上升更新：

$$
\theta_{k+1}=\theta_k+\alpha\frac1m\sum_{i=1}^m R(y_i)\nabla_{\theta_k}\log\pi_{\theta_k}(y_i)
$$

在 PyTorch 中通常使用梯度下降优化器，因此构造带负号的 surrogate loss：

$$
\mathcal L_{\text{PG}}=-\frac1m\sum_{i=1}^m R(y_i)\log\pi_\theta(y_i)
$$

这里将采样得到的 token 与奖励固定，再重新计算这些 token 的 log probability 进行反向传播；无需对离散采样操作求导。该 surrogate 的梯度在正确的 on-policy 采样条件下估计目标梯度，其数值并不是负期望奖励本身。

### 6.4 手算：奖励怎样改变 logits？

考虑只有 A、B 两个动作，当前 logits 为 $z_A=z_B=0$，因此概率均为 0.5。若采样到 A 且 $R(A)=2$：

$$
\frac{\partial\log p(A)}{\partial z_A}=1-p(A)=0.5,
\qquad
\frac{\partial\log p(A)}{\partial z_B}=-p(B)=-0.5
$$

乘以奖励后，梯度上升方向为 $[1,-1]$。取学习率 $0.1$，更新 logits 为 $[0.1,-0.1]$：

$$
p_{\text{new}}(A)=\frac{e^{0.1}}{e^{0.1}+e^{-0.1}}\approx0.5498
$$

A 再次被采样的概率上升。如果奖励为负，则这个样本的梯度方向反转。对于共享参数的复杂模型，多个样本的梯度可能相互作用，不能保证每条正奖励回答的概率在每次更新中都上升。

### 6.5 为什么需要 baseline / advantage？（教学补充）

假设每条回答奖励都为 100，实际上任何回答都一样好，期望策略梯度应为零；有限样本的 REINFORCE 更新却会因随机采样产生噪声。

可以减去一个不依赖当前采样动作的 baseline $b(x)$：

$$
A(x,y)=R(x,y)-b(x)
$$

$$
\nabla J=\mathbb E[A(x,y)\nabla_\theta\log\pi_\theta(y\mid x)]
$$

因为 $\mathbb E_{y\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(y\mid x)]=\nabla_\theta\sum_y\pi_\theta(y\mid x)=0$，合法 baseline 不改变期望梯度，却可以降低方差。

例如奖励 8 不一定值得鼓励：如果基准预期是 9，那么优势 $A=-1$，这次表现比预期差。

### 6.6 可运行的 REINFORCE 实验（教学补充）

只用两个动作来观察策略学习，不依赖大型模型。这里使用固定 baseline 以便理解。

```python
import torch


def main():
    torch.manual_seed(42)
    logits = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.Adam([logits], lr=0.05)
    reward_table = torch.tensor([8.0, 1.2])
    baseline = 4.6

    for step in range(200):
        policy = torch.distributions.Categorical(logits=logits)
        actions = policy.sample((32,))
        rewards = reward_table[actions]
        advantages = rewards - baseline
        log_probs = policy.log_prob(actions)
        loss = -(advantages.detach() * log_probs).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == 199:
            probs = logits.detach().softmax(dim=-1)
            expected_reward = (probs * reward_table).sum()
            print(step, probs.tolist(), expected_reward.item())


if __name__ == "__main__":
    main()
```

观察重点：A 的概率逐渐接近 1，期望奖励逐渐接近 8。该实验不包含 KL 约束、语言模型、value model 或 PPO。

## 7. PPO：Proximal Policy Optimization（第 30 页）

Vanilla REINFORCE 存在高方差、训练不稳定和采样效率低等问题。PPO 的基本思想是限制更新的激进程度，而不是让策略为了某个奖励立即发生巨大变化。

### 7.1 Probability ratio

课件用完整 sample 的概率比做简化说明：

$$
r_i(\theta)=\frac{\pi_\theta(y_i\mid x)}{\pi_{\text{old}}(y_i\mid x)}
$$

- $\pi_{\text{old}}$：收集本轮 rollout 时的旧策略，更新期间其 log probability 固定。
- $\pi_\theta$：正在优化的当前策略。
- $r_i=1$：该回答概率未改变；$r_i=1.2$：相对于旧策略增加 20%。

实际 LLM PPO 通常在 token/action 层面计算 ratio，而不是直接对长序列概率做除法：

$$
r_t(\theta)=\exp\big(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\text{old}}(a_t\mid s_t)\big)
$$

### 7.2 PPO clipped objective

$$
\boxed{L^{\text{CLIP}}(\theta)=\mathbb E\left[\min\left(r_t(\theta)A_t,\ \operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t\right)\right]}
$$

PPO 最大化这个 objective，常见教学取值 $\epsilon=0.2$。此时 clip 区间为 $[0.8,1.2]$。

### 7.3 用四个具体数字理解 min 和 clip

假设 $\epsilon=0.2$：

| 优势 $A$ | ratio $r$ | 原始 $rA$ | 裁剪后 $\operatorname{clip}(r)A$ | min 的结果 |
|---:|---:|---:|---:|---:|
| +2 | 1.1 | 2.2 | 2.2 | 2.2 |
| +2 | 1.5 | 3.0 | 2.4 | 2.4 |
| −2 | 0.6 | −1.2 | −1.6 | −1.6 |
| −2 | 1.5 | −3.0 | −2.4 | −3.0 |

当优势为正、ratio 超过 1.2 时，继续提高该动作概率不再增加这一项 clipped objective；当优势为负、ratio 低于 0.8 时，继续降低其概率同样不再增加这一项 objective。

反方向的坏更新仍然受到惩罚。**PPO clipping 不是把参数或所有真实概率比硬性限制在区间内，也不是严格 KL 上界。** 共享参数更新仍可能使 ratio 越界。

```python
import torch


def ppo_policy_loss(new_logp, old_logp, advantage, eps=0.2):
    ratio = (new_logp - old_logp.detach()).exp()
    advantage = advantage.detach()
    unclipped = ratio * advantage
    clipped = ratio.clamp(1 - eps, 1 + eps) * advantage
    return -torch.minimum(unclipped, clipped).mean()
```

这只是 PPO policy loss；完整 PPO 通常还有 value loss、优势估计、rollout 管理、padding mask 等，也可能使用 entropy bonus 与 KL 控制。

### 7.4 Actor-Critic 与 GAE（第 53、58 页图示，公式补充）

Actor 是生成 token 的策略 LM；Critic/Value Model 预测当前前缀的预期未来回报。Reward Model 对生成结果评分；它不是 Critic。

Temporal Difference error：

$$
\delta_t=r_t^{\text{reward}}+\gamma V(s_{t+1})-V(s_t)
$$

GAE（Generalized Advantage Estimation）：

$$
\hat A_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}
$$

其中 $\gamma$ 是折扣因子，$\lambda$ 调节偏差与方差，终止状态的后续价值按任务定义处理（通常置零）。这里的 $r_t^{\text{reward}}$ 是即时奖励，不是 PPO ratio。

---

# 第三部分：Reward Model 与经典 RLHF

## 8. 为什么训练 Reward Model？（第 31–34 页）

如果每生成一条回答都让人打分，训练成本极高。课件提出训练独立奖励模型 $R_\phi(x,y)$，用已标注偏好数据学习对回答的标量评分。

人工绝对打分也存在校准困难：同一回答可能被不同标注者打 4.1、6.6 或 3.2 分。相比之下，问哪一条回答更好往往更容易。

课件第 33 页把地震摘要按质量排序：忠实摘要 > 有事实夸大的摘要 > 偏离原文的内容。由比较得到偏好样本：

```json
{"prompt":"总结地震新闻","chosen":"发生地震，造成轻微财产损失，无人受伤。","rejected":"发生地震，造成严重破坏。"}
```

这里的 `chosen` 是偏好胜者，不保证是绝对正确答案；`rejected` 是在该比较中较差的一方。

### 8.1 Reward Model 的网络结构（教学补充）

```text
Prompt + Response tokens
         ↓
Transformer backbone
         ↓
Selected hidden state [B, H]
         ↓
Linear(H, 1)
         ↓
Scalar reward [B, 1]
```

常见实现会取最后一个有效 token 的隐藏状态，再通过标量输出头评分；具体模型可以采用其他池化方式。不要把 reward head 与 LM head 混淆：LM head 输出词表 logits `[B,T,V]`，reward head 输出每条回答的分数。

## 9. Bradley–Terry 偏好模型（第 33 页）

记 $y_w$ 为 winning/chosen response，$y_l$ 为 losing/rejected response。用两个回答的奖励差定义人类偏好概率：

$$
P(y_w\succ y_l\mid x)=\frac{e^{R_\phi(x,y_w)}}{e^{R_\phi(x,y_w)}+e^{R_\phi(x,y_l)}}
$$

分子分母同除 $e^{R_\phi(x,y_w)}$：

$$
P(y_w\succ y_l\mid x)=\frac{1}{1+e^{-(R_w-R_l)}}=\sigma(R_w-R_l)
$$

因此对已标注偏好取负对数似然：

$$
\boxed{\mathcal L_{\text{RM}}(\phi)=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D}\log\sigma(R_\phi(x,y_w)-R_\phi(x,y_l))}
$$

这本质是对成对偏好的二分类交叉熵。与分类网络学过的 BCE 很接近，这里 logit 不是单独一个 reward，而是两个 reward 的差。

### 9.1 手算 loss

| $R_w$ | $R_l$ | 差值 | 偏好概率 | loss |
|---:|---:|---:|---:|---:|
| 3 | 1 | 2 | 0.8808 | 0.1269 |
| 1 | 1 | 0 | 0.5 | 0.6931 |
| 1 | 3 | −2 | 0.1192 | 2.1269 |

胜者分数越高于败者，loss 越小。

一个重要性质：对同一个 prompt 的所有回答同时加上常数 $c(x)$，奖励差不变。因此偏好数据约束的是相对分数，而不天然提供跨 prompt 的绝对分数标尺。这个性质将在 DPO 的推导中再次出现。

```python
import torch.nn.functional as F


def reward_model_loss(chosen_rewards, rejected_rewards):
    return -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
```

`F.logsigmoid` 比先 `sigmoid` 再 `log` 通常更数值稳定。

### 9.2 先验证 Reward Model，再优化策略（第 34 页）

课件引用 Stiennon 等人的实验：随着 RM 大小及标注数据量增大，held-out 偏好预测准确率提升，并接近单个人类评估者的水平。

常用的验证指标：

$$
\text{Pairwise Accuracy}=\frac1N\sum_{i=1}^N\mathbf 1[R_\phi(x_i,y_{w,i})>R_\phi(x_i,y_{l,i})]
$$

实际还应检查数据分布外泛化、长度偏差、事实性、不同用户群的偏好差异以及模型分数校准。单独的 pairwise accuracy 高，并不能保证在后续策略产生的所有新回答上评分准确。

## 10. KL Divergence：为什么不能只追求奖励？（第 35 页）

若模型单纯最大化 RM 评分，它可能逐步丢失原有语言能力，甚至找到 RM 的漏洞。于是课件引入一个固定参考模型 $\pi_{\text{ref}}$（通常是 SFT 模型的冻结副本，课件使用预训练或已指令微调模型的记号）。

单条回答的 regularized reward：

$$
\boxed{R_{\text{reg}}(x,y)=R_\phi(x,y)-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}}
$$

对当前策略采样取期望：

$$
\boxed{J_{\text{RLHF}}(\theta)=\mathbb E_{y\sim\pi_\theta}[R_\phi(x,y)]-\beta D_{\text{KL}}(\pi_\theta(\cdot\mid x)\Vert\pi_{\text{ref}}(\cdot\mid x))}
$$

KL 散度定义：

$$
D_{\text{KL}}(p\Vert q)=\sum_y p(y)\log\frac{p(y)}{q(y)}
$$

- $D_{\text{KL}}\ge 0$，分布一致时为 0（在共同支持集等通常条件下）。
- KL 不对称，不是数学意义上的距离。
- 单个样本的 log ratio 可以为负；非负的是期望 KL。
- $\beta$ 越大，固定奖励尺度下通常越强调不偏离 reference。

### 10.1 手算 KL penalty

参考模型：$q(A)=q(B)=0.5$；当前策略：$p(A)=0.8,p(B)=0.2$。

$$
\begin{aligned}
D_{\text{KL}}(p\Vert q)&=0.8\log(0.8/0.5)+0.2\log(0.2/0.5)\\
&\approx0.1927
\end{aligned}
$$

若 $\beta=0.5$，期望惩罚约 0.0964。使用前面的奖励 8 和 1.2，目标从 6.64 变为约 6.5436。

LLM 中序列 log ratio 可以写成 token log ratio 之和：

$$
\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}=\sum_t\left[\log\pi_\theta(y_t\mid x,y_{<t})-\log\pi_{\text{ref}}(y_t\mid x,y_{<t})\right]
$$

因此不需要显式计算极小的完整序列概率。实际训练可在 token 层面构造 KL 奖励或使用其他 KL 估计器。

### 10.2 三种策略角色必须分清

| 模型 | 参数是否更新 | 作用 |
|---|---|---|
| Current policy $\pi_\theta$ | 是 | 生成并学习更高奖励的行为 |
| Old policy $\pi_{\text{old}}$ | 单轮更新内固定，后续刷新 | PPO importance ratio 的分母 |
| Reference policy $\pi_{\text{ref}}$ | 通常冻结 | KL 约束的长期锚点 |

Old policy 和 reference policy 即使初始来自相同模型，也不是同一个角色。PPO clip 控制局部更新，reference KL 则约束相对于参考模型的偏移。

## 11. RLHF 完整训练流程（第 35–37 页）

经典三阶段流程：

```mermaid
flowchart TD
    A[Pretrained LM] --> B[人工示范数据 SFT]
    B --> C[SFT 模型]
    C --> D[对相同 prompt 采样多个回答]
    D --> E[标注者比较排序]
    E --> F[训练 Reward Model]
    C --> G[初始化可训练 Policy]
    C --> H[冻结 Reference]
    G --> I[生成 Rollout]
    F --> J[奖励评分]
    I --> J
    H --> K[KL 约束]
    I --> K
    J --> L[计算 Advantage]
    K --> L
    L --> M[PPO 更新 Policy]
    M --> G
```

实际 PPO 常需额外的 Value Model（Critic）用于优势估计。RM 与 reference 通常冻结，而 actor 与 critic 在 RL 阶段训练。模型实现可以共享部分参数，不必机械理解为四个完全独立的物理进程。

第 37 页摘要任务实验显示，human feedback 方法比仅 pretraining 或 supervised fine-tuning 在人工偏好比较上更受偏好；这是一项特定任务与实验设计的结果，不等同于 RLHF 在任何任务中都必胜。

---

# 第四部分：InstructGPT、ChatGPT 与奖励优化的局限

## 12. InstructGPT：将 RLHF 扩展到通用指令（第 39–42 页）

课件展示 Ouyang 等人（2022）的三阶段训练流程，并以约 30K 个任务/prompt 的规模说明其覆盖范围。这里不要把课件中的 tasks 理解为 30,000 个彼此独立的学科或任务类型，也不要将图中的数字等同于各阶段训练数据的总量。

第 40 页列出三种标注者构造任务的方式：

| 数据来源 | 含义 |
|---|---|
| Plain | 标注者直接设计不同类型的任务 |
| Few-shot | 指令附带多个输入与输出示例 |
| User-based | 根据实际 API 用户需求构造 prompt |

第 41–42 页的登月解释、青蛙诗歌案例显示，GPT-3 可能继续生成类似题目，InstructGPT 则直接执行用户指令。

这里的关键不是模型突然从无到有地学会写诗，而是训练改变了它在给定用户输入时更倾向于产生哪类输出。具体能力也可能随训练发生变化。

## 13. ChatGPT：从单轮指令到对话（第 43–45 页）

课件引用早期 ChatGPT 的公开训练介绍：人工训练员扮演用户与助手，构造对话示范；随后对模型生成的替代回答进行排序，训练 RM，再利用 PPO 进行策略优化，并进行多轮迭代。

传统单轮样本：

```text
User: What is gradient descent?
Assistant: Gradient descent is an optimization method ...
```

多轮对话样本：

```text
User: What is gradient descent?
Assistant: Gradient descent is an optimization method ...
User: Can you show me a numerical example?
Assistant: Suppose f(x) = x² and x = 3 ...
```

多轮场景需要模型根据历史消息理解当前任务、指代、约束等。训练数据格式和偏好评估均可考虑对话上下文。

这是课件对早期 ChatGPT 方法的历史说明，不代表后续所有 ChatGPT 模型都遵循同一套未变化的训练流程；完整训练数据、超参数与模型细节并未在本课件披露。

## 14. PPO、DPO 与 Best-of-N 的对照实验（第 46–47 页）

课件第 46 页引用 Dubois 等人（2023）的受控比较，报告 GPT-4 模拟反馈与人类反馈下的 win-rate。部分数值如下（原图为百分数，此处省略误差范围）：

| 方法 | Simulated win-rate | Human win-rate |
|---|---:|---:|
| PPO | 46.8% | 55.1% |
| DPO | 46.8% | 未报告 |
| Best-of-1024 | 45.0% | 50.7% |
| SFT 52k | 39.2% | 40.7% |
| SFT 10k | 36.7% | 44.3% |

不要将不同评价者的分数直接互换，也不要根据这张表断言 DPO 的人类胜率等于 PPO。它们是特定实验设置中的比较结果。

Best-of-N（教学补充）：对同一个问题采样 N 个回答，用 RM 或验证器打分，然后选最高分。它可以只发生在推理阶段，无需改变 LM 权重；但生成成本随采样量增加，并可能放大评分器漏洞。与 PPO/DPO 的训练时参数优化不同。

第 47 页显示 RLHF 后回答更详细、列表组织更清晰。偏好训练可以塑造回答风格，但这并不证明事实正确率同步提升。

## 15. Reward hacking 与 reward model over-optimization（第 49–51 页）

### 15.1 Reward hacking：代理目标不等于真实目标

课件第 49 页用游戏奖励漏洞说明：若评分机制只奖励某些行为，策略可能重复刷分，而不是完成设计者真正希望完成的任务。

LLM 类似：如果标注者喜欢措辞自信、排版清晰的回答，RM 可能把这些表面特征误当成真实质量。模型在优化 RM 时，就可能越来越擅长获得高分，却不一定越来越正确。

教学案例：

```text
问题：请引用可靠来源分析某项数据。
回答 A：目前没有足够证据，以下是可确认的范围……
回答 B：给出一份非常详细、语气肯定、但引用虚构的分析。
```

如果评分器更喜欢回答 B 的风格，优化就会偏离真实目标。

### 15.2 过度优化曲线（第 51 页）

课件展示两条曲线：随着模型相对于监督基准的 KL 增大，RM 预测的偏好率不断上升；实际人类偏好率先上升，之后下降，甚至明显低于最初水平。

这说明 reward model 是目标的代理（proxy），而不是目标本身。优化越强，模型越可能找到评分器的盲点，尤其当生成分布远离 RM 的训练数据分布时。

可用下式表达这类错位：

$$
R_{\text{proxy}}(x,y)=R_{\text{true}}(x,y)+\varepsilon(x,y)
$$

其中 $\varepsilon$ 表示评分误差。这是教学抽象，不是课件提供的一个可直接测量的真实奖励函数。优化代理奖励时，可能同时放大正向误差。

KL 约束、合理的早停、独立评测、事实验证与持续检查评分器，都是缓解方式，但没有任何一项保证完全消除 reward hacking 或 hallucination。

---

# 第五部分：DPO（Direct Preference Optimization）

## 16. 为什么需要 DPO？（第 53 页）

经典 PPO-based RLHF 较复杂：在线生成 rollout 慢，需要拟合 value function，策略优化计算成本较高，对超参数也可能敏感。课件第 53 页给出 actor、reward、reference、value model 与 GAE 等组成的训练流程。

DPO 的出发点是：如果 KL 正则化的奖励最大化问题存在解析形式的最优策略，是否可以用策略本身表达奖励，并直接使用偏好对训练？

在标准离线 DPO 中，通常不需要独立训练 RM、不需要在线 rollout，也不需要 PPO 的 critic；但仍需要偏好数据和参考策略的 log probabilities（可预计算）。

## 17. DPO 的数学推导（第 54–55 页）

这部分是全讲最关键的数学内容。先固定一个 prompt $x$，定义：

- $\pi_{\text{ref}}(y\mid x)$：固定参考模型，对应课件的 $p^{PT}$。
- $\pi_\theta(y\mid x)$：待优化模型，对应课件的 $p_\theta^{RL}$。
- $r(x,y)$：概念上的奖励函数（先假设固定）。
- $\beta>0$：KL 正则化系数。
- $y_w,y_l$：偏好对中的胜者、败者。

### 17.1 第一步：回到 RLHF 目标

$$
\max_\pi\ \mathbb E_{y\sim\pi(\cdot\mid x)}\left[r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\right]
$$

展开期望：

$$
J(\pi)=\sum_y\pi(y\mid x)\left[r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\right]
$$

优化的是回答概率分布；它必须满足 $\sum_y\pi(y\mid x)=1$。为说明解析解，先假设可以在分布空间自由优化，参考分布在相关支持集上为正，且归一化常数有限。实际神经网络只能近似实现这样的最优分布。

### 17.2 第二步：推出最优策略（课件给出结论，以下补全证明）

把括号内奖励写成 log 的形式：

$$
\begin{aligned}
r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
&=\beta\log\frac{\pi_{\text{ref}}(y\mid x)e^{r(x,y)/\beta}}{\pi(y\mid x)}
\end{aligned}
$$

令归一化常数（partition function）为：

$$
Z(x)=\sum_y\pi_{\text{ref}}(y\mid x)e^{r(x,y)/\beta}
$$

定义一个合法分布：

$$
q(y\mid x)=\frac{\pi_{\text{ref}}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}
$$

此时原目标可以改写为：

$$
\begin{aligned}
J(\pi)
&=\beta\sum_y\pi(y\mid x)\log\frac{Z(x)q(y\mid x)}{\pi(y\mid x)}\\
&=\beta\log Z(x)-\beta D_{\text{KL}}(\pi\Vert q)
\end{aligned}
$$

由于 $Z(x)$ 不依赖待优化的分布 $\pi$，最大化 $J$ 等价于最小化 $D_{\text{KL}}(\pi\Vert q)$。KL 最小为 0，在 $\pi=q$ 时取得。因此：

$$
\boxed{\pi^*(y\mid x)=\frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)e^{r(x,y)/\beta}}
$$

直观解释：以 reference probability 为基础，再用指数化奖励进行加权，然后重新归一化。奖励越高，获得的相对权重越大；$\beta$ 越大，奖励造成的权重变化越温和。

### 17.3 手算闭式解

假设只有两个回答，reference 概率均为 0.5，奖励分别为 2 和 0，$\beta=1$。

$$
Z(x)=0.5e^2+0.5e^0\approx4.1945
$$

$$
\pi^*(A)=\frac{0.5e^2}{Z(x)}\approx0.8808,
\quad \pi^*(B)\approx0.1192
$$

注意最优策略不是让 A 的概率直接等于 1，因为 KL 惩罚使策略保留一定参考分布的行为。

### 17.4 第三步：反过来使用策略表达奖励

从最优策略的闭式解出发，对两边取 log：

$$
\log\pi^*(y\mid x)=\log\pi_{\text{ref}}(y\mid x)+\frac{r(x,y)}{\beta}-\log Z(x)
$$

我们真正想要的是 $r(x,y)$，因此把它单独写出来：

$$
\boxed{r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x)}
$$

课件用可训练策略 $\pi_\theta$ 进行奖励的重新参数化。更精确地说，在固定 reference 与 $\beta$ 的条件下，可以为满足支持集要求的策略定义一个对应的隐式奖励，至多相差一个仅依赖 $x$ 的加法常数。不是说任意尚未训练的策略已经等于某个预先给定真实奖励的最优策略。

$$
r_\theta(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+c(x)
$$

其中 $c(x)$ 对同一 prompt 的所有回答相同。这样，策略和参考模型的 log probability ratio 可以用来表示奖励差。

### 17.5 第四步：代回 Bradley–Terry 偏好模型

之前的 RM loss 是：

$$
\mathcal L=-\mathbb E\left[\log\sigma(r_\theta(x,y_w)-r_\theta(x,y_l))\right]
$$

现在计算奖励差：

$$
\begin{aligned}
r_\theta(x,y_w)-r_\theta(x,y_l)
&=\left[\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}+c(x)\right]\\
&\quad-\left[\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}+c(x)\right]\\
&=\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}
\end{aligned}
$$

**为什么 $Z(x)$ 不需要真的算出来？** 因为 chosen 和 rejected 来自同一个 prompt；同一个 $c(x)=\beta\log Z(x)$ 相减抵消。若比较的是不同 prompt 的回答，就不能直接使用这个抵消结论。

最终得到 DPO loss：

$$
\boxed{\mathcal L_{\text{DPO}}(\theta)=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)\right]}
$$

训练时直接对 $\theta$ 求导。无须先拟合显式 RM 再使用 PPO 最大化它的分数。

## 18. 如何直观理解 DPO Loss？

令：

$$
u_w=\log\pi_\theta(y_w\mid x)-\log\pi_{\text{ref}}(y_w\mid x)
$$

$$
u_l=\log\pi_\theta(y_l\mid x)-\log\pi_{\text{ref}}(y_l\mid x)
$$

$$
z=\beta(u_w-u_l),\qquad \ell=-\log\sigma(z)=\log(1+e^{-z})
$$

DPO 希望 $u_w>u_l$：相对于 reference，chosen 的概率提升（或减少得更少）应大于 rejected 的概率提升。

### 18.1 手算四个 log probability

| 回答 | Policy log probability | Reference log probability | 相对 log ratio |
|---|---:|---:|---:|
| chosen | −1.0 | −2.0 | +1.0 |
| rejected | −3.0 | −2.0 | −1.0 |

若 $\beta=0.5$：

$$
z=0.5[(-1+2)-(-3+2)]=1
$$

$$
\ell=-\log\sigma(1)\approx0.3133
$$

当初始 policy 与 reference 完全一致时，$u_w=u_l=0$，loss 为 $-\log0.5\approx0.6931$。这并不意味着参考模型真的对两个回答赋予相同概率；只是相对于自身的概率变化都是 0。

### 18.2 DPO 如何反向传播？（补充推导）

令 $\ell=\log(1+e^{-z})$，则：

$$
\frac{\partial\ell}{\partial z}=\sigma(z)-1=-\sigma(-z)
$$

参考模型冻结，故：

$$
\boxed{\nabla_\theta\ell=-\beta\sigma(-z)\left[\nabla_\theta\log\pi_\theta(y_w\mid x)-\nabla_\theta\log\pi_\theta(y_l\mid x)\right]}
$$

梯度下降在单个偏好对的梯度中推动 chosen 相对于 rejected 的 log probability margin 增大；错误排序的样本通常获得较大的权重 $\sigma(-z)$，已经满足偏好的样本权重变小。

重要细节：DPO 优化的是相对 margin，不保证 chosen 的绝对概率一定增加。模型可能通过更强地降低 rejected 的概率改善 margin，甚至同时降低两个回答的概率。不能简单认为它是对 chosen 做 SFT、对 rejected 做相反 SFT。

### 18.3 PyTorch 实现：从 token logits 得到 DPO loss

```python
import torch
import torch.nn.functional as F


def sequence_log_probs(logits, input_ids, response_mask):
    # logits: [B, T, V]
    # input_ids: [B, T]
    # response_mask: [B, T]，排除 prompt 和 padding
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    labels = input_ids[:, 1:]
    token_log_probs = log_probs.gather(
        dim=-1,
        index=labels.unsqueeze(-1),
    ).squeeze(-1)  # [B, T-1]

    valid = response_mask[:, 1:].bool()
    token_log_probs = token_log_probs.masked_fill(~valid, 0.0)
    return token_log_probs.sum(dim=-1)  # [B]


def dpo_loss(policy_chosen, policy_rejected,
             ref_chosen, ref_rejected, beta=0.1):
    chosen_ratio = policy_chosen - ref_chosen.detach()
    rejected_ratio = policy_rejected - ref_rejected.detach()
    preference_logits = beta * (chosen_ratio - rejected_ratio)
    return -F.logsigmoid(preference_logits).mean()
```

对于真实 LM：分别计算 chosen 与 rejected 在相同 prompt 下的 sequence log probability。可以在 batch 维度拼接两种序列提高效率。注意 `gather` 的标签应是合法 token ID，不能把 `-100` 直接送入这里作为索引；padding 用有效 pad token ID，并通过 mask 排除。确保 tokenizer、chat template、response mask、结束 token 处理在 policy 与 reference 之间一致。

原始 DPO 使用回答 token 的 log probability 求和，而不是随意取平均。长度归一化可能改变优化目标；长度偏差是实际偏好训练中需要专门考虑的问题。

### 18.4 最小可运行 DPO 实验（不需要下载模型）

```python
import torch
import torch.nn.functional as F


def main():
    # 玩具模型：一个 prompt 对应两个互斥的完整回答
    reference_logits = torch.tensor([0.0, 0.0])
    policy_logits = torch.nn.Parameter(reference_logits.clone())
    optimizer = torch.optim.Adam([policy_logits], lr=0.05)
    beta = 0.5

    # A 为 chosen，B 为 rejected
    ref_logp = reference_logits.log_softmax(dim=-1)

    for step in range(100):
        policy_logp = policy_logits.log_softmax(dim=-1)
        margin = beta * (
            (policy_logp[0] - ref_logp[0])
            - (policy_logp[1] - ref_logp[1])
        )
        loss = -F.logsigmoid(margin)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 20 == 0 or step == 99:
            print(step, 'loss=', loss.item(),
                  'probs=', policy_logits.detach().softmax(-1).tolist())


if __name__ == "__main__":
    main()
```

单一偏好对会推动二选一 toy policy 逐渐偏向 A。这个实验只是演示 DPO 目标，并不表示真实语言模型会以同样速度收敛，也不保证 DPO 训练后的实际 KL 一定很小。

## 19. DPO 与 PPO 的区别（第 56–57 页）

第 56 页将两条路径并列展示：传统 RLHF 先从 preference data 学习 reward model，再采样、评分并进行强化学习；DPO 从 preference data 直接训练 LM。课件展示 TL;DR 摘要实验中 DPO 在部分设置下优于对照方法，并提及 KTO、IPO 等变体。

第 57 页是历史开源排行榜的示意，强调 DPO 的普及程度。不能把这一页的判断当作未来或当前所有开源模型的训练现状。

| 维度 | PPO-based RLHF | 标准离线 DPO |
|---|---|---|
| 数据 | prompt、在线 rollout；RM 通常来自偏好对 | 固定 prompt/chosen/rejected |
| 显式 RM | 典型 RLHF 需要；可替换成其他奖励函数 | 不需要 |
| Value model | 常见 actor-critic PPO 需要 | 不需要 |
| Reference model | 常用 KL 锚点 | 常用冻结参考策略计算 log ratio |
| 更新方式 | policy gradient + clipping | 直接最小化 pairwise preference loss |
| 采样 | 通常需反复生成新 rollout | 训练本身可用已有偏好对 |
| 奖励反馈 | 可接收新的程序、环境或模型奖励 | 直接依赖已有偏好标签 |
| 主要工程难点 | 采样吞吐、显存、优势估计、稳定性 | 偏好数据质量、分布覆盖、长度偏差等 |

DPO 不是所有强化学习问题的替代方案。例如当训练必须依赖环境交互、执行反馈和动态探索时，在线 RL 更自然地接收这些新信号。也可以通过生成、验证、构造偏好对后再做 DPO，但那是额外的数据收集流程，不是标准离线 DPO 自身的在线探索能力。

---

# 第六部分：GRPO（Group Relative Policy Optimization）

## 20. GRPO 改进 PPO 的哪个部分？（第 58 页）

课件只用一张 DeepSeekMath（Shao et al., 2024）的流程图对比 PPO 与 GRPO。这张图的重点是移除独立 Value Model，改为对同一问题的一组生成结果进行相对奖励计算。

以下公式和实现是针对该图的教学扩展，并非课件逐行给出的内容。

```mermaid
flowchart TD
    Q[同一个 Prompt] --> P[Old Policy 采样]
    P --> Y[采样 G 个回答]
    Y --> R[Reward Model 或 Verifier 评分]
    R --> A[组内奖励中心化与标准化]
    Y --> L[Current 与 Old log probabilities]
    Y --> K[Reference KL]
    A --> U[Clipped policy objective]
    L --> U
    K --> U
    U --> N[更新 Policy]
```

### 20.1 Group-relative advantage

假设同一 prompt 生成 $G$ 个回答 $y_1,\ldots,y_G$，奖励为 $r_1,\ldots,r_G$。

$$
\bar r=\frac1G\sum_{i=1}^G r_i,
\qquad
s_r=\sqrt{\frac1G\sum_{i=1}^G(r_i-\bar r)^2}
$$

常见简化 outcome-supervised GRPO 的优势为：

$$
\boxed{\hat A_i=\frac{r_i-\bar r}{s_r+\varepsilon}}
$$

这里用总体标准差进行演示；实际实现的标准差、归一化及零方差处理可以不同。对仅在回答结束时提供 outcome reward 的简化情形，同一回答的有效生成 token 可以共享该优势。

GRPO 不需要另训练 value network 来预测 baseline，因为同一问题的多个回答提供了相对比较信号。它仍可能需要 RM、规则奖励或者其他验证器来打分，并不意味着不需要奖励。

### 20.2 手算：四个回答的组内优势

一个数学题生成四条回答，正确记为 1，错误记为 0：

$$
r=[1,0,1,0]
$$

$$
\bar r=0.5,\qquad s_r=0.5
$$

忽略很小的稳定项：

$$
\boxed{\hat A=[1,-1,1,-1]}
$$

相比组内平均表现，正确答案被强化、错误答案被抑制。如果四条答案奖励都相同，中心化后优势全部为 0；这一组不能提供奖励驱动的相对区分信号，但 KL 项等其他训练项仍可能产生梯度。

```python
import torch

rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0],
                        [1.0, 1.0, 1.0, 1.0]])  # [B, G]
mean = rewards.mean(dim=-1, keepdim=True)  # [B, 1]
std = rewards.std(dim=-1, keepdim=True, unbiased=False)
advantages = (rewards - mean) / (std + 1e-8)
print(advantages)
# tensor([[ 1., -1.,  1., -1.],
#         [ 0.,  0.,  0.,  0.]])
```

`keepdim=True` 的作用是保留 `[B, 1]` 这一维，使 `[B,G] - [B,1]` 正确广播：每个 prompt 仅与自己组内的回答比较，不应把整个 batch 的不同题目混为一组。

### 20.3 GRPO 目标的常见简化写法

$$
\begin{aligned}
J_{\text{GRPO}}(\theta)=\mathbb E\Bigg[\frac1G\sum_{i=1}^G\frac1{|y_i|}\sum_{t=1}^{|y_i|}\Big(&\min(\rho_{i,t}\hat A_i,\\
&\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i)\\
&-\beta\widehat D_{\text{KL},i,t}\Big)\Bigg]
\end{aligned}
$$

其中 $\rho_{i,t}=\pi_\theta(y_{i,t}\mid x,y_{i,<t})/\pi_{\text{old}}(y_{i,t}\mid x,y_{i,<t})$。这展示了组内优势、PPO 风格 clipping 和 reference KL 的关系；具体 GRPO 变体对长度归一化、KL、采样和奖励估计的处理并不完全相同。

PPO 与 GRPO 的关键区别是 advantage 的来源，而不是是否具有概率 ratio 或 clipping。后者可能保留这些机制，同时省去独立 critic，但生成多个回答仍然会增加 rollout 计算量。

### 20.4 PPO、DPO、GRPO 总结

| 方法 | 独立 reward model | 独立 value model | 主要优势/信号来源 | 常规训练是否在线生成 |
|---|---|---|---|---|
| PPO-based RLHF | 常见，但可用规则奖励替代 | 常见 | critic、GAE 与奖励 | 是 |
| DPO | 不需要 | 不需要 | 已有 preference pairs | 否 |
| GRPO | 可选，可用 verifier | 不需要 | 同题多样本相对奖励 | 通常是 |

## 21. 与 AI Agent、RLVR 的关系（课件延伸）

RLHF 表示使用人类反馈的一类训练方法，不是单个特定算法。PPO、GRPO 是优化策略的算法；DPO 是直接偏好优化方法。RLVR（Reinforcement Learning with Verifiable Rewards）则强调奖励来源可以由程序或环境验证。这几个概念不是同一层级的分类。

例如训练 Data Analysis Agent 完成：查询销售数据库并给出正确的月度总额。可以定义程序可验证的信号：SQL 是否成功执行、结果是否与测试集一致、是否使用授权的表、是否产生禁止的写操作。此时无需让人逐条给答案打分，也不一定需要独立 RM。

教学用奖励设计（并非真实生产系统的推荐固定权重）：

$$
R=0.8\,r_{\text{correct}}+0.1\,r_{\text{schema}}+0.1\,r_{\text{tool}}-r_{\text{violation}}
$$

其中各项分别表示结果正确、输出结构合规、工具成功与规则违反惩罚。奖励权重和规则需要独立测试；权限检查应由运行环境强制执行，不能只靠负奖励来阻止越权行为。

若同一任务让模型采样多种 SQL、分析计划和工具调用轨迹，就可构造组内相对奖励。但真正的多轮 Agent 环境还涉及长期 credit assignment、工具失败、状态变化与跨步骤验证，不能直接把一个最终答案的 toy GRPO 当成完整 Agent RL 实现。

特别要区分：LangGraph 中的 workflow 条件分支、重试、工具选择不等于强化学习。只有明确收集训练信号并更新策略参数（或其他明确的可学习策略）时，才属于这里的 RL 训练讨论。

---

# 第七部分：Human Feedback、AI Feedback 与偏差

## 22. 偏好数据究竟来自谁？（第 60–62 页）

第 60 页指出，RLHF 人工标签往往涉及跨地区、低薪标注劳动，提醒读者注意训练数据背后的劳动条件和质量管理。第 61 页引用 OpinionQA，说明标注人群的观点分布可能进入模型行为。

偏好数据不是抽象的、无偏的“全人类共同价值”。标注者的文化背景、知识水平、任务规范与评价尺度均可能影响训练结果。

第 62 页用 Starling 7B Reward Model 的地图展示：在模板问题“你来自哪里？”下，只改变回答中的国家名称，RM 可能产生不同分数。课件将其作为偏好训练产生意外影响的例子；不能仅凭图中颜色认定某个国家的人更好或更差，也不能将该模板结果泛化为所有模型、所有任务上的行为。

评测补充：可以构造 counterfactual pairs，保持回答其他部分不变，只改变不应影响评分的属性，检查 reward sensitivity；结合任务定义、不同群体和上下文分析结果，避免把评价者偏好误当作客观事实。

## 23. RLAIF：从人类反馈到 AI 反馈（第 63 页）

课件指出 RLHF 仍然需要大量数据，并提到两个降低人工标注成本的研究方向：AI feedback（Bai et al., 2022）及基于模型自身输出进行微调（Huang et al., 2022；Zelikman et al., 2022）。

RLAIF 可以由 AI 根据评价标准比较回答或生成反馈，再用于训练 reward model、构建 DPO 数据或其他训练流程。这里的 AI feedback 并不意味着无需人定义目标、核查质量或承担监督责任。

| 反馈来源 | 优点 | 局限 |
|---|---|---|
| Human feedback | 能表达复杂的人类偏好 | 成本、尺度不一致、主观性 |
| AI feedback | 可扩展、速度快、评价标准可配置 | 继承评估模型偏差，可能偏好冗长或特定风格 |
| Rule/verifier feedback | 明确任务中可复现，便于自动验证 | 覆盖范围受规则限制，可能存在漏洞 |

Self-training 也需要过滤与验证。若直接用自身错误答案不断训练，可能强化错误或降低多样性；不能将 self-training 等同于模型无条件自我进化。

## 24. 课件最后的核心结论（第 63–64 页）

RLHF 可以进一步改善 instruction fine-tuning 的行为表现，但仍存在数据、评分器及优化方面的限制。模型规模、幻觉等问题不一定能仅靠 RLHF 解决。

后训练是改变模型行为的一组方法，不是消除所有模型缺陷的万能工具。

---

# 第八部分：复习、面试与实践

## 25. 全部核心公式速查

| 方法 | 训练目标（简写） |
|---|---|
| Pretraining / SFT | $-\sum_t\log\pi_\theta(y_t\mid x,y_{<t})$ |
| REINFORCE gradient | $\mathbb E[R\nabla_\theta\log\pi_\theta(y\mid x)]$ |
| Advantage | $A=R-b$（简化） |
| Reward Model | $-\log\sigma(r_w-r_l)$ |
| PPO | $\mathbb E[\min(\rho A,\operatorname{clip}(\rho)A)]$（最大化） |
| KL-regularized RLHF | $\mathbb E[R]-\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})$（最大化） |
| DPO optimal policy | $\pi^*=\pi_{\mathrm{ref}}e^{r/\beta}/Z(x)$ |
| DPO loss | $-\log\sigma(\beta(u_w-u_l))$，$u=\log(\pi_\theta/\pi_{\mathrm{ref}})$ |
| GRPO group advantage | $(r_i-\bar r)/(s_r+\varepsilon)$ |

所有涉及期望的公式在真实训练中需对样本、prompt 或 token 按实现规定求平均；此表省略部分 mask、序列长度及其他正则项。

## 26. 常见误区

| 错误理解 | 正确理解 |
|---|---|
| 预训练就是训练 ChatGPT 式助手 | 预训练目标不直接要求执行用户意图 |
| SFT 与预训练使用完全不同的模型结构 | 可以沿用同一 Transformer，主要变化是数据与目标位置 |
| RL 奖励必须可微 | policy gradient 可以使用不可微的固定奖励信号 |
| Reward Model 就是 Critic | RM 评价结果；Critic 估计状态的预期未来回报 |
| PPO clipping 会严格限制所有概率比 | 它裁剪 surrogate objective，不是硬约束 |
| Reference policy 等于 old policy | reference 是长期锚点；old policy 用于本轮 rollout 与 ratio |
| 单条回答的 KL 惩罚一定为正 | 单样本 log ratio 可负，期望 KL 非负 |
| DPO 不需要偏好数据 | DPO 直接依赖偏好对，只省去显式 RM 和在线 PPO 阶段 |
| DPO 保证 chosen 概率绝对增加 | 优化的是相对于 reference 的 chosen/rejected margin |
| GRPO 不需要 Reward Model 就是不需要 reward | 它省去独立 value model，仍需要评分信号 |
| Reward 越高模型一定越好 | 代理奖励可能被过度优化或利用漏洞 |
| Agent 执行工具就是 Agent RL | 执行本身是推理/环境交互，RL 还涉及策略学习 |

## 27. 自测题及参考答案

### Q1. 为什么用交叉熵进行 SFT 仍然无法完整表达偏好？

SFT 监督示范 token 的条件概率；偏好通常评价整个回答，可能存在多个正确答案，并且事实错误与表达差异的严重程度不同。二者的优化目标不完全相同。

### Q2. REINFORCE 为什么能使用不可微的奖励？

通过 log-derivative trick 把梯度写成 $\mathbb E[R\nabla\log\pi_\theta]$。在奖励固定的情况下，无需求 $\nabla_\theta R$，只需计算策略 log probability 对参数的梯度。

### Q3. 两条回答的 reward 差为 0，Bradley–Terry loss 是多少？

$\sigma(0)=0.5$，因此 $-\log0.5\approx0.6931$。

### Q4. PPO 的优势为 −2，ratio 为 0.5，clip epsilon 为 0.2，目标项是多少？

原始项 $0.5\times(-2)=-1$；裁剪项 $0.8\times(-2)=-1.6$；取 min 得 −1.6。继续降低这个 ratio 不会增加该样本的裁剪目标。

### Q5. 为什么 DPO 的 partition function 能抵消？

它仅依赖 prompt $x$，同一 prompt 下的两个回答拥有同一个常数项。Bradley–Terry 使用奖励差，因此常数相减为零。

### Q6. DPO 初始化时 policy 与 reference 相同，loss 一定是多少？

在标准 DPO、每个偏好对的两个有效 log probability 均有限且没有额外辅助损失时，relative margin 为 0，单对 loss 为 $\log2\approx0.6931$。

### Q7. GRPO 如何代替 critic？

通过在同一 prompt 上采样多条回答，并计算组内奖励的相对优势来构造 policy gradient 信号，不必用独立 value model 预测基准价值。

### Q8. GRPO 一组奖励为 [2,2,2,2] 时发生什么？

平均值为 2，中心化奖励为 0，使用稳定项后优势全部为 0；该组没有相对奖励区分信号。KL 等辅助项不一定为零。

### Q9. 一个模型 RM 分数变高，但真实任务成功率下降，说明什么？

可能存在 reward model over-optimization、reward hacking、评估分布偏移或评分指标不匹配。应该检查独立真实任务指标，而非只扩大训练步数。

### Q10. 对于可通过单元测试判断正确性的 SQL Agent，是否必须使用人类反馈训练 RM？

不必须。可以使用程序验证奖励进行 RL，也可以将验证结果构造成偏好对训练 DPO。是否训练取决于基础模型能力、数据和成本；先用固定测试集评估不训练的 baseline，再判断是否需要后训练。

## 28. 推荐实践顺序

1. 运行第 6.6 节 REINFORCE toy experiment，理解 `reward * log_prob` 与反向传播。
2. 修改 PPO clip 示例的 ratio 和 advantage，验证四种方向的行为。
3. 手算第 9.1 节 pairwise reward loss，再用 `F.logsigmoid` 验证。
4. 运行第 18.4 节 DPO 实验，改变 beta，观察 preference margin 与 loss。
5. 将 GRPO group advantage 示例改为每组 8 个回答，观察全对、全错和混合奖励情况。
6. 实践时先做小规模可验证实验，再考虑对真实语言模型使用 LoRA 或其他参数高效微调技术。真实模型训练还需要 tokenizer、数据处理、训练配置与独立评测；本文的最小代码不是生产训练框架。

## 29. 课件页码索引

| PDF 页码 | 内容 |
|---|---|
| 1–7 | 课程引入、模型规模、从语言模型到多任务助手 |
| 8–13 | 指令微调、任务与数据规模 |
| 14–22 | MMLU、BIG-Bench、FLAN-T5、Alpaca、LIMA |
| 23–30 | SFT 局限、期望奖励、REINFORCE、PPO |
| 31–37 | 人类偏好建模、Bradley–Terry、KL、RLHF 流程 |
| 38–47 | InstructGPT、ChatGPT、方法比较与风格变化 |
| 48–51 | Reward hacking、幻觉、过度优化 |
| 52–57 | PPO 复杂性、DPO 闭式解与偏好损失 |
| 58 | GRPO 流程对照 |
| 59–64 | 偏好数据来源、偏差、AI feedback、总结 |

## 30. 课件引用论文与进一步阅读

下列论文名称及链接用于定位课件所涉及的研究；本文未联网更新其结论或模型榜单。

- Williams (1992), *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*（REINFORCE，第 27–29 页）。
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*（PPO，第 26、30 页）。[arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Christiano et al. (2017), *Deep Reinforcement Learning from Human Preferences*（第 35 页）。[arXiv:1706.03741](https://arxiv.org/abs/1706.03741)
- Stiennon et al. (2020), *Learning to Summarize from Human Feedback*（第 34、35、37、51 页）。[arXiv:2009.01325](https://arxiv.org/abs/2009.01325)
- Ouyang et al. (2022), *Training Language Models to Follow Instructions with Human Feedback*（第 8–9、39–40 页）。[arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
- Chung et al. (2022), *Scaling Instruction-Finetuned Language Models*（FLAN-T5，第 12、18–20 页）。[arXiv:2210.11416](https://arxiv.org/abs/2210.11416)
- Wang et al. (2022), *Super-NaturalInstructions: Generalization via Declarative Instructions on 1600+ NLP Tasks*（第 13 页）。
- Wang et al., *Self-Instruct: Aligning Language Models with Self-Generated Instructions*（第 22 页）。[arXiv:2212.10560](https://arxiv.org/abs/2212.10560)
- Zhou et al. (2023), *LIMA: Less Is More for Alignment*（第 22 页）。[arXiv:2305.11206](https://arxiv.org/abs/2305.11206)
- Rafailov et al. (2023), *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*（第 54–56 页）。[arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
- Shao et al. (2024), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*（第 53、58 页）。[arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- Bai et al. (2022), *Constitutional AI: Harmlessness from AI Feedback*（第 63 页）。[arXiv:2212.08073](https://arxiv.org/abs/2212.08073)
- Stanford CS234 PPO 讲义（课件第 30 页链接）：[Lecture 6](https://web.stanford.edu/class/cs234/slides/lecture6post.pdf)

---

## 一句话总结

**Pretraining 学习语言分布，SFT 学习示范行为；RLHF 通过奖励优化策略，DPO 直接从偏好对优化相对概率，GRPO 则用同一问题的多个采样结果构造组内相对优势。** 它们的共同目的不是单纯提高 token 预测准确率，而是塑造模型在任务中的行为；实际效果仍取决于数据、奖励、优化过程和独立评测。
