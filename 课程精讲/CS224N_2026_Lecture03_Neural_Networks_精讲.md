---
title: 'CS224N 2026 · Lecture 3｜神经网络基础系统精讲'
subtitle: 'Neural Networks — 逐页知识主线、公式推导、代码验证与练习'
author: '学习笔记 · 基于 Stanford CS224N Lecture 3'
date: '2026年12月4日整理'
lang: zh-CN
keywords: [CS224N, Neural Networks, Backpropagation, Jacobian, NLP, PyTorch]
---

> **课件来源：** [Stanford CS224N 2026 Lecture 3 — Neural Networks](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture03-neuralnets.pdf)  
> **说明：** 本文由前述对话中的系统性精讲整理为 Markdown；保留主要概念、推导、例题与代码。交互式图示替换为适于 PDF 的静态图表与文字解释。与 Stanford 原版幻灯片不是同一份文件。

# 一、整节课的知识框架

Lecture 2 的 Word2Vec 主要回答“如何将词表示为向量”；Lecture 3 进一步回答：**如何利用向量构造神经网络、计算预测误差，以及使用反向传播调整网络参数？**

全讲核心闭环是：

**输入特征 $x$ → 前向传播 → 预测 $\hat y$ → 损失函数 $J$ → 反向传播 $\nabla_\theta J$ → 梯度下降更新 $\theta$ → 重复训练。**

| 模块 | 课件页码 | 核心知识 |
|:---|:---:|:---|
| 从词向量到神经网络 | 4–14 | Word Vector Evaluation、NER、神经网络分类器 |
| 神经网络如何学习 | 15–19 | Activation、Cross Entropy、SGD |
| 矩阵微积分 | 20–33 | Gradient、Jacobian、Chain Rule |
| 手动推导梯度 | 34–55 | 对 $W,b,x$ 求导、维度约定 |
| 反向传播算法 | 56–75 | Computation Graph、Backpropagation、梯度复用 |
| 自动微分与验证 | 76–80 | Autograd、Numerical Gradient Checking |

一条贯穿后续所有推导的思路是：**先确定每一个中间变量的 Shape，再用链式法则从 Loss 往回推。**

# 二、Part 1：从 Word2Vec 到神经网络分类（第 4–14 页）

## 2.1 为什么开头还在讨论 Word2Vec？

Lecture 2 将单词映射为数值向量，例如：

$$
\operatorname{Embedding}(\mathrm{Paris})=
\begin{bmatrix}0.2\\-0.5\\0.8\\0.1\end{bmatrix}
$$

但学会生成词向量，不意味着自动学会使用词向量完成 NLP 任务。课件区分两类评估：

| 类型 | 评估什么 | 例子 |
|:---|:---|:---|
| **Intrinsic Evaluation** | 词向量内在的语义表现 | 词语相似度、类比关系 |
| **Extrinsic Evaluation** | 词向量在真实下游任务中的效果 | NER、文本分类 |

例如：

$$v_{\rm king}-v_{\rm man}+v_{\rm woman}\approx v_{\rm queen}$$

这是 Intrinsic 的例子。但即使类比准确，也不能推出 NER 等下游任务一定表现良好。**词向量质量与下游效果有关，但不是同一个衡量标准。**

## 2.2 NER：为什么需要上下文？

Named Entity Recognition（命名实体识别）需要标出一个词属于人名、地点、组织等哪类实体。

例如 `Paris Hilton visited Paris.`：两个 `Paris` 的具体含义不同，必须借助上下文区分。

课件示例句子：

> the museums in Paris are amazing to see.

如果要判断 `Paris` 是否为地点，可采用以它为中心、前后各取两个词的窗口：

`[museums, in, Paris, are, amazing]`

将五个词各自的向量拼接：

$$
x=[x_{\rm museums};x_{\rm in};x_{\rm Paris};x_{\rm are};x_{\rm amazing}]
$$

如果每个词向量是 $d=100$ 维，则输入向量：

$$x\in\mathbb R^{5d}=\mathbb R^{500}$$

**Concatenation（拼接）不是求和。** 它是在特征方向把多个向量连接起来，使分类器同时看到中心词和周边词。

```python
import numpy as np

d = 100
rng = np.random.default_rng(42)
embeddings = [rng.standard_normal(d) for _ in range(5)]
x = np.concatenate(embeddings)
print(x.shape)  # (500,)
```

这种 Window-based NER 的主要好处是构造固定长度输入，方便引出最基本的前馈神经网络；现代 Transformer NER 往往使用更加丰富的上下文化表示。

## 2.3 神经网络的前向传播

课件中的简单二分类网络可以分为三步。

**第一步：仿射变换（Affine Transformation）**

$$\boxed{z=Wx+b}$$

- $x$：输入向量。
- $W$：可训练权重矩阵。
- $b$：可训练偏置向量。
- $z$：隐藏层激活前的值，称为 pre-activation。

严格地说，带偏置的 $Wx+b$ 是**仿射**变换，而不只是线性变换。

**第二步：激活函数（Activation）**

$$\boxed{h=f(z)=f(Wx+b)}$$

$f$ 可以是 ReLU、Sigmoid、Tanh 等。隐藏层向量 $h$ 表示经过非线性处理的新特征。

**第三步：输出得分与概率**

$$\boxed{s=u^Th}$$

$$\boxed{\hat y=\sigma(s)=\frac{1}{1+e^{-s}}}$$

整个流程：$x\rightarrow z\rightarrow h\rightarrow s\rightarrow\hat y$。

### Shape 检查

假设输入为 500 维，隐藏层有 128 个神经元：

| 变量 | Shape | 解释 |
|:---|:---:|:---|
| $x$ | $(500,1)$ | 输入特征 |
| $W$ | $(128,500)$ | 输入到隐藏层的权重 |
| $b$ | $(128,1)$ | 隐藏层偏置 |
| $z$ | $(128,1)$ | 激活前向量 |
| $h$ | $(128,1)$ | 隐藏层输出 |
| $u$ | $(128,1)$ | 输出权重 |
| $s$ | 标量 | 二分类得分 |
| $\hat y$ | 标量 | 预测概率 |

矩阵乘法要求中间维度对齐：

$$
\underbrace{W}_{128\times500}
\underbrace{x}_{500\times1}
=
\underbrace{z}_{128\times1}
$$

这也是排查 PyTorch Shape 报错最常用的方法。

### 用 NumPy 执行前向传播

```python
import numpy as np

rng = np.random.default_rng(42)
input_dim, hidden_dim = 500, 128

x = rng.standard_normal((input_dim, 1))
W = rng.standard_normal((hidden_dim, input_dim)) * 0.01
b = np.zeros((hidden_dim, 1))
u = rng.standard_normal((hidden_dim, 1)) * 0.01

z = W @ x + b
h = np.maximum(0, z)  # ReLU
s = u.T @ h
y_hat = 1 / (1 + np.exp(-s))

print('z:', z.shape)          # (128, 1)
print('h:', h.shape)          # (128, 1)
print('s:', s.shape)          # (1, 1)
print('y_hat:', y_hat.item())
```

特别注意：`@` 是矩阵乘法，`*` 是逐元素乘法（涉及 Broadcasting）；`.T` 对二维矩阵是转置，而 NumPy 的一维数组 `(n,)` 用 `.T` 仍是 `(n,)`。

# 三、Part 2：激活函数、交叉熵和 SGD（第 15–19 页）

## 3.1 为什么必须引入非线性？

如果网络连续使用多个不带激活函数的线性层：

$$h_1=W_1x,\quad h_2=W_2h_1,\quad y=W_3h_2$$

则：

$$y=W_3W_2W_1x=W_{\mathrm{new}}x$$

无论堆叠多少个这样的层，仍能合并为一个线性映射；带偏置的多层仿射映射同样能合并为单个仿射映射。引入激活函数之后：

$$y=W_3f(W_2f(W_1x))$$

一般不再能合并为单个线性映射。**非线性提高网络表达复杂关系的能力。**

## 3.2 常见激活函数

![常见激活函数曲线](cs224n_assets/activation_functions.png){ width=91% }

| 激活函数 | 定义 | 主要特征 |
|:---|:---|:---|
| ReLU | $\max(0,x)$ | 正数保留，负数输出 0；简单高效 |
| Sigmoid | $1/(1+e^{-x})$ | 输出 $(0,1)$，适合概率；两端易饱和 |
| Tanh | $\tanh(x)=2\sigma(2x)-1$ | 输出 $(-1,1)$，以零为中心 |
| GELU | $x\Phi(x)$ | Transformer 中常见，$\Phi$ 为正态 CDF |
| SiLU / Swish | $x\sigma(x)$ | 平滑激活，常用于门控结构 |

课件还涉及 GLU 和 SwiGLU：通过门控机制，让一组特征控制另一组特征的传递。常见写法之一为：

$$\operatorname{SwiGLU}(x)=\operatorname{SiLU}(xW_g+b_g)\odot(xW_v+b_v)$$

$\odot$ 表示逐元素乘法。现代 LLM 的 FFN 常使用这一类门控结构；但本讲的梯度推导依然采用较简单的逐元素激活函数。

## 3.3 Cross Entropy：如何衡量预测错误？

对于 $C$ 类分类问题，交叉熵为：

$$\boxed{H(p,q)=-\sum_{i=1}^Cp_i\log q_i}$$

$p_i$ 是真实标签分布，$q_i$ 是模型预测的概率。假设：

$$y=[0,1,0],\qquad\hat y=[0.1,0.7,0.2]$$

真实类别是第二类，因此：

$$J=-\log0.7\approx0.357$$

如果正确类别的预测概率只有 $0.1$：

$$J=-\log0.1\approx2.303$$

**预测正确类别的概率越低，Loss 越大。**

![正确类别概率与交叉熵关系](cs224n_assets/cross_entropy_curve.png){ width=85% }

在 Word2Vec 的 Skip-gram Softmax 中，$J=-\log P(o\mid c)$ 就是目标标签为 One-hot 时的 Cross Entropy。

## 3.4 Stochastic Gradient Descent（SGD）

训练目标是使损失尽可能小：

$$\boxed{\min_{\theta}J(\theta)}$$

其中 $\theta$ 包括所有可训练参数，例如 $W,b,u$ 与 Embedding 等。基本更新规则：

$$\boxed{\theta_{\rm new}=\theta_{\rm old}-\alpha\nabla_\theta J(\theta)}$$

- $\alpha$：学习率 Learning Rate。
- $\nabla_\theta J$：损失对参数的梯度。
- 负梯度方向：在欧几里得度量下的局部最陡下降方向。

困难在于：一个网络可能有大量参数，如何高效计算所有 $\partial J/\partial\theta_i$？答案是 **Jacobian、Chain Rule 和 Backpropagation**。

# 四、Part 3：矩阵微积分（第 20–33 页）

三个相互衔接的概念：**Gradient → Jacobian → Chain Rule**。

## 4.1 Gradient 是什么？

先看标量函数：

$$f(x)=x^3,\qquad f'(x)=3x^2$$

在 $x=2$ 时，$f'(2)=12$。因此当 $\Delta x$ 很小时，$\Delta f\approx12\Delta x$。

导数表示**输入微小改变时输出的局部变化率**。

对多元标量函数：

$$f(x_1,x_2)=x_1^2+3x_2$$

有：

$$\frac{\partial f}{\partial x_1}=2x_1,\qquad\frac{\partial f}{\partial x_2}=3$$

将各偏导数组合成梯度（这里使用列向量约定）：

$$\boxed{\nabla f=\begin{bmatrix}2x_1\\3\end{bmatrix}}$$

在 $x_1=2$ 时，$\nabla f=[4,3]^T$。如果 $f$ 是 Loss，这个向量就提供参数更新的信息。

## 4.2 Jacobian Matrix（雅可比矩阵）

Gradient 对应 $\mathbb R^n\to\mathbb R$；而神经网络中的一层经常是 $\mathbb R^n\to\mathbb R^m$，这时使用 Jacobian。

例如：

$$f(x_1,x_2)=\begin{bmatrix}x_1^2+x_2\\x_1x_2\end{bmatrix}$$

则：

$$
J_f=\begin{bmatrix}
\frac{\partial f_1}{\partial x_1}&\frac{\partial f_1}{\partial x_2}\\
\frac{\partial f_2}{\partial x_1}&\frac{\partial f_2}{\partial x_2}
\end{bmatrix}
=\boxed{\begin{bmatrix}2x_1&1\\x_2&x_1\end{bmatrix}}
$$

第一行是第一个输出对所有输入的偏导；第二行是第二个输出对所有输入的偏导。因此：

$$\boxed{\operatorname{Shape}(J_f)=(\text{输出维度},\text{输入维度})}$$

## 4.3 Chain Rule（链式法则）

设：

$$z=2x+1,\qquad y=z^2$$

则：

$$\frac{dy}{dx}=\frac{dy}{dz}\frac{dz}{dx}=2z\times2=4(2x+1)$$

对向量函数，链式法则是 Jacobian 乘法：

$$x\in\mathbb R^n,\quad z=f(x)\in\mathbb R^m,\quad y=g(z)\in\mathbb R^k$$

$$\boxed{J_{g\circ f}(x)=J_g(z)J_f(x)}$$

Shape 自检：$(k,m)\times(m,n)=(k,n)$。**从目标输出往输入方向回推，是理解矩阵链式法则最直观的方式。**

## 4.4 为什么逐元素激活函数的 Jacobian 是对角矩阵？

若 $h=f(z)$，且激活是逐元素进行的：

$$h_1=f(z_1),\quad h_2=f(z_2),\quad h_3=f(z_3)$$

因为 $h_1$ 与 $z_2$ 不存在依赖关系：$\partial h_1/\partial z_2=0$。其他非对角项同理，因此：

$$
\boxed{J_f(z)=\begin{bmatrix}
f'(z_1)&0&0\\0&f'(z_2)&0\\0&0&f'(z_3)
\end{bmatrix}=\operatorname{diag}(f'(z))}
$$

真正编程时不需要创建一个巨大的对角矩阵，因为：

$$\operatorname{diag}(f'(z))u=f'(z)\odot u$$

NumPy 的实现只需要：

```python
delta = u * f_prime_z  # 逐元素乘法
```

这一步解释了：**为什么神经网络反向传播中频繁出现 `*`，而不是显式构造 Jacobian。**

# 五、Part 4：手动推导神经网络的梯度（第 34–55 页）

这一部分是全讲核心，目标是从网络结构逐项推出对 $u,z,b,W,x$ 的梯度。

## 5.1 统一结构与维度

$$\boxed{z=Wx+b,\qquad h=f(z),\qquad s=u^Th}$$

采用列向量约定：

$$x\in\mathbb R^m,\quad W\in\mathbb R^{n\times m},\quad z,h,b,u\in\mathbb R^n$$

此时 $s$ 是标量。先求 **Score $s$ 的梯度**，暂时不引入训练 Loss。

> **符号约定：** 部分课件公式把标量对向量的导数写成行向量；这里统一把用于参数更新的梯度 $\nabla_v s$ 写成与 $v$ 同 Shape 的列向量。二者仅是转置约定不同。

## 5.2 第一步：求 $s$ 对 $h$ 与 $u$ 的梯度

从：

$$s=u^Th=\sum_{i=1}^n u_ih_i$$

可直接得到：

$$\frac{\partial s}{\partial h_i}=u_i,\qquad\frac{\partial s}{\partial u_i}=h_i$$

所以：

$$\boxed{\nabla_hs=u,\qquad\nabla_us=h}$$

## 5.3 第二步：求 $s$ 对 $z$ 的梯度

因为 $h=f(z)$，根据链式法则：

$$\frac{\partial s}{\partial z}=\frac{\partial s}{\partial h}\frac{\partial h}{\partial z}$$

代入逐元素激活函数的 Jacobian，得到行向量形式 $u^T\operatorname{diag}(f'(z))$，对应列向量形式：

$$\boxed{\delta=\nabla_zs=u\odot f'(z)}$$

这里 $\delta$ 被称为 **Error Signal（误差信号）**。它表示最终输出对本层每个 pre-activation 的敏感程度。

## 5.4 第三步：求 $s$ 对 $b$ 的梯度

由：

$$z_i=\sum_j W_{ij}x_j+b_i$$

可知 $\partial z_i/\partial b_i=1$，不同坐标之间为 0，所以 $\partial z/\partial b=I$。

因此：

$$\boxed{\nabla_bs=\delta}$$

这就是为什么代码里一层的 Bias Gradient 等于该层的 Error Signal（单样本情形）。

## 5.5 第四步：求 $s$ 对矩阵 $W$ 的梯度

只选一个权重 $W_{ij}$ 来看：

$$z_i=\sum_jW_{ij}x_j+b_i,\quad\frac{\partial z_i}{\partial W_{ij}}=x_j$$

再乘以从后面传来的梯度：

$$\frac{\partial s}{\partial W_{ij}}=\frac{\partial s}{\partial z_i}\frac{\partial z_i}{\partial W_{ij}}=\delta_i x_j$$

所有分量放在一起：

$$
\nabla_Ws=
\begin{bmatrix}
\delta_1x_1&\cdots&\delta_1x_m\\
\vdots&\ddots&\vdots\\
\delta_nx_1&\cdots&\delta_nx_m
\end{bmatrix}
$$

这正是 **Outer Product（外积）**：

$$\boxed{\nabla_Ws=\delta x^T}$$

Shape 检验：

$$\underbrace{\delta}_{n\times1}\underbrace{x^T}_{1\times m}=\underbrace{\nabla_Ws}_{n\times m}$$

它与权重矩阵 $W$ 的 Shape 完全相同。

```python
# NumPy，假设 delta、x 都是一维向量
import numpy as np
grad_W = np.outer(delta, x)
```

```python
# PyTorch，假设 delta、x 都是一维张量
grad_W = delta.unsqueeze(1) @ x.unsqueeze(0)
```

`unsqueeze(1)` 把 $(n,)$ 变为 $(n,1)$，`unsqueeze(0)` 把 $(m,)$ 变为 $(1,m)$，所以结果是 $(n,m)$。

## 5.6 第五步：求 $s$ 对输入 $x$ 的梯度

由于 $z=Wx+b$，其 Jacobian 对 $x$ 是 $W$。把梯度传回输入：

$$\boxed{\nabla_xs=W^T\delta}$$

Shape 自检：$(m,n)\times(n,1)=(m,1)$。

这一点的意义不仅是求出输入敏感度：**如果 $x$ 是上一层神经网络的输出，$W^T\delta$ 就是继续向上一层反传的梯度。**

## 5.7 五个公式总结

对于 $z=Wx+b,h=f(z),s=u^Th$：

$$
\boxed{\begin{aligned}
\nabla_us&=h\\
\delta&=u\odot f'(z)\\
\nabla_bs&=\delta\\
\nabla_Ws&=\delta x^T\\
\nabla_xs&=W^T\delta
\end{aligned}}
$$

到这里求的是 Score $s$ 的梯度；训练需要的是 Loss $J$ 的梯度。下面将二者接起来。

# 六、Part 5：把 Loss 接入反向传播

## 6.1 二分类交叉熵的关键导数

模型预测概率：

$$\hat y=\sigma(s)$$

Binary Cross Entropy：

$$J=-y\log\hat y-(1-y)\log(1-\hat y)$$

目标是求 $\partial J/\partial s$。先对预测概率求导：

$$\frac{\partial J}{\partial\hat y}=-\frac{y}{\hat y}+\frac{1-y}{1-\hat y}$$

Sigmoid 的导数：

$$\frac{\partial\hat y}{\partial s}=\hat y(1-\hat y)$$

链式法则：

$$\frac{\partial J}{\partial s}=\left(-\frac{y}{\hat y}+\frac{1-y}{1-\hat y}\right)\hat y(1-\hat y)$$

展开：

$$=-y(1-\hat y)+(1-y)\hat y=\boxed{\hat y-y}$$

因此：

$$\boxed{\frac{\partial J}{\partial s}=\hat y-y}$$

**这是 Sigmoid + Binary Cross Entropy 的一个极其重要的组合结果：对 Logit 的梯度等于预测概率减真实标签。**

## 6.2 完整的 Loss 梯度公式

令：

$$e=\hat y-y$$

那么：

$$
\boxed{\begin{aligned}
\nabla_uJ&=eh\\
\delta_z&=e\big(u\odot f'(z)\big)\\
\nabla_bJ&=\delta_z\\
\nabla_WJ&=\delta_zx^T\\
\nabla_xJ&=W^T\delta_z
\end{aligned}}
$$

和上一节相比，Score 梯度前面增加了从 Loss 反传来的系数 $e$。

对多类别 Softmax Cross Entropy，也有相应的向量形式：

$$\boxed{\frac{\partial J}{\partial s_k}=\hat p_k-y_k}$$

其中 $s_k$ 是第 $k$ 类 Logit，$y_k$ 是 One-hot 目标的对应分量。

## 6.3 完整手算：两个输入、两个隐藏神经元

设：

$$x=\begin{bmatrix}1\\2\end{bmatrix},\quad W=\begin{bmatrix}0.1&0.2\\-0.3&0.4\end{bmatrix}$$

$$b=\begin{bmatrix}0\\0\end{bmatrix},\quad u=\begin{bmatrix}0.5\\-0.2\end{bmatrix},\quad y=1$$

激活函数为 ReLU。

### Forward Pass

$$z=Wx+b=\begin{bmatrix}0.5\\0.5\end{bmatrix}$$

$$h=\operatorname{ReLU}(z)=\begin{bmatrix}0.5\\0.5\end{bmatrix}$$

$$s=u^Th=0.15$$

$$\hat y=\sigma(0.15)\approx0.53743$$

$$J=-\log(0.53743)\approx0.62096$$

### Backward Pass

$$e=\hat y-y\approx-0.46257$$

两个 $z_i$ 都大于 0，因此在当前点 ReLU 导数为 1。

$$\delta_z=e\begin{bmatrix}0.5\\-0.2\end{bmatrix}\approx\begin{bmatrix}-0.23129\\0.09251\end{bmatrix}$$

权重梯度：

$$
\boxed{\nabla_WJ=\delta_zx^T\approx
\begin{bmatrix}-0.23129&-0.46257\\0.09251&0.18503\end{bmatrix}}
$$

偏置梯度：

$$\nabla_bJ\approx[-0.23129,\ 0.09251]^T$$

输入梯度：

$$\nabla_xJ=W^T\delta_z\approx[-0.05088,\ -0.00925]^T$$

例如学习率 $\alpha=0.1$，则：

$$W_{\rm new}=W-0.1\nabla_WJ$$

第一行权重将增加，第二行将减小。在当前局部，这样的更新倾向于提高正类 Logit，减小该样本的 Loss。

### NumPy 验证完整手算

```python
import numpy as np

x = np.array([1.0, 2.0])
W = np.array([[0.1, 0.2], [-0.3, 0.4]])
b = np.zeros(2)
u = np.array([0.5, -0.2])
y = 1.0

# Forward
z = W @ x + b
h = np.maximum(0, z)
s = u @ h
p = 1 / (1 + np.exp(-s))

# Backward
ds = p - y
du = ds * h
dz = ds * u * (z > 0)
dW = np.outer(dz, x)
db = dz
dx = W.T @ dz

print('Probability:', p)
print('dW:\n', dW)
print('db:', db)
print('dx:', dx)
```

预期输出（四舍五入）：

```text
Probability: 0.5374298453

dW:
[[-0.23128508 -0.46257015]
 [ 0.09251403  0.18502806]]

db: [-0.23128508  0.09251403]
dx: [-0.05088272 -0.00925140]
```

这一例子完整实现了**前向计算 → Loss → 反向求梯度**。建议能够不看答案，独立推导一遍。

# 七、Part 6：计算图与反向传播（第 56–75 页）

## 7.1 Computation Graph 是什么？

计算图用节点表示运算，用边表示变量的依赖关系。例如：

$$f(x,y)=xy+x$$

可以拆为两个节点：

$$a=xy,\qquad f=a+x$$

Forward：$x,y\rightarrow a\rightarrow f$。Backward 则从最终结果 $f$ 的梯度出发，逆着依赖关系传给各个输入。

**同一个变量 $x$ 在这里既参与乘法，又参与加法，所以它有两条影响输出的路径。**

## 7.2 Upstream Gradient × Local Gradient

反向传播最重要的一句话：

$$\boxed{\text{传向输入的梯度}=\text{上游梯度}\times\text{局部导数}}$$

对上面的例子，乘法节点：

$$\frac{\partial a}{\partial x}=y,\qquad\frac{\partial a}{\partial y}=x$$

来自加法节点的上游梯度：

$$\frac{\partial f}{\partial a}=1$$

所以乘法路径对 $x$ 的贡献为 $y$。但是 $x$ 还有直接进入加法节点的一条路径，其贡献为 1。两条梯度相加：

$$\boxed{\frac{\partial f}{\partial x}=y+1}$$

这叫作 **Gradients Sum at Outward Branches（分支梯度汇总）**。

若同一变量被多条分支使用，最终梯度就是每条路径的贡献之和。框架里的 Gradient Accumulation 与这样的梯度汇总原则在数学上相关，但还需区分“不同图分支的求导累加”和“跨多个 mini-batch 累积 `.grad`”。

## 7.3 常见节点的反向规则

| 节点 | Forward | Backward |
|:---|:---|:---|
| 加法 | $z=x+y$ | 上游梯度分别传给 $x$ 与 $y$ |
| 乘法 | $z=xy$ | 传给 $x$ 的梯度乘 $y$；传给 $y$ 的乘 $x$ |
| Max | $z=\max(x,y)$ | 将梯度传向取得最大值的输入（非并列情况下） |

例如：

$$z=\max(3,5)=5$$

如果传来的上游梯度为 2，那么：

$$\frac{\partial J}{\partial x}=0,\qquad\frac{\partial J}{\partial y}=2$$

注意并列最大值与 ReLU 的零点是不可导情形，不同实现可能选用不同的次梯度约定。

ReLU 反向传播经常只需要一个 Mask：

```python
import numpy as np
z = np.array([-2.0, 0.5, 3.0])
upstream_grad = np.array([1.0, 2.0, 4.0])

downstream_grad = upstream_grad * (z > 0)
print(downstream_grad)  # [0. 2. 4.]
```

## 7.4 Backpropagation 为什么高效？

如果对每个参数单独展开一遍完整求导，会大量重复计算相同的中间导数。

反向传播的做法是：

1. **Forward Pass：** 沿计算图正向计算数值，保存反向传播所需的中间结果。
2. **Backward Pass：** 从标量 Loss 开始，把 $\partial J/\partial J$ 初始化为 1，逆拓扑顺序传递梯度。
3. **汇总并复用：** 当多条分支依赖同一变量时，累加梯度；复用已经得到的局部结果。

因此，对于典型神经网络计算图，反向传播的计算开销通常与前向传播处于同一数量级，而不是为每个参数都重新完整计算一次。

---

# 八、Part 7：PyTorch Autograd 与数值梯度检查（第 76–80 页）

## 8.1 自动微分到底做了什么？

PyTorch 通过张量运算构建用于求导的计算关系。当你调用：

```python
loss.backward()
```

它使用各运算节点的导数规则和链式法则，进行**反向模式自动微分（Reverse-mode Automatic Differentiation）**。

Autograd 并不是对每个参数做有限差分“猜梯度”。它在数学上实现的正是前面手动推导的反向传播。

## 8.2 PyTorch 验证手算梯度

使用与前面相同的数据：

```python
import torch
import torch.nn.functional as F

dtype = torch.float64

x = torch.tensor([1.0, 2.0], dtype=dtype)
W = torch.tensor(
    [[0.1, 0.2], [-0.3, 0.4]],
    dtype=dtype,
    requires_grad=True,
)
b = torch.zeros(2, dtype=dtype, requires_grad=True)
u = torch.tensor([0.5, -0.2], dtype=dtype, requires_grad=True)
y = torch.tensor(1.0, dtype=dtype)

# Forward
z = W @ x + b
h = F.relu(z)
s = u @ h
loss = F.binary_cross_entropy_with_logits(s, y)

# Backward
loss.backward()

print('Loss:', loss.item())
print('W.grad:\n', W.grad)
print('b.grad:', b.grad)
print('u.grad:', u.grad)
```

关键结果：

```text
Loss: 0.620957...
W.grad:
tensor([[-0.2313, -0.4626],
        [ 0.0925,  0.1850]], dtype=torch.float64)
```

这和 NumPy 手算输出一致。

三个关键点：

- `requires_grad=True`：需要对该张量相关的计算跟踪梯度。
- `loss.backward()`：执行反向模式自动微分；计算结果存入叶子参数的 `.grad`。
- `binary_cross_entropy_with_logits`：将 Sigmoid 和 BCE 以数值稳定方式合并，输入应该是 **Logit `s`**，不要先自行 Sigmoid。

同样，PyTorch 的 `F.cross_entropy`（多类别分类）一般输入未经 Softmax 的 Logits。

## 8.3 Numerical Gradient Checking（数值梯度检查）

手算出来的公式如何验证？一种检查方式是中心有限差分：

$$\boxed{f'(x)\approx\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}}$$

只修改某一个权重 $W_{11}$ 一点点，观察 Loss 怎样变化。

```python
# 接续前文 NumPy 示例：x, W, b, u, y 均已定义
import numpy as np

def loss_fn(W):
    z = W @ x + b
    h = np.maximum(0, z)
    s = u @ h
    return np.logaddexp(0, s) - y * s

eps = 1e-5
W_plus = W.copy()
W_minus = W.copy()
W_plus[0, 0] += eps
W_minus[0, 0] -= eps

numerical_grad = (
    loss_fn(W_plus) - loss_fn(W_minus)
) / (2 * eps)

print(numerical_grad)  # 约 -0.231285
```

它应非常接近手算的：

$$\frac{\partial J}{\partial W_{11}}\approx-0.231285$$

但需要强调：数值梯度只是**近似**；对 $P$ 个参数分别使用中心差分需要大约 $2P$ 次函数计算，不适合替代正常训练时的反向传播。

# 九、全讲公式速查表

| 概念 | 关键公式 | 用途 |
|:---|:---|:---|
| 仿射变换 | $z=Wx+b$ | 特征映射 |
| 激活函数 | $h=f(z)$ | 引入非线性 |
| 二分类概率 | $\hat y=\sigma(s)$ | 输出概率 |
| Cross Entropy | $J=-\log p(y\mid x)$ | 衡量错误 |
| SGD | $\theta\leftarrow\theta-\alpha\nabla J$ | 更新参数 |
| Jacobian | $J_{ij}=\partial f_i/\partial x_j$ | 向量函数求导 |
| Chain Rule | $J_{g\circ f}=J_gJ_f$ | 组合函数求导 |
| 激活函数 Jacobian | $\operatorname{diag}(f'(z))$ | 激活层反传 |
| Error Signal | $\delta_z=e(u\odot f'(z))$ | 层内误差信号 |
| Weight Gradient | $\nabla_WJ=\delta_zx^T$ | 更新权重 |
| Bias Gradient | $\nabla_bJ=\delta_z$ | 更新偏置 |
| Input Gradient | $\nabla_xJ=W^T\delta_z$ | 向上一层传递 |
| Backpropagation | 上游梯度 × 局部导数 | 高效计算梯度 |

# 十、与 Transformer 和 LLM 的关系

### 10.1 Transformer FFN 也遵循相同链式法则

例如：

$$\operatorname{FFN}(x)=W_2\operatorname{ReLU}(W_1x+b_1)+b_2$$

现代 LLM 常使用 GELU、SwiGLU 等激活/门控结构，但对可微运算求梯度的基本规则没有改变。

### 10.2 Embedding 也可以接收梯度

假设 $x=Ee$，其中 $E$ 是 Embedding 矩阵，$e$ 是词的 One-hot 表示。求得 $\nabla_xJ$ 后，可以继续通过链式法则计算 $\nabla_EJ$，于是词向量能够随着任务训练一起更新。

### 10.3 现代模型的规模虽然不同，训练闭环仍一致

无论是 MLP、CNN、RNN 还是 Transformer，只要组件可微，其训练核心依然是：

**计算图 → 前向传播 → Loss → 反向链式求导 → 优化器更新。**

模型的巨大差异主要在网络结构、损失设计、参数规模、训练数据与训练系统，而不是放弃了这一套数学。

# 十一、五道自测题（附答案）

**题目 1**：$x$ 的 Shape 为 $(10,1)$，隐藏层 32 个神经元，$W$ 应是什么 Shape？  
**答案**：$(32,10)$，因为 $(32,10)@(10,1)=(32,1)$。

**题目 2**：没有激活函数的多层仿射网络，为什么不能获得真正的非线性能力？  
**答案**：多个仿射层可组合为一个仿射映射；加入非线性后通常不能再合并。

**题目 3**：若 $z=Wx+b$，$\delta$ 是 Loss 对 $z$ 的列向量梯度，则 $W$ 的梯度？  
**答案**：$\boxed{\nabla_WJ=\delta x^T}$，外积的 Shape 与 $W$ 相同。

**题目 4**：某个变量同时流向两个计算分支，应如何处理反向梯度？  
**答案**：将两个分支对该变量的梯度贡献相加；因为输出依赖该变量的多条路径。

**题目 5**：数值梯度检查为什么不能替代 Backpropagation 训练？  
**答案**：有限差分只是近似，且需要对大量参数反复扰动和重新前向计算；反向传播能复用中间结果，一次反向流程高效求得全部相关梯度。

# 十二、建议的学习顺序

**阶段一：理解网络如何计算（第 10–19 页）**  
能够独立写出 $z=Wx+b$、激活、Logit、交叉熵，并检查各个张量 Shape。

**阶段二：重点练习矩阵求导（第 20–55 页）**  
掌握 Jacobian、Chain Rule，以及 $\delta x^T$、$W^T\delta$ 的来源；建议至少独立手算两遍。

**阶段三：掌握反向传播算法（第 56–75 页）**  
理解计算图、上游梯度、局部导数、分支梯度汇总与中间值复用。

**阶段四：自己实现一次完整训练（第 76–80 页）**  
先 NumPy 手写 Forward / Backward，再通过 PyTorch Autograd 核对，最后加入 SGD 更新参数，并观察 Loss 是否下降。

## 最终应掌握的能力

本讲的学习成果不是背下所有公式，而是：**面对一个由可微运算组成的网络，能够绘制计算图、确定张量维度、使用链式法则推导梯度，并用代码验证。**

这项能力将直接帮助理解后续 CS224N 的 RNN、Attention、Transformer、语言模型训练与 Fine-tuning。

---

**课程原始资料**  
Stanford CS224N 2026 Lecture 3: https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture03-neuralnets.pdf
