# 各估计量公式（从代码提取）

> **符号说明**
> - $\pi(X)$ = 策略输出 (sigmoid, $\in[0,1]$)
> - $G \in \{0,1\}$ = RCT 指示变量 (1=RCT 实验数据, 0=OS 外部观测数据)
> - $A \in \{0,1\}$ = 处理变量
> - $Y$ = 观测结果
> - $q = P(G=1)$ = RCT 样本占比
> - $e_1(X) = P(A=1 \mid X, G=1)$ = 实验倾向性得分
> - $s(X) = P(G=1 \mid X)$ = 抽样概率
> - $p(X) = P(A=1 \mid X)$ = 边际倾向性得分
> - $\mu_a(X) = \mathbb{E}[Y(a) \mid X, G=1],\; a=0,1$ = 结果回归
> - $r_0(X) = \frac{\text{Var}(Y(0) \mid X, G=1)}{\text{Var}(Y(0) \mid X, G=0)}$ = 方差比
> - $w_1(X) = e_1(X) \cdot s(X)$
> - $w_0(X) = (1-e_1(X)) \cdot s(X) + (1-s(X)) \cdot r_0(X)$
> - $h(\cdot)$: $h(u) = \alpha + \beta u$，满足 $\mathbb{E}[Y(0) \mid X, G=0] = h(\mu_0(X))$（假设4）
> - $h'(u) = \beta$ = $h$ 的导数

---

\begin{assumption} \label{assumption1}  For all $X$ in the experimental dataset,  
\begin{itemize}
\item[(i)] Unconfoundedness: $ A \indep \{Y(1), Y(0)\} \mid X, G=1$;
\item[(ii)] Overlap: $0<e_1(X)  \overset{\textup{def}}{=} \mathbb{P}(A = 1 | X, G = 1) <1$, where $e_1(X)$ is the propensity score for the experimental dataset; %~\citep{Rosenbaum-Rubin-1983}. %  
\item[(iii)] Positivity of sampling score: $0  <{s(X)}  \overset{\textup{def}}{=} \mathbb{P}(G = 1 | X)  <1$, where $s(X)$ is the sampling score. % for all $X$ in the experimental dataset
\end{itemize}
\end{assumption}这个是assumption1 
\begin{assumption} \label{assumption2}
% Suppose that \\
%  Transportability:
$Y(0) \indep G \mid X$. % for all $X$.  
%$\mathbb{P}(Y(0)=y\mid X, G=1) = \mathbb{P}(Y(0) = y\mid X, G=0)$ for all $X$.
\end{assumption}这个是assumption2
To relax Assumption \ref{assumption2} and explore the impact of conditional variance, we could replace Assumption \ref{assumption2} with  Assumption \ref{assumption3}.% below. 
% introduce Assumption Assumption \ref{assumption3} tofurther 
\begin{assumption}
\label{assumption3}
$\mathbb{E}[Y(0) \mid X, G=1] = \mathbb{E}[Y(0) \mid X, G=0]$ 
\end{assumption}这个是assumption3
\begin{assumption}
    \label{assumption4}
 $\E(Y(0)\mid X, G=0) = h\{\E(Y(0) \mid X, G=1)\}$, where  $h(\cdot)$ is a differentiable function.    
\end{assumption}

The concept-shift function $h(\cdot)$ quantifies the deviation between the two conditional expectations. In addition, the choice of $h(\cdot)$ is flexible and can accommodate a wide range of functional forms, such the common parametric specifications:
\begin{itemize}
\item Location shift: $h(u) = u + c$ for some constant $c$;
\item Scale shift: $h(u) = cu$ for some constant $c$;
\item Exponential shift: $h(u) = \exp(cu)$ for some constant $c$.
\end{itemize} 
Alternatively, $h(\cdot)$ may be left unspecified and estimated nonparametrically using a neural network. In our experiments, we adopt this neural-network-based approach to estimate $h(\cdot)$.这个是assumption4 
下面的assumption5和6对于处理的policy transfer
\begin{assumption}
\label{assumption5}
$\mathbb{E}[Y(1) | X, G=1] = \mathbb{E}[Y(1) | X, G=0]$ 
\end{assumption}
\begin{assumption}
\label{assumption6}
$\mathbb{E}(Y(1) | X, G=0) = \psi\{\mathbb{E}(Y(1) | X, G=1)\}$.  
\end{assumption} 
\label{sec6} 
As shown in the main text, we derived distinct semiparametrically efficient estimators under different combinations of assumptions: SE (Assumption 1), SE (Assumptions 1 and 2), SE (Assumptions 1 and 3), and SE (Assumptions 1, 4). We conduct experiments on both a simulated dataset and a real-world dataset to evaluate the numerical performance of the proposed methods. For clarity, we summarize the main research questions (RQs) as follows:

\begin{itemize}% [leftmargin=8pt]
    \item \textbf{RQ2: 
    }In the general case where $r_0(X) < 1$, does incorporating an external one-sided treatment dataset weighted by $r_0(X)$ improve estimation efficiency?
    
    % Under the case of $r_0(X) < 1$, is the SE (Assumptions 1, 3) result obtained with external data better than SE (Assumption 1), SE (Assumptions 1, 2) and other baselines?  
    \item \textbf{RQ3: } Are the proposed methods robust to different degrees of variance shift, as characterized by \(r_0(X)\)
    
    % How does the degree of variance shift $r_0(X)$ affect the robustness of the proposed method in the experimental dataset?
     \item \textbf{RQ1: }Does integrating external one-sided data improve estimation efficiency compared with using the primary dataset alone?
     
    %  Under the condition of variance ratio $r_0(X) = 1$,  
    % is the SE (Assumptions 1, 2) result obtained with external data better than the SE (Assumption 1) and baseline results?
    \item \textbf{RQ4: }
    Can the proposed methods effectively address concept shift while maintaining superior performance?
    
    % Is the SE (Assumptions 1, 3, 4) estimation result obtained by transferring the experimental data to external data better than the baseline results?
    \item \textbf{RQ5: }
    Can the proposed methods effectively achieve policy transfer under covariate shift?
    
    % How does the degree of covariate shift affect the robustness of the proposed methods in two datasets?
    
    \item \textbf{RQ6:} Sensitivity Analysis for Concept Shift, need to conduct experiments.

\end{itemize}
\bcol{Overall, RQ1–RQ4 primarily concern policy enhancement, whereas RQ5-- focuses on policy transfer.}这个是对应的实验部分的问题 我想问一下这个问题的顺序这样来看是合理的吗?

## 一、Outcome Regression (OR / Direct) 族

### OR1 — Source Policy（仅 RCT 数据）

$$\hat{R}_1^{\text{OR}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{G_i}{q}\Big[\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big]$$

### OR0 — Target Policy（仅 OS 数据）

$$\hat{R}_0^{\text{OR}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{1-G_i}{1-q}\Big[\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big]$$

---

## 二、IPW 族

### IPW1 — Assumption 1 only

$$\hat{R}_1^{\text{IPW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{G_i}{q}\left[ \frac{\pi(X_i) A_i Y_i}{e_1(X_i)} + \frac{(1-\pi(X_i))(1-A_i)Y_i}{1-e_1(X_i)} \right]$$

### IPW2 — Assumptions 1-2

$$\hat{R}_1^{\text{IPW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{s(X_i)}{q}\left[ \frac{\pi(X_i) G_i A_i Y_i}{p(X_i)} + \frac{(1-\pi(X_i))(1-A_i)Y_i}{1-p(X_i)} \right]$$

### IPW3 — Assumptions 1,3

$$\hat{R}_1^{\text{IPW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i) Y_i}{w_0(X_i)} \right]$$

### IPW4 — Assumptions 1,4

$$\hat{R}_1^{\text{IPW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i)(Y_i - h(\mu_0(X_i)))}{h'(\mu_0(X_i)) \cdot w_0(X_i)} \right]$$

### IPW0 — Assumptions 1,3-5（Target Policy）

$$\hat{R}_0^{\text{IPW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i)) r_0(X_i) Y_i}{w_0(X_i)} \right]$$

---

## 三、DR / SE (Semi-Efficient) 族

### SE1 — Assumption 1 only

$$\hat{R}_1^{\text{SE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{G_i}{q}\left[ \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{e_1(X_i)} + \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{1-e_1(X_i)} + \pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i) \right]$$

### SE2 — Assumptions 1-2

$$\hat{R}_1^{\text{SE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{s(X_i)}{q} \cdot \frac{\pi(X_i) G_i A_i (Y_i - \mu_1(X_i))}{p(X_i)} + \frac{s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{1-p(X_i)} + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

### SE3 — Assumptions 1,3

$$\hat{R}_1^{\text{SE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

### SE4 — Assumptions 1,4

$$\hat{R}_1^{\text{SE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i)(Y_i - h(\mu_0(X_i)))}{h'(\mu_0(X_i)) \cdot w_0(X_i)} + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

### SE0 — Assumptions 1,3-5（Target Policy）

$$\hat{R}_0^{\text{SE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{(1-G_i)(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i)) r_0(X_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{1-G_i}{1-q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

---

## 四、SN-IPS (Self-Normalized IPS) 族

> SN-IPS 与 IPW 的区别：分子除以 IPW 权重的和（self-normalization），而非 $n$。

### SN-IPS1 — Assumption 1 only

$$\hat{R}_1^{\text{SN-IPS}}(\pi) = \frac{\sum_{i=1}^{n} \frac{G_i}{q}\left[ \frac{\pi(X_i) A_i Y_i}{e_1(X_i)} + \frac{(1-\pi(X_i))(1-A_i)Y_i}{1-e_1(X_i)} \right]}{\sum_{i=1}^{n} \frac{G_i}{q}}$$

### SN-IPS2 — Assumptions 1-2

$$\hat{R}_1^{\text{SN-IPS}}(\pi) = \frac{\sum_{i=1}^{n} \frac{s(X_i)}{q}\left[ \frac{\pi(X_i) G_i A_i Y_i}{p(X_i)} + \frac{(1-\pi(X_i))(1-A_i)Y_i}{1-p(X_i)} \right]}{\sum_{i=1}^{n} \frac{s(X_i)}{q}}$$

### SN-IPS3 — Assumptions 1,3

$$\hat{R}_1^{\text{SN-IPS}}(\pi) = \frac{\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i) Y_i}{w_0(X_i)} \right]}{\sum_{i=1}^{n} \frac{G_i s(X_i)}{q}}$$

### SN-IPS4 — Assumptions 1,4

$$\hat{R}_1^{\text{SN-IPS}}(\pi) = \frac{\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i)(Y_i - h(\mu_0(X_i)))}{h'(\mu_0(X_i)) \cdot w_0(X_i)} \right]}{\sum_{i=1}^{n} \frac{G_i s(X_i)}{q}}$$

### SN-IPS0 — Assumptions 1,3-5（Target Policy）

$$\hat{R}_0^{\text{SN-IPS}}(\pi) = \frac{\sum_{i=1}^{n} \left[ \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i)) r_0(X_i) Y_i}{w_0(X_i)} \right]}{\sum_{i=1}^{n} \frac{G_i(1-s(X_i))}{1-q}}$$

---

## 五、Switch 族

> Switch 与 SE 的区别：当分母倾向性得分过小时（$e_1(X) < 0.15$ 或 $w_1(X) < 0.15$），通过 indicator 门控关闭 AIPW 项的贡献，仅保留结果回归项。公式中的 $\mathbf{1}\{\cdot\}$ 表示 indicator 函数。

### Switch1 — Assumption 1 only

$$\hat{R}_1^{\text{SW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \mathbf{1}\{e_1(X_i) \ge 0.15\} \cdot \frac{G_i}{q}\left( \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{e_1(X_i)} + \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{1-e_1(X_i)} \right) + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

### Switch2 — Assumptions 1-2

$$\hat{R}_1^{\text{SW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \mathbf{1}\{e_1(X_i) \ge 0.15\} \cdot \frac{s(X_i)}{q}\left( \frac{\pi(X_i) G_i A_i (Y_i - \mu_1(X_i))}{p(X_i)} + \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{1-p(X_i)} \right) + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

### Switch3 — Assumptions 1,3

$$\hat{R}_1^{\text{SW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \mathbf{1}\{w_1(X_i) \ge 0.15\} \cdot \left( \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} \right) + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

### Switch4 — Assumptions 1,4

$$\hat{R}_1^{\text{SW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \mathbf{1}\{w_1(X_i) \ge 0.15\} \cdot \left( \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{(1-G_i)(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i)(Y_i - h(\mu_0(X_i)))}{h'(\mu_0(X_i)) \cdot w_0(X_i)} \right) + \frac{1-G_i}{1-q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

### SW0 — Assumptions 1,3-5（Target Policy）

$$\hat{R}_0^{\text{SW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \mathbf{1}\{w_1(X_i) \ge 0.15\} \cdot \left( \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{(1-G_i)(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i)) r_0(X_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} \right) + \frac{1-G_i}{1-q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

---

## 六、CATE

> 代码中 CATE 与 SE1 完全相同。

$$\hat{R}_1^{\text{CATE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{G_i}{q}\left[ \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{e_1(X_i)} + \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{1-e_1(X_i)} + \pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i) \right]$$

---

## 汇总表

| 估计量 | 假设 | 目标域 | 特点 |
|--------|------|--------|------|
| OR1 | 1 | Source (G=1) | 仅结果回归 |
| OR0 | 任意 | Target (G=0) | 仅结果回归 |
| IPW1 | 1 | Source | 仅 IPW 权重 |
| IPW2 | 1-2 | Source | IPW + s(X),p(X) |
| IPW3 | 1,3 | Source | IPW + r₀(X) |
| IPW4 | 1,4 | Source | IPW + h(·) |
| IPW0 | 1,3-5 | Target | IPW target |
| SE1 | 1 | Source | DR/AIPW |
| SE2 | 1-2 | Source | DR + s(X),p(X) |
| SE3 | 1,3 | Source | DR + r₀(X) |
| SE4 | 1,4 | Source | DR + h(·) |
| SE0 | 1,3-5 | Target | DR target |
| SN-IPS1 | 1 | Source | IPW + 自归一化 |
| SN-IPS2 | 1-2 | Source | 自归一化 + s,p |
| SN-IPS3 | 1,3 | Source | 自归一化 + r₀ |
| SN-IPS4 | 1,4 | Source | 自归一化 + h(·) |
| SN-IPS0 | 1,3-5 | Target | 自归一化 target |
| Switch1 | 1 | Source | SE1 + gate |
| Switch2 | 1-2 | Source | SE2 + gate |
| Switch3 | 1,3 | Source | SE3 + gate |
| Switch4 | 1,4 | Source | SE4 + gate |
| SW0 | 1,3-5 | Target | SE0 + gate |
| CATE | 1 | Source | 同 SE1 |

---

## 假设说明

| 假设 | 内容 |
|------|------|
| 1 | $Y(1), Y(0) \perp G \mid X$ (ignorability of dataset selection) |
| 2 | $p(X) = e_1(X)$（实验内外的倾向性得分相同） |
| 3 | $\frac{\text{Var}(Y(0) \mid X, G=1)}{\text{Var}(Y(0) \mid X, G=0)} = r_0(X)$ 已知或可估计 |
| 4 | $\mathbb{E}[Y(0) \mid X, G=0] = h(\mu_0(X))$（外部结果通过 $h$ 与 RCT 结果关联） |

---

## 注意：application 目录与 simulation 目录的差异

以上公式以 `simulation/` 目录为准。`application/` 目录中部分模型实现有细微差异：

1. **IPW4** (`application/model_ipw.py`): 使用 `(1-s)/(1-q)` 权重（target 方向），与 simulation 中的 `s/q`（source 方向）不同
2. **SN-IPS4** (`application/model_sn_ips.py`): 使用加权自归一化形式 `sum(num)/sum(den)` 而非简单的均值比值
3. **Switch4** (`application/model_switch.py`): indicator 阈值不同（`pw1 >= 15` vs `pw1 >= 0.15`），且 $w_1$ 和 $w_0$ 分别设置了独立的 indicator

请根据论文中的假设条件和目标域选择对应的公式。
