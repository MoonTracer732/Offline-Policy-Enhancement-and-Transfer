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
> - $r_0(X) = \frac{\text{Var}(Y(0) \mid X, G=1)}{\text{Var}(Y(0) \mid X, G=0)}$ = 方差比（Assumption 3）
> - $r_{0c}(X) = \beta^2 \cdot \frac{\text{Var}(Y(0) \mid X, G=1)}{\text{Var}(Y(0) \mid X, G=0)}$ = 修正方差比（Assumption 4，外部方差以 $h(\mu_0(X))$ 为均值计算）
> - $w_1(X) = e_1(X) \cdot s(X)$
> - $w_0(X) = (1-e_1(X)) \cdot s(X) + (1-s(X)) \cdot r_0(X)$（Assumption 1,3 下使用 $r_0$；Assumption 1,4 下使用 $r_{0c}$）
> - $h(\cdot)$: $h(u) = \alpha + \beta u$，满足 $\mathbb{E}[Y(0) \mid X, G=0] = h(\mu_0(X))$（假设4），通过线性回归直接拟合
> - $\beta = h'(u)$ = $h$ 的导数（常数）
> - $\tilde{Y}_{0,h} = \mu_0(X) + \frac{Y - h(\mu_0(X))}{\beta} = \frac{Y - \alpha}{\beta}$ = 修正伪结果（逆变换至 RCT 尺度）

---

## 假设说明

\begin{assumption} \label{assumption1}  For all $X$ in the experimental dataset,  
\begin{itemize}
\item[(i)] Unconfoundedness: $ A \indep \{Y(1), Y(0)\} \mid X, G=1$;
\item[(ii)] Overlap: $0<e_1(X)  \overset{\textup{def}}{=} \mathbb{P}(A = 1 | X, G = 1) <1$, where $e_1(X)$ is the propensity score for the experimental dataset;
\item[(iii)] Positivity of sampling score: $0  <{s(X)}  \overset{\textup{def}}{=} \mathbb{P}(G = 1 | X)  <1$, where $s(X)$ is the sampling score.
\end{itemize}
\end{assumption}

\begin{assumption} \label{assumption2}
$Y(0) \indep G \mid X$.
\end{assumption}

\begin{assumption} \label{assumption3}
$\mathbb{E}[Y(0) \mid X, G=1] = \mathbb{E}[Y(0) \mid X, G=0]$ 
\end{assumption}

\begin{assumption} \label{assumption4}
 $\mathbb{E}(Y(0)\mid X, G=0) = h\{\mathbb{E}(Y(0) \mid X, G=1)\}$, where  $h(\cdot)$ is a differentiable function.    
\end{assumption}

The concept-shift function $h(\cdot)$ quantifies the deviation between the two conditional expectations. In our implementation, we adopt a linear parametrization:
\begin{itemize}
\item Linear shift: $h(u) = \alpha + \beta u$, fitted via OLS on the external control sample: $\hat{h} = \arg\min \sum_{i \in \text{OS}} (Y_i - \alpha - \beta \cdot \mu_0(X_i))^2$.
\end{itemize} 

\begin{assumption} \label{assumption5}
$\mathbb{E}[Y(1) | X, G=1] = \mathbb{E}[Y(1) | X, G=0]$ 
\end{assumption}

\begin{assumption} \label{assumption6}
$\mathbb{E}(Y(1) | X, G=0) = \psi\{\mathbb{E}(Y(1) | X, G=1)\}$.  
\end{assumption}

---

## 实验研究问题 (RQs)

\begin{itemize}
    \item \textbf{RQ1: } Does integrating external one-sided data improve estimation efficiency compared with using the primary dataset alone?
    \item \textbf{RQ2: } In the general case where $r_0(X) < 1$, does incorporating an external one-sided treatment dataset weighted by $r_0(X)$ improve estimation efficiency?
    \item \textbf{RQ3: } Are the proposed methods robust to different degrees of variance shift, as characterized by $r_0(X)$?
    \item \textbf{RQ4: } Can the proposed methods effectively address concept shift while maintaining superior performance?
    \item \textbf{RQ5: } Can the proposed methods effectively achieve policy transfer under covariate shift?
    \item \textbf{RQ6: } Sensitivity Analysis for Concept Shift.
\end{itemize}

Overall, RQ1–RQ4 primarily concern policy enhancement (Source Policy), whereas RQ5 focuses on policy transfer (Target Policy).

---

## 一、Outcome Regression (OR / Direct) 族

### OR1 — Source Policy（仅 RCT 数据, Assumption 1）

$$\hat{R}_1^{\text{OR}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{G_i}{q}\Big[\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big]$$

### OR0 — Target Policy（仅 OS 数据）

$$\hat{R}_0^{\text{OR}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{1-G_i}{1-q}\Big[\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big]$$

---

## 二、IPW 族

### IPW1 — Assumption 1 only（Source Policy）

$$\hat{R}_1^{\text{IPW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{G_i}{q}\left[ \frac{\pi(X_i) A_i Y_i}{e_1(X_i)} + \frac{(1-\pi(X_i))(1-A_i)Y_i}{1-e_1(X_i)} \right]$$

### IPW2 — Assumptions 1-2（Source Policy）

$$\hat{R}_1^{\text{IPW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{s(X_i)}{q}\left[ \frac{\pi(X_i) G_i A_i Y_i}{p(X_i)} + \frac{(1-\pi(X_i))(1-A_i)Y_i}{1-p(X_i)} \right]$$

### IPW3 — Assumptions 1,3（Source Policy）

$$\hat{R}_1^{\text{IPW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i) Y_i}{w_0(X_i)} \right]$$

其中 $w_1(X)=e_1(X)s(X)$, $w_0(X)=(1-e_1(X))s(X)+(1-s(X))r_0(X)$。

### IPW4 — Assumptions 1,4（Source Policy，使用 $r_{0c}$ 及修正伪结果）

$$\hat{R}_1^{\text{IPW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_{0c}(X_i)\left(\mu_0(X_i) + \frac{Y_i - h(\mu_0(X_i))}{\beta}\right)}{w_0(X_i)} \right]$$

其中 $w_0(X)=(1-e_1(X))s(X)+(1-s(X))r_{0c}(X)$，且 $r_{0c}(X) = \beta^2 \cdot \frac{\text{Var}(Y(0)|X,G=1)}{\text{Var}(Y(0)|X,G=0)}$（外部方差以 $h(\mu_0(X))$ 为均值）。

> **注**：修正伪结果 $\mu_0(X) + \frac{Y - h(\mu_0(X))}{\beta} = \frac{Y-\alpha}{\beta}$ 实质上是 $h^{-1}(Y)$ 在线性 $h$ 下的形式，将外部控制结果逆变换回 RCT 尺度。

### IPW0 — Assumptions 1,3-5（Target Policy）

$$\hat{R}_0^{\text{IPW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i)) r_0(X_i) Y_i}{w_0(X_i)} \right]$$

---

## 三、DR / SE (Semi-Efficient) 族

### SE1 — Assumption 1 only（Source Policy）

$$\hat{R}_1^{\text{SE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{G_i}{q}\left[ \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{e_1(X_i)} + \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{1-e_1(X_i)} + \pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i) \right]$$

### SE2 — Assumptions 1-2（Source Policy）

$$\hat{R}_1^{\text{SE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{s(X_i)}{q} \cdot \frac{\pi(X_i) G_i A_i (Y_i - \mu_1(X_i))}{p(X_i)} + \frac{s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{1-p(X_i)} + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

### SE3 — Assumptions 1,3（Source Policy）

$$\hat{R}_1^{\text{SE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

其中 $w_0(X)=(1-e_1(X))s(X)+(1-s(X))r_0(X)$。

### SE4 — Assumptions 1,4（Source Policy，使用 $r_{0c}$）

$$\hat{R}_1^{\text{SE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_{0c}(X_i)(Y_i - h(\mu_0(X_i)))}{\beta \cdot w_0(X_i)} + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

其中 $w_0(X)=(1-e_1(X))s(X)+(1-s(X))r_{0c}(X)$，$r_{0c}$ 定义同上。

### SE0 — Assumptions 1,3-5（Target Policy）

$$\hat{R}_0^{\text{SE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{(1-G_i)(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i)) r_0(X_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{1-G_i}{1-q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

---

## 四、SN-IPS (Self-Normalized IPS) 族

> SN-IPS 与 IPW 的区别：分子除以 IPW 权重的和（self-normalization），而非 $n$。

### SN-IPS1 — Assumption 1 only（Source Policy）

$$\hat{R}_1^{\text{SN-IPS}}(\pi) = \frac{\sum_{i=1}^{n} \frac{G_i}{q}\left[ \frac{\pi(X_i) A_i Y_i}{e_1(X_i)} + \frac{(1-\pi(X_i))(1-A_i)Y_i}{1-e_1(X_i)} \right]}{\sum_{i=1}^{n} \frac{G_i}{q}}$$

### SN-IPS2 — Assumptions 1-2（Source Policy）

$$\hat{R}_1^{\text{SN-IPS}}(\pi) = \frac{\sum_{i=1}^{n} \frac{s(X_i)}{q}\left[ \frac{\pi(X_i) G_i A_i Y_i}{p(X_i)} + \frac{(1-\pi(X_i))(1-A_i)Y_i}{1-p(X_i)} \right]}{\sum_{i=1}^{n} \frac{s(X_i)}{q}}$$

### SN-IPS3 — Assumptions 1,3（Source Policy）

$$\hat{R}_1^{\text{SN-IPS}}(\pi) = \frac{\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i) Y_i}{w_0(X_i)} \right]}{\sum_{i=1}^{n} \frac{G_i s(X_i)}{q}}$$

### SN-IPS4 — Assumptions 1,4（Source Policy，使用 $r_{0c}$ 及修正伪结果）

$$\hat{R}_1^{\text{SN-IPS}}(\pi) = \frac{\sum_{i=1}^{n} \left[ \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_{0c}(X_i)\left(\mu_0(X_i) + \frac{Y_i - h(\mu_0(X_i))}{\beta}\right)}{w_0(X_i)} \right]}{\sum_{i=1}^{n} \frac{G_i s(X_i)}{q}}$$

其中 $w_0(X)=(1-e_1(X))s(X)+(1-s(X))r_{0c}(X)$。

### SN-IPS0 — Assumptions 1,3-5（Target Policy）

$$\hat{R}_0^{\text{SN-IPS}}(\pi) = \frac{\sum_{i=1}^{n} \left[ \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{\pi(X_i) A_i Y_i}{w_1(X_i)} + \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i))(1-A_i)Y_i}{w_0(X_i)} + \frac{(1-G_i)(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i)) r_0(X_i) Y_i}{w_0(X_i)} \right]}{\sum_{i=1}^{n} \frac{G_i(1-s(X_i))}{1-q}}$$

---

## 五、Switch 族

> Switch 与 SE 的区别：当分母倾向性得分过小时（$e_1(X) < 0.15$ 或 $w_1(X) < 0.15$），通过 indicator 门控关闭 AIPW 项的贡献，仅保留结果回归项。公式中的 $\mathbf{1}\{\cdot\}$ 表示 indicator 函数。

### Switch1 — Assumption 1 only（Source Policy）

$$\hat{R}_1^{\text{SW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \mathbf{1}\{e_1(X_i) \ge 0.15\} \cdot \frac{G_i}{q}\left( \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{e_1(X_i)} + \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{1-e_1(X_i)} \right) + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

### Switch2 — Assumptions 1-2（Source Policy）

$$\hat{R}_1^{\text{SW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \mathbf{1}\{e_1(X_i) \ge 0.15\} \cdot \frac{s(X_i)}{q}\left( \frac{\pi(X_i) G_i A_i (Y_i - \mu_1(X_i))}{p(X_i)} + \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{1-p(X_i)} \right) + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

### Switch3 — Assumptions 1,3（Source Policy）

$$\hat{R}_1^{\text{SW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \mathbf{1}\{w_1(X_i) \ge 0.15\} \cdot \left( \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_0(X_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} \right) + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

### Switch4 — Assumptions 1,4（Source Policy，使用 $r_{0c}$，独立 indicator）

$$\hat{R}_1^{\text{SW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \mathbf{1}\{w_1(X_i) \ge 0.15\} \cdot \frac{G_i s(X_i)}{q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \mathbf{1}\{w_0(X_i) \ge 0.15\} \cdot \frac{G_i s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \mathbf{1}\{w_0(X_i) \ge 0.15\} \cdot \frac{(1-G_i)s(X_i)}{q} \cdot \frac{(1-\pi(X_i))(1-A_i) r_{0c}(X_i)(Y_i - h(\mu_0(X_i)))}{\beta \cdot w_0(X_i)} + \frac{G_i}{q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

其中 $w_0(X)=(1-e_1(X))s(X)+(1-s(X))r_{0c}(X)$。

> **注**：Switch4 对 $w_1$ 和 $w_0$ 分别使用独立的 indicator 门控，而非单一 indicator。

### SW0 — Assumptions 1,3-5（Target Policy）

$$\hat{R}_0^{\text{SW}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \left[ \mathbf{1}\{w_1(X_i) \ge 0.15\} \cdot \left( \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{w_1(X_i)} + \frac{G_i(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} + \frac{(1-G_i)(1-s(X_i))}{1-q} \cdot \frac{(1-\pi(X_i)) r_0(X_i)(Y_i - \mu_0(X_i))}{w_0(X_i)} \right) + \frac{1-G_i}{1-q}\Big(\pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i)\Big) \right]$$

---

## 六、CATE

> CATE 与 SE1 完全相同。

$$\hat{R}_1^{\text{CATE}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{G_i}{q}\left[ \frac{\pi(X_i) A_i (Y_i - \mu_1(X_i))}{e_1(X_i)} + \frac{(1-\pi(X_i))(1-A_i)(Y_i - \mu_0(X_i))}{1-e_1(X_i)} + \pi(X_i)\mu_1(X_i) + (1-\pi(X_i))\mu_0(X_i) \right]$$

---

## 汇总表

| 估计量 | 假设 | 目标域 | 使用的方差比 | 特点 |
|--------|------|--------|-------------|------|
| OR1 | 1 | Source (G=1) | — | 仅结果回归 |
| OR0 | 任意 | Target (G=0) | — | 仅结果回归 |
| IPW1 | 1 | Source | — | 仅 IPW 权重 |
| IPW2 | 1-2 | Source | — | IPW + s(X),p(X) |
| IPW3 | 1,3 | Source | $r_0$ | IPW + $r_0(X)$ |
| IPW4 | 1,4 | Source | $r_{0c}$ | IPW + $h(\cdot)$ + 修正伪结果 |
| IPW0 | 1,3-5 | Target | $r_0$ | IPW target |
| SE1 | 1 | Source | — | DR/AIPW |
| SE2 | 1-2 | Source | — | DR + s(X),p(X) |
| SE3 | 1,3 | Source | $r_0$ | DR + $r_0(X)$ |
| SE4 | 1,4 | Source | $r_{0c}$ | DR + $h(\cdot)$ |
| SE0 | 1,3-5 | Target | $r_0$ | DR target |
| SN-IPS1 | 1 | Source | — | IPW + 自归一化 |
| SN-IPS2 | 1-2 | Source | — | 自归一化 + s,p |
| SN-IPS3 | 1,3 | Source | $r_0$ | 自归一化 + $r_0$ |
| SN-IPS4 | 1,4 | Source | $r_{0c}$ | 自归一化 + $h(\cdot)$ + 修正伪结果 |
| SN-IPS0 | 1,3-5 | Target | $r_0$ | 自归一化 target |
| Switch1 | 1 | Source | — | SE1 + gate on $e_1$ |
| Switch2 | 1-2 | Source | — | SE2 + gate on $e_1$ |
| Switch3 | 1,3 | Source | $r_0$ | SE3 + gate on $w_1$ |
| Switch4 | 1,4 | Source | $r_{0c}$ | SE4 + 独立 gate on $w_1$, $w_0$ |
| SW0 | 1,3-5 | Target | $r_0$ | SE0 + gate on $w_1$ |
| CATE | 1 | Source | — | 同 SE1 |

---

## 假设说明

| 假设 | 内容 |
|------|------|
| 1 | $A \indep \{Y(1), Y(0)\} \mid X, G=1$ (unconfoundedness in RCT) |
| 2 | $Y(0) \indep G \mid X$ (transportability of control outcome) |
| 3 | $\frac{\text{Var}(Y(0) \mid X, G=1)}{\text{Var}(Y(0) \mid X, G=0)} = r_0(X)$ 已知或可估计 |
| 4 | $\mathbb{E}[Y(0) \mid X, G=0] = h(\mu_0(X))$（concept shift：外部结果通过 $h$ 与 RCT 结果关联） |
| 5 | $\mathbb{E}[Y(1) \mid X, G=1] = \mathbb{E}[Y(1) \mid X, G=0]$（transportability of treatment outcome） |
| 6 | $\mathbb{E}[Y(1) \mid X, G=0] = \psi\{\mathbb{E}[Y(1) \mid X, G=1]\}$（treatment concept shift） |

---

## 关键算法改动说明（与上一版对比）

### 1. 修正方差比 $r_{0c}(X)$

Assumption 4 模型（IPW4, SE4, SN-IPS4, Switch4）现在使用修正方差比：

$$r_{0c}(X) = \beta^2 \cdot \frac{\text{Var}(Y(0) \mid X, G=1)}{\text{Var}(Y(0) \mid X, G=0)}$$

其中外部方差以 $h(\mu_0(X))$（而非 $\mu_0(X)$）为均值计算。这一定义同时影响 $w_0(X)$ 的分母构造：
$$w_0(X) = (1-e_1(X)) \cdot s(X) + (1-s(X)) \cdot r_{0c}(X)$$

### 2. IPW4 和 SN-IPS4 的修正伪结果

外部控制项的伪结果从 $(Y - h(\mu_0))/\beta$ 改为：
$$\mu_0(X) + \frac{Y - h(\mu_0(X))}{\beta} = \frac{Y - \alpha}{\beta}$$

这是 $h^{-1}(Y)$ 在线性 $h(u)=\alpha+\beta u$ 下的解析形式。

### 3. Switch4 的改动

- **目标域**：从 Target Policy（$(1-s)/(1-q)$ 加权）改为 Source Policy（$s/q$ 加权）
- **Indicator**：从单一 $\mathbf{1}\{w_1 \ge 0.15\}$ 改为独立的 $\mathbf{1}\{w_1 \ge 0.15\}$ 和 $\mathbf{1}\{w_0 \ge 0.15\}$
- **结果回归项**：从 $(1-G)/(1-q)$ 改为 $G/q$
- **阈值**：统一为 0.15

### 4. $h(\cdot)$ 的估计方式

$h(u) = \alpha + \beta u$ 现在通过单步线性回归直接拟合：
$$\hat{\alpha}, \hat{\beta} = \arg\min \sum_{i \in \text{OS}} (Y_i - \alpha - \beta \cdot \mu_0(X_i))^2$$

替代了之前的两阶段方法（先 $\text{clf\_h0}$ 再 $\text{h\_function}$）。

### 5. simulation/ 与 application/ 代码已统一

两目录中的 IPW4、SN-IPS4、Switch4 实现现已保持一致（均使用 $s/q$ Source 方向加权和修正伪结果）。
