# 修正后的 LaTeX 方法描述

> 以下内容可直接复制到 LaTeX 中，替换原来的两个 subsection。
> 第一个 subsection（数据预处理）基本不变；第二个 subsection 完全重写以匹配实际代码。

---

## 可直接复制的 LaTeX 代码

```latex
\subsection{Preprocessing of real-world dataset}
After removing covariates with high missing rates, the analytical dataset contains 1993 observations and 101 covariates. For the experimental dataset, the treatment $A$ is generated from $\text{Bern}(0.5)$. The potential outcomes are simulated by extracting five features using principal component analysis (PCA) as follows. 
\begin{align*}
&Y(1) = 7Z_1 + 3Z_2  + 8Z_3  + 2Z_4  + 5Z_5 + \epsilon,\\
&Y(0) = 5Z_1 + 2Z_2 + 7Z_3 + Z_4 + 3Z_5+ \epsilon,
\end{align*}
where $\epsilon \sim \mathcal{N}(0,0.1)$ and $Z_i, i=1,2,3,4,5$ are the five principal components. For the external one-sided treatment dataset, all individuals receive treatment $A = 0$, and their outcomes $Y(0)$ are generated with $\tilde{\epsilon} \sim \mathcal{N}(0,0.2)$.

\subsection{Estimation of Nuisance Parameters and Policy Learning}
We adopt a full-sample plug-in approach for nuisance parameter estimation.
All nuisance functions are first estimated on the entire sample, then treated as known quantities in the policy learning objective.

\noindent\textbf{Nuisance estimation.}
The outcome regressions $\hat{\mu}_a(X)=\widehat{\mathbb{E}}[Y(a)\mid X,G=1]$ for $a=0,1$ are estimated via linear regression fitted on the RCT control ($A=0$, $G=1$) and treated ($A=1$, $G=1$) groups, respectively.
The experimental propensity score $\hat{e}_1(X)=\widehat{P}(A=1\mid X,G=1)$ is estimated via logistic regression on the RCT sample.
The sampling probability $\hat{s}(X)=\widehat{P}(G=1\mid X)$ and the marginal propensity $\hat{p}(X)=\widehat{P}(A=1\mid X)$ are estimated via logistic regression on the full sample.
The variance ratio $\hat{r}_0(X)$ is obtained by fitting separate variance regressions on the RCT control group and the external observational sample.
All predicted probabilities are clipped to $[0.1,0.9]$ for numerical stability.

\noindent\textbf{Policy learning.}
The estimated nuisance functions are plugged into the corresponding estimator.
The reward in the experimental dataset is given by
\begin{equation*}
\hat{R}_{1}(\pi_1) = \frac{1}{n} \sum_{i = 1}^{n} \varphi_1(Z_i; \hat e_1, \hat s, \hat \mu_0, \hat \mu_1),
\end{equation*}
where $\varphi_1$ denotes the influence function of the chosen estimator (Proposed, Direct, IPW, SN-IPW, Switch, or SE).
The policy $\pi_1(X)$ is parameterized as a multi-layer perceptron with architecture $d_{\text{in}}\to 128 \to 32 \to 1$ and a sigmoid output.
For each estimator, the network is trained by minimizing $-\hat{R}_1(\pi_1)$ using the Adam optimizer~\citep{kingma2015adam} with learning rates in $[10^{-4},10^{-3}]$.
Early stopping is applied based on the training loss (tolerance $10^{-4}$, patience 10 epochs).
The learned policy is evaluated on the RCT subsample using the observed counterfactual outcomes $Y_i(1)$ and $Y_i(0)$.

\noindent\textbf{Inference.}
The entire procedure (nuisance estimation, policy learning, and evaluation) is repeated over $T=50$ independent trials.
We report the mean and standard deviation of the policy value across trials.
```

---

## 与原来版本的主要改动

| 原来 | 修正后 |
|------|--------|
| 标题："...with **Sample Splitting**" | 标题：删掉 Sample Splitting |
| Steps 1-3 描述 K-fold cross-fitting 算法 | 删掉，改为全样本插件估计的文字描述 |
| 注释中提到 cross-fitting / Chernozhukov 等引用 | 删掉（当前代码未使用） |
| 未提及 MLP 网络结构 | 明确写出 $128\to 32\to 1$ |
| 未说明 Adam 和训练细节 | 补充 Adam、学习率范围、早停策略 |
| 未说明评估方式 | 明确写出在 RCT 子样本上用反事实结果评估 |
| 未说明 50 次重复实验 | 新增 Inference 段落说明 T=50 trials |
