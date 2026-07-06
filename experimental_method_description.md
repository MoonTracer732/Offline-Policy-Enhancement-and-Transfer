# 实验方法描述 —— 全样本插件估计 (Full-Sample Plug-in Estimation)

> 根据当前代码实际实现撰写的论文方法描述，可直接替换到论文中。

---

## 中文版

### 实验设置与评估流程

我们对每种估计方法重复 $T = 50$ 次独立实验以评估其稳定性，每次实验的完整流程如下。

**全样本插件估计（Full-Sample Plug-in Estimation）。** 在每次实验中，我们首先使用全部可用样本估计所有 nuisance 函数。具体而言：(i) 使用 RCT 控制组数据（$A=0, G=1$）训练线性回归模型 $clf_0$，估计 $\hat{\mu}_0(X) = \mathbb{E}[Y(0) \mid X, G=1]$；使用 RCT 实验组数据（$A=1, G=1$）训练线性回归模型 $clf_1$，估计 $\hat{\mu}_1(X) = \mathbb{E}[Y(1) \mid X, G=1]$；(ii) 在 RCT 样本上训练逻辑回归模型，估计实验组内的倾向性得分 $\hat{e}(X) = P(A=1 \mid X, G=1)$；(iii) 在全样本上训练逻辑回归模型，分别估计抽样概率 $\hat{s}(X) = P(G=1 \mid X)$ 和边际倾向性得分 $\hat{p}(X) = P(A=1 \mid X)$；(iv) 分别对 RCT 控制组和外部观测样本（OS）训练方差回归模型，计算方差比 $\hat{r}_0(X)$。所有 nuisance 函数的预测值均通过在同一全样本上应用已训练的模型得到，并裁剪（clipping）至 $[0.1, 0.9]$ 以保证数值稳定性。

**策略学习。** 将上述估计的 nuisance 函数作为已知量，代入相应的策略学习目标函数（IPW、DR、SE、SN-IPS 或 Switch 估计量）中。策略函数 $\pi(X)$ 由一个多层感知机（MLP）参数化，网络结构为 $d_{\text{in}} \to 16 \to 8 \to 1$（模拟实验）或 $d_{\text{in}} \to 128 \to 32 \to 1$（真实数据实验），使用 Sigmoid 激活函数输出 $[0,1]$ 范围内的策略概率。网络通过最小化对应估计量的负值进行训练，优化器为 Adam，学习率范围为 $10^{-4}$ 至 $10^{-3}$。训练在训练损失上采用早停策略（容忍度 $10^{-4}$，耐心值 10 个 epoch）以终止训练。

**策略评估。** 学习到的策略在留出的 RCT 子样本上进行评估，计算三个指标：(1) 策略价值（Policy Value）：$\hat{V}(\pi) = \frac{1}{n_{\text{RCT}}} \sum_{i \in \text{RCT}} [\pi(X_i) Y_i(1) + (1 - \pi(X_i)) Y_i(0)]$；(2) 策略误差（Policy Error）：$\frac{1}{n_{\text{RCT}}} \sum_{i \in \text{RCT}} [\pi^*(X_i) - \pi(X_i)]^2$，其中 $\pi^*$ 为由反事实结果得到的最优策略；(3) 福利（Welfare）：$\sum_{i \in \text{RCT}} [Y_i(1) - Y_i(0)] \cdot \pi(X_i)$。最终报告所有 $T$ 次实验的均值和标准差。

我们注意到，当前实现未采用 cross-fitting 技术——nuisance 函数的训练和策略学习使用了同一批数据。然而，由于所有 nuisance 函数均通过参数化线性/逻辑回归模型（而非灵活的深度神经网络）进行估计，过拟合风险相对有限。在后续工作中，引入 $K$-折 cross-fitting 以进一步消除潜在偏差是值得探索的方向。

---

## English Version

### Experimental Setup and Evaluation Procedure

We conduct $T = 50$ independent trials for each estimation method to assess stability. The complete procedure for a single trial is as follows.

**Full-Sample Plug-in Estimation.** In each trial, all nuisance functions are first estimated using the entire available sample. Specifically: (i) $\hat{\mu}_0(X) = \mathbb{E}[Y(0) \mid X, G=1]$ is estimated via linear regression fitted on the RCT control group ($A=0, G=1$), and $\hat{\mu}_1(X) = \mathbb{E}[Y(1) \mid X, G=1]$ via linear regression fitted on the RCT treated group ($A=1, G=1$); (ii) the experimental propensity score $\hat{e}(X) = P(A=1 \mid X, G=1)$ is estimated via logistic regression on the RCT sample; (iii) the sampling probability $\hat{s}(X) = P(G=1 \mid X)$ and the marginal propensity score $\hat{p}(X) = P(A=1 \mid X)$ are estimated via logistic regression on the full sample; (iv) the variance ratio $\hat{r}_0(X)$ is obtained by fitting variance regression models separately on the RCT control group and the external observational sample (OS). All nuisance predictions are obtained by applying the fitted models to the same full sample, and propensity scores are clipped to $[0.1, 0.9]$ for numerical stability.

**Policy Learning.** The estimated nuisance functions are treated as known quantities and plugged into the corresponding policy learning objective (IPW, DR, SE, SN-IPS, or Switch estimator). The policy function $\pi(X)$ is parameterized by a multi-layer perceptron (MLP) with architecture $d_{\text{in}} \to 16 \to 8 \to 1$ (simulation) or $d_{\text{in}} \to 128 \to 32 \to 1$ (real-data application), employing a Sigmoid activation at the output layer to produce policy probabilities in $[0,1]$. The network is trained by minimizing the negative of the corresponding estimator using the Adam optimizer, with learning rates ranging from $10^{-4}$ to $10^{-3}$. Early stopping is applied based on the training loss (tolerance $10^{-4}$, patience 10 epochs).

**Policy Evaluation.** The learned policy is evaluated on the held-out RCT subsample using three metrics: (1) Policy Value: $\hat{V}(\pi) = \frac{1}{n_{\text{RCT}}} \sum_{i \in \text{RCT}} [\pi(X_i) Y_i(1) + (1 - \pi(X_i)) Y_i(0)]$; (2) Policy Error: $\frac{1}{n_{\text{RCT}}} \sum_{i \in \text{RCT}} [\pi^*(X_i) - \pi(X_i)]^2$, where $\pi^*$ is the oracle optimal policy derived from counterfactual outcomes; (3) Welfare: $\sum_{i \in \text{RCT}} [Y_i(1) - Y_i(0)] \cdot \pi(X_i)$. The mean and standard deviation across all $T$ trials are reported.

We note that the current implementation does not employ cross-fitting — nuisance functions are trained and the policy is learned on the same data. However, since all nuisance functions are estimated via parametric linear/logistic regression models (rather than flexible deep neural networks), the overfitting concern is relatively limited. Incorporating $K$-fold cross-fitting to further eliminate potential bias is a worthwhile direction for future work.

---

## 与 Cross-fitting 的区别说明（补充讨论）

| 当前做法 | 标准 Cross-fitting |
|---------|-------------------|
| Nuisances 使用全部数据训练 | Nuisances 在 $K-1$ 折（补集）上训练 |
| Nuisances 在全部数据上预测（训练数据即为预测数据） | Nuisances 仅在当前折上预测（训练与预测数据分离） |
| 策略模型用全部数据 + 全样本 nuisances 训练 | 策略模型每折独立训练，使用该折数据 + 该折 cross-fitted nuisances |
| 一次 trial = 一次全样本训练 + RCT 评估 | 一次 trial = K 折 cross-fitting 的平均 |
| 早停在训练 loss 上判断 | 不需改动（仍可在折内训练数据上使用早停） |

### 为什么当前做法的过拟合风险相对可控

1. **Nuisance 模型容量低**：$\mu_0$, $\mu_1$, $r_0$ 使用线性回归，$e$, $s$, $p$ 使用逻辑回归——这些是高度参数化的低容量模型，不太容易严重过拟合。
2. **Nuisances 作为固定输入**：在策略网络的损失函数中，nuisances 作为前向传播的固定权重（而非与策略网络联合优化），nuisances 的估计误差不会通过梯度反向传播被放大。
3. **策略评估在 RCT 子样本上进行**：最终评估未使用 nuisances，而是直接使用反事实结果 $Y(1)$ 和 $Y(0)$，避免了 nuisances 误差对评估的直接影响。

### 后续改进方向

若审稿人要求或希望在修订版中加强，可在 `pred()` 函数中引入 $K=5$ 折 cross-fitting：

- 使用 `sklearn.model_selection.KFold` 对全样本索引进行划分
- 对每个 fold，在补集上训练所有 nuisance 模型，在 fold 上预测并训练策略网络
- 最终策略价值为各 fold 评估结果的均值
