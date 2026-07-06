# Offline Policy Enhancement and Transfer (离线策略增强与迁移)

## 项目概述

本项目旨在评估一种新颖的**离线策略学习与迁移**方法的性能。研究的核心问题是：**如何利用一个随机对照试验（RCT）数据集和一个外部单边处理（Observational Study）数据集，共同学习最优的个性化处理分配策略**。

项目实现了五大类估计器（Direct/OR、IPW、SE、SN-IPW、Switch），并在四种不同的假设条件下（ASM1 ~ ASM4）进行策略优化。所有实验既在模拟数据集上验证，也在真实世界数据集（Communities and Crime）上进行了应用验证。

---

## 目录结构总览

```
├── README.md                          // 帮助文档
├── .gitattributes                     // Git 配置文件
├── .gitignore                         // Git 忽略规则
├── .idea/                             // IDE 配置文件 (PyCharm/MarsCode)
│
├── simulation/                        // 模拟数据集实验
│   ├── sim_data/                      // 模拟数据 (CSV)
│   ├── data_generate.py               // 基础模拟数据生成
│   ├── data_generate_assumption4.py   // ASM4 条件模拟数据生成
│   ├── data_generate_assumption4_drift.py // ASM4 均值漂移模拟数据生成
│   ├── asm4_concept_shift_exp.py      // ASM4 概念偏移验证实验
│   ├── model_dr.py                    // Direct (OR) 估计器模型
│   ├── model_ipw.py                   // IPW 估计器模型
│   ├── model_se.py                    // SE (Self-Normalized Efficient) 估计器模型
│   ├── model_sn_ips.py               // SN-IPW 估计器模型
│   ├── model_switch.py               // Switch 估计器模型
│   ├── SE2_SE1.py                     // r₀=1 条件下的策略改进实验
│   ├── policy_improvement_add.py      // SN-IPW 方法的策略改进 (r₀<1)
│   ├── policy_improvement_add2.py     // Switch 方法的策略改进 (r₀<1)
│   ├── policy_improvement_add3.py     // ASM4 条件下的 Switch 方法策略改进
│   ├── policy_transfer.py             // 策略迁移实验 (目标数据集)
│   ├── app_policy_unified.py          // 统一策略改进运行器 (命令行版)
│   └── app_policy_unified_backup_or1_ipw123.py // 备份文件
│
├── simulation_original/               // 原始版模拟实验代码 (备份/参考)
│   ├── sim_data/                      // 原始模拟数据
│   ├── data_generate.py               // 原始数据生成
│   ├── model_dr.py / model_ipw.py / model_se.py / model_sn_ips.py / model_switch.py
│   ├── SE2_SE1.py / policy_improvement.py
│   ├── policy_improvement_add.py / policy_improvement_add2.py
│   ├── policy_improvement_backup_or1_ipw123.py
│   └── policy_transfer.py
│
├── sensitive analysis/                // 敏感性分析实验
│   ├── X_data_generate.py             // 协变量偏移敏感性数据生成
│   ├── model_dr.py / model_ipw.py / model_se.py  // 估计器模型 (与 simulation 版本一致)
│   ├── shift_OS.py                    // 协变量偏移度对外部数据集策略迁移的影响
│   ├── shift_RCT.py                   // 协变量偏移度对源数据集策略改进的影响
│   ├── r_0_RCT.py                     // 方差比 r₀ 对策略改进的影响
│   ├── plot_r0.py                     // r₀ 敏感性分析图表生成
│   ├── plot_shift.py                  // 协变量偏移敏感性分析图表生成
│   └── plot1.pdf ~ plot9.pdf          // 敏感性分析图表输出
│
└── application/                       // 真实数据集实验
    ├── app_data/                      // 真实数据集 (Communities and Crime)
    │   ├── communities+and+crime/     // 原始 UCI 数据集
    │   ├── crime0_PC.csv, crime0_PC0.csv, crime0_PC_less.csv  // 外部数据集变体
    │   └── crime1_PC.csv, crime1_PC1.csv, crime1_PC_less.csv  // RCT数据集变体
    ├── semidata_generate.py           // 半合成数据处理与特征生成
    ├── model_dr.py / model_ipw.py / model_se.py / model_sn_ips.py / model_switch.py
    ├── app_policy_improvement.py       // 策略改进实验 (OR/IPW/SE 方法, r₀<1)
    ├── app_policy_improvement_add.py   // SN-IPW 方法策略改进
    ├── app_policy_improvement_add2.py  // Switch 方法策略改进
    ├── app_policy_transfer.py          // 策略迁移实验
    ├── app_SE2_SE1.py                  // r₀=1 条件下的策略改进实验
    └── app_policy_unified.py           // 统一策略改进运行器 (命令行版)
```

---

## 一、核心模型文件 (Core Model Files)

这五个模型文件是本项目的理论核心，分别实现了不同的估计器。每个估计器都有多个子类，对应不同的假设条件组合。

### 1. `model_se.py` — SE (Self-Normalized Efficient) 估计器

**用途**：实现自归一化高效估计器，用于从实验数据和外部数据中学习最优策略。

**包含的模型类**：

| 类名 | 假设条件 | 描述 |
|------|----------|------|
| `Model_policy1` | ASM1 | 仅使用RCT数据集，学习源数据集最优策略 |
| `Model_policy2` | ASM1,2 | 使用RCT+外部数据集，学习源数据集最优策略 |
| `Model_policy3` | ASM1,3 | 引入方差比 r₀(X)，使用两数据集学习源数据集最优策略 |
| `Model_policy4` | ASM1,4 | 引入 h(·) 函数漂移修正，使用两数据集学习目标数据集最优策略 |
| `Model_policy0` | ASM1,3-4 | 同时使用 r₀ 和 h(·)，学习目标数据集最优策略 |

**关键公式**：
- Loss1: 基于 DR (Doubly Robust) 风格的损失，使用 RCT 倾向性得分 e(X) 进行 IPW 加权
- Loss2: 使用选择模型 s(X) 和合并倾向性得分 p(X) 进行跨数据集加权
- Loss3: 引入方差比 r₀(X) 修正外部数据集中控制组结果的方差差异
- Loss0: 综合 r₀(X) 和 h(μ₀(X)) 函数进行目标数据集策略学习

**神经网络结构**：MLP (输入维度 → 128 → 32 → 1, 使用 Sigmoid 激活)

**输出**：学习到的策略函数 π(x) ∈ (0, 1)，表示给定特征 X 时采取处理的概率。

---

### 2. `model_dr.py` — DR (Direct / Outcome Regression) 估计器

**用途**：实现直接回归估计器 (也称为 OR estimator)，直接基于结果回归模型学习策略。

**包含的模型类**：

| 类名 | 假设条件 | 描述 |
|------|----------|------|
| `Model_policy_OR1` | 任意假设 | 仅使用RCT数据，最大化源数据集 reward |
| `Model_policy_OR0` | 任意假设 | 使用外部数据，最大化目标数据集 reward |

**关键公式**：
- Loss_OR1: `-E[(G/q) * (π(X)·μ₁(X) + (1-π(X))·μ₀(X))]` — 源数据集 reward 最大化
- Loss_OR0: `-E[((1-G)/(1-q)) * (π(X)·μ₁(X) + (1-π(X))·μ₀(X))]` — 目标数据集 reward 最大化

**输出**：策略函数 π(x) ∈ (0, 1)。

---

### 3. `model_ipw.py` — IPW (Inverse Probability Weighting) 估计器

**用途**：实现逆概率加权估计器，通过对观察结果进行倾向性加权来学习策略。

**包含的模型类**：

| 类名 | 假设条件 | 描述 |
|------|----------|------|
| `Model_policy_IPW1` | ASM1 | 仅RCT数据，使用 e(X) 进行 IPW 加权 |
| `Model_policy_IPW2` | ASM1,2 | 两数据集，使用 s(X) 和 p(X) 进行跨数据集 IPW |
| `Model_policy_IPW3` | ASM1,3 | 引入 r₀(X) 的 IPW 估计 |
| `Model_policy_IPW4` | ASM1,4 | 引入 h(·) 函数和 r₀(X) 的完整 IPW 估计 |
| `Model_policy_IPW0` | ASM1,3-4 | 综合版，目标数据集策略学习 |

**输出**：策略函数 π(x) ∈ (0, 1)。

---

### 4. `model_sn_ips.py` — SN-IPW (Self-Normalized IPW) 估计器

**用途**：实现自归一化逆概率加权估计器。与标准 IPW 不同，SN-IPW 通过除以权重的均值来进行自归一化，提高估计的稳定性。

**包含的模型类**：

| 类名 | 假设条件 | 描述 |
|------|----------|------|
| `Model_policy_SN_IPS1` | ASM1 | 自归一化 IPW，仅RCT数据 |
| `Model_policy_SN_IPS2` | ASM1,2 | 自归一化 IPW，两数据集 |
| `Model_policy_SN_IPS3` | ASM1,3 | 引入 r₀(X) 的自归一化 IPW |
| `Model_policy_SN_IPS4` | ASM1,4 | 引入 h(·) 函数的自归一化 IPW (使用加权求和替代加权均值) |
| `Model_policy_SN_IPS0` | ASM1,3-4 | 综合版，目标数据集策略学习 |

**输出**：策略函数 π(x) ∈ (0, 1)。

---

### 5. `model_switch.py` — Switch 估计器

**用途**：实现 Switch 方法估计器。Switch 方法通过设置倾向性得分的阈值（如 e(X) ≥ 0.15），仅在倾向性得分足够高的区域使用 IPW 部分，否则退回到 DR 部分，从而提高估计的稳健性。

**包含的模型类**：

| 类名 | 假设条件 | 描述 |
|------|----------|------|
| `Model_policy1_sw` | ASM1 | Switch 方法，仅RCT数据 (阈值: e(X) ≥ 0.15) |
| `Model_policy2_sw` | ASM1,2 | Switch 方法，两数据集 (阈值: e(X) ≥ 0.15) |
| `Model_policy3_sw` | ASM1,3 | Switch 方法，引入 r₀(X) (阈值: pw₁(X) ≥ 0.15) |
| `Model_policy4_sw` | ASM1,4 | Switch 方法，引入 h(·) 函数 (双重阈值: pw₁ ≥ 15, pw₀ ≥ 15) |
| `Model_policy_SW0` | ASM1,3-4 | Switch 方法，目标数据集策略学习 |
| `Model_policy_CATE` | ASM1 | 基于 CATE (Conditional Average Treatment Effect) 的直接方法 |

**输出**：策略函数 π(x) ∈ (0, 1)。

---

## 二、模拟实验文件 (Simulation Files)

### 数据生成文件

#### `simulation/data_generate.py`
- **用途**：生成基础的模拟 RCT 数据集和外部单边数据集
- **数据规格**：
  - RCT 数据：n₁ = 3000, 处理/控制比例 1:1, X ~ N(μ₁, Σ₁)
  - 外部数据：n₀ = 10000, 全部为控制组 (A=0), X ~ N(μ₀, Σ₀)
- **特征变换**：X₁ = 5X[:,0]·X[:,1], X₂ = 5(X[:,1])², X₃ = 5X[:,2]/max(5,X₁)
- **结果生成**：
  - Y₁ = 12X₁ + |18X₂| + 14X₃ + ε₁
  - Y₀ = 6X₁ + 7X₂ + |6X₃| + ε₀
- **输出**：`sim_data/data1_r0_2.csv`, `sim_data/data0_r0_2.csv` (方差比 r₀ ≈ 1/2)

#### `simulation/data_generate_assumption4.py`
- **用途**：生成满足 ASM4 (均值漂移) 条件的模拟数据
- **与基础版的区别**：外部数据集的 Y₀ 噪声方差更大 (ε₀' ~ N(0, 4))
- **输出**：`sim_data/data1_r0_2_assumption4.csv`, `sim_data/data0_r0_2_assumption4.csv`

#### `simulation/data_generate_assumption4_drift.py`
- **用途**：生成带有可配置均值漂移参数的 ASM4 数据
- **关键参数**：
  - `ALPHA = 6.0`：外部控制组均值的加性偏移
  - `BETA = 1.4`：外部控制组均值的乘性漂移系数
- **漂移模型**：E[Y(0)|X, G=0] = h(μ₀(X)) = α + β·μ₀(X)
- **输出**：`sim_data/data0_r0_2_assumption4.csv`, `sim_data/data1_r0_2_assumption4.csv`

#### `simulation/asm4_concept_shift_exp.py`
- **用途**：ASM4 概念偏移 (concept shift) 的基准验证实验
- **实验设计**：在 4 种 h(·) 函数设置下 (identity/location/scale/nonlinear) 比较 4 种方法：
  1. **RCT-only**：忽略外部数据
  2. **Naive**：直接池化外部控制数据（假设 h=identity）
  3. **ASM4_oracle**：使用真实的 h, h' 进行伪结果修正
  4. **ASM4_est**：使用估计的 h, h' 进行伪结果修正
- **评估指标**：ATE 的 Bias / SD / RMSE
- **输出**：打印每种设置下的偏差/标准差/均方根误差表格

### 模型文件 (与 application 目录结构一致)

- `simulation/model_dr.py` — Direct 估计器
- `simulation/model_ipw.py` — IPW 估计器
- `simulation/model_se.py` — SE 估计器
- `simulation/model_sn_ips.py` — SN-IPW 估计器
- `simulation/model_switch.py` — Switch 估计器

### 策略实验文件

#### `simulation/SE2_SE1.py`
- **用途**：r₀ = 1 条件下的策略改进实验
- **使用数据**：`data111.csv` (RCT), `data000.csv` (外部)
- **评估模型**：OR1, IPW1, IPW2, SE1, SE2
- **注意**：使用确定性策略 (直接用 π(x) 而非伯努利采样)
- **输出**：
  - `hatR1`: 估计的期望奖励
  - `Policy_error1`: 与最优策略的策略误差
  - `welfare1`: 福利变化量

#### `simulation/policy_improvement_add.py`
- **用途**：SN-IPW 方法的策略改进实验（r₀ < 1 条件下）
- **使用数据**：`data1_r0_2.csv`, `data0_r0_2.csv`
- **评估模型**：SN_IPS1, SN_IPS2, SN_IPS3 及 SE1 作为基线
- **输出**：每种模型的 期望奖励均值/标准差、策略误差、福利变化量

#### `simulation/policy_improvement_add2.py`
- **用途**：Switch 方法的策略改进实验（r₀ < 1 条件下）
- **使用数据**：`data1_r0_2.csv`, `data0_r0_2.csv`
- **评估模型**：SW1, SW2, SW3 及 SE1 作为基线
- **输出**：每种模型的 期望奖励均值/标准差、策略误差、福利变化量

#### `simulation/policy_improvement_add3.py`
- **用途**：ASM4 条件下的 Switch 方法策略改进实验
- **使用数据**：`data1_r0_2_assumption4.csv`, `data0_r0_2.csv`
- **评估模型**：SW1, SW2, SW3 及 SE1 作为基线
- **输出**：每种模型的评估结果

#### `simulation/policy_transfer.py`
- **用途**：策略迁移实验 — 评估学到的策略迁移到外部目标人群的效果
- **使用数据**：`data0_r0_2.csv`, `data1_r0_2.csv`
- **评估模型**：SW0 (Switch 方法的目标数据集版本)
- **输出**：
  - `hatR0`: 在目标数据集上的期望奖励
  - `Policy_error0`: 策略误差
  - `welfare0`: 福利变化量

#### `simulation/app_policy_unified.py`
- **用途**：统一的策略改进命令行运行器
- **命令行参数**：
  - `--suite`: 选择模型套件 (`all`, `original_match`, `or_ipw_se`, `sn_ips`, `switch`)
  - `--trials`: 重复试验次数 (默认50)
  - `--num_epoch`: 训练轮数 (默认1000)
  - `--batch_size`: 批次大小 (默认512)
  - `--seed`: 随机种子 (默认2026)
  - `--data0`, `--data1`: 数据文件路径
- **功能**：支持灵活的模型组合、统一的扰乱参数估计、自动适配不同模型的参数需求
- **输出**：每种模型的三维评估指标 (奖励均值、策略误差、福利变化量)

---

## 三、真实数据应用文件 (Application Files)

### `application/semidata_generate.py`
- **用途**：从 UCI Communities and Crime 数据集进行半合成数据处理
- **处理流程**：
  1. 加载原始 UCI 数据集
  2. 删除缺失值列和无关列
  3. 将 state=34 (California) 标记为 G=1 (RCT组)，其他为 G=0 (外部组)
  4. 标准化特征后用 PCA 降至 5 维
  5. 生成模拟的处理分配 (RCT 中 A ~ Bernoulli(0.5))
  6. 基于 PCA 主成分生成潜在结果 Y(0) 和 Y(1)
- **输出**：`app_data/crime1_PC_less.csv`, `app_data/crime0_PC_less.csv`

### `application/app_policy_improvement.py`
- **用途**：真实数据集上的策略改进实验（OR/IPW/SE 方法）
- **使用数据**：`crime1_PC_less.csv` (RCT), `crime0_PC_less.csv` (外部)
- **评估模型**：OR1, IPW1, IPW2, IPW3, SE1, SE2, SE3, SE4
- **输出**：八种模型组合的三维评估结果

### `application/app_policy_improvement_add.py`
- **用途**：SN-IPW 方法在真实数据集上的策略改进
- **评估模型**：SN_IPS1, SN_IPS2, SN_IPS3, SE1
- **输出**：四种模型组合的评估结果

### `application/app_policy_improvement_add2.py`
- **用途**：Switch 方法在真实数据集上的策略改进
- **评估模型**：SW1, SW2, SW3, SE1
- **输出**：四种模型组合的评估结果

### `application/app_policy_transfer.py`
- **用途**：真实数据集上的策略迁移实验
- **评估模型**：SW0 (Switch 方法目标数据集版)
- **输出**：在目标数据集上的评估结果

### `application/app_SE2_SE1.py`
- **用途**：r₀=1 条件下的真实数据集策略改进实验
- **使用数据**：`crime1_PC1.csv`, `crime0_PC0.csv` (不同的变量版本)
- **评估模型**：OR1, IPW1, IPW2, SE1, SE2
- **输出**：五种模型的评估结果

### `application/app_policy_unified.py`
- **用途**：应用数据集的统一策略改进命令行运行器
- **命令行参数**：与 `simulation/app_policy_unified.py` 类似
- **特殊功能**：包含完整的扰乱参数估计流程（含 h(·) 函数拟合和 r₀c 计算）
- **输出**：所选模型套件的完整评估结果

---

## 四、敏感性分析文件 (Sensitivity Analysis Files)

### `sensitive analysis/X_data_generate.py`
- **用途**：生成不同协变量偏移程度的数据集
- **机制**：通过改变外部数据集的均值 μ₀ 来控制协变量偏移程度
- **输出**：`data0_X_0.csv` ~ `data0_X_6.csv` (不同偏移程度的外部数据集)

### `sensitive analysis/shift_OS.py`
- **用途**：研究协变量偏移度对外部数据集 (目标人群) 策略迁移效果的影响
- **实验变量**：shift = 0, 1, 2, 3, 4, 5, 6 (Chebyshev 距离)
- **评估模型**：OR0, IPW0, SE0 (目标数据集版本)
- **输出**：各偏移程度下的奖励估计值和策略误差

### `sensitive analysis/shift_RCT.py`
- **用途**：研究协变量偏移度对源数据集 (RCT人群) 策略改进效果的影响
- **实验变量**：shift = 0, 1
- **评估模型**：SE1, SE2, SE3
- **输出**：各偏移程度下的策略改进效果

### `sensitive analysis/r_0_RCT.py`
- **用途**：研究方差比 r₀ 对策略改进效果的影响
- **实验变量**：r₀ = 1/16, 1/4, 1/13, 1/2, 1/23, 1/56, 1
- **评估模型**：SE1, SE2, SE3
- **输出**：不同 r₀ 值下的奖励估计、策略误差和福利变化

### `sensitive analysis/plot_r0.py`
- **用途**：绘制 r₀ 敏感性分析的图表
- **生成图表**：
  - `plot1.pdf`: 不同 r₀ 下的奖励估计 (R_SE1, R_SE2, R_SE3 vs R_real)
  - `plot2.pdf`: 不同 r₀ 下的策略误差
  - `plot3.pdf`: 不同 r₀ 下的福利变化
- **输出**：`plot1.pdf`, `plot2.pdf`, `plot3.pdf`

### `sensitive analysis/plot_shift.py`
- **用途**：绘制协变量偏移敏感性分析的图表
- **生成图表**：
  - `plot4.pdf`: RCT 源数据集奖励估计 vs 偏移度
  - `plot5.pdf`: RCT 源数据集策略误差 vs 偏移度
  - `plot6.pdf`: RCT 源数据集福利变化 vs 偏移度
  - `plot7.pdf`: 外部目标数据集奖励估计 vs 偏移度
  - `plot8.pdf`: 外部目标数据集策略误差 vs 偏移度
  - `plot9.pdf`: 外部目标数据集福利变化 vs 偏移度
- **输出**：`plot4.pdf` ~ `plot9.pdf`

### `sensitive analysis/plot1.pdf` ~ `plot9.pdf`
- **用途**：敏感性分析的最终可视化图表，用于论文展示
- **内容**：展示了 SE 方法族在不同 r₀ 和协变量偏移度下的性能比较

---

## 五、假设条件说明 (Assumptions)

| 假设 | 数学描述 | 含义 |
|------|----------|------|
| **ASM1** | (Y(1),Y(0)) ⟂ A ∣ X, G=1 | RCT 内部，处理分配与潜在结果条件独立 |
| **ASM2** | G ⟂ X ∣ (μ₀(X), μ₁(X)) 且 E[Y(0)∣X,G=0] = μ₀(X) | 选择机制仅通过回归函数依赖 X，且外部控制均值与 RCT 一致 |
| **ASM3** | Var(Y(0)∣X,G=1) / Var(Y(0)∣X,G=0) = r₀(X) | RCT 和外部数据集的控制组结果具有方差比例关系 |
| **ASM4** | E[Y(0)∣X,G=0] = h(μ₀(X)) | 外部控制组结果的均值是 RCT 控制组均值的函数 h(·) |

---

## 六、评估指标说明

每个实验输出三个核心指标：

| 指标 | 计算方式 | 含义 |
|------|----------|------|
| **hatR (Reward)** | mean(π̂·Y(1) + (1-π̂)·Y(0)) | 估计的策略下的期望结果 |
| **Policy Error** | mean((π* - π̂)²) | 与最优策略的均方误差 (越小越好) |
| **Welfare Change** | sum((Y(1)-Y(0)) · π̂) | 策略带来的总体福利改善 |

---

## 七、运行方式

### 模拟实验
```bash
# 生成模拟数据
python simulation/data_generate.py

# 运行统一策略改进实验
python simulation/app_policy_unified.py --suite all --trials 50

# 运行特定模型套件
python simulation/app_policy_unified.py --suite switch --trials 30

# 敏感分析 - 协变量偏移
python "sensitive analysis/shift_OS.py"
python "sensitive analysis/plot_shift.py"
```

### 真实数据实验
```bash
# 生成半合成数据
python application/semidata_generate.py

# 运行统一策略改进实验
python application/app_policy_unified.py --suite all --trials 50
```

---

## 八、技术栈

- **深度学习框架**：PyTorch
- **传统机器学习**：scikit-learn (LinearRegression, LogisticRegression)
- **数据处理**：NumPy, Pandas
- **可视化**：Matplotlib
- **PCA 降维**：scikit-learn PCA + StandardScaler
