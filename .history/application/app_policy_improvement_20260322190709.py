import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from model_se import Model_policy1, Model_policy2 , Model_policy3 , Model_policy0 , Model_policy4
from model_dr import Model_policy_OR1, Model_policy_OR0
from model_ipw import Model_policy_IPW1, Model_policy_IPW2 , Model_policy_IPW3 , Model_policy_IPW0

data11 = pd.read_csv(R".\application\app_data\crime1_PC_less.csv")

A1 = data11['A'].values
Y0 = data11['Y(0)'].values
Y1 = data11['Y(1)'].values

# 计算 A
A = (Y1 > Y0).astype(int)

# 计算 R_optimal 和均值
R1_optimal = A * Y1 + (1 - A) * Y0
R1_optimal_mean = np.mean(R1_optimal)
print("R1_optimal:", R1_optimal_mean)

def fit_h_function(X, Y):
    """
    这个函数拟合一个线性模型 h(x) = β₀ + β₁*x₁ + β₂*x₂ + ... + βp*xp
    X：输入特征，Y：目标变量
    """
    clf_h = LinearRegression()
    clf_h.fit(X, Y)  # 拟合模型
    return clf_h

def compute_derivative_of_h(clf_h):
    """
    计算 h(x) 的导数，即返回线性模型的系数
    clf_h：拟合好的线性回归模型
    """
    # 返回系数 (即导数)
    return clf_h.coef_

def pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index, model, trials, num_epoch, batch_size, lr):
    result1 = np.zeros((trials,3))


    for i in range(trials):
        print(f"the {i}'th experiment.",i)

        X = dict_data['X']
        A = dict_data['A']
        Y = dict_data['Y']
        G = dict_data['G']
        Y1 = dict_data['Y(1)'][RCT_index]
        Y0 = dict_data['Y(0)'][RCT_index]

        clf0 = LinearRegression()
        clf0.fit(dict_data['X'][RCT_index0],dict_data['Y'][RCT_index0])

        clf1 = LinearRegression()
        clf1.fit(dict_data['X'][RCT_index1],dict_data['Y'][RCT_index1])


        # 拟合e(x)

        clf_e = LogisticRegression(C=1,solver='lbfgs',max_iter=10000)
        clf_e.fit(dict_data['X'][RCT_index],dict_data['A'][RCT_index])


        # 拟合s(x)
        clf_s = LogisticRegression(C=1,solver='lbfgs',max_iter=10000)
        clf_s.fit(dict_data['X'], dict_data['G'])

        # 拟合P(A=1|X)
        clf_p = LogisticRegression(C=1,solver='lbfgs',max_iter=10000)
        clf_p.fit(dict_data['X'], dict_data['A'])

        # prediction

        mu1_hat = clf1.predict(dict_data['X'])
        mu0_hat = clf0.predict(dict_data['X'])


        e_hat = clf_e.predict_proba(dict_data['X'])[:, 1]
        e_hat = np.clip(e_hat, 0.1, 0.9)
        s_hat = clf_s.predict_proba(dict_data['X'])[:, 1]
        s_hat = np.clip(s_hat, 0.1, 0.9)
        p_hat = clf_p.predict_proba(dict_data['X'])[:, 1]
        p_hat = np.clip(p_hat, 0.1, 0.9)

        q = len(data1) / (len(data1) + len(data0))

        # 拟合r0(X)
        mu10_hat = clf0.predict(dict_data['X'][RCT_index0])
        mu00_hat = clf0.predict(dict_data['X'][OS_index])

        clf_v1 = LinearRegression()
        clf_v1.fit(dict_data['X'][RCT_index0], (dict_data['Y'][RCT_index0] - mu10_hat) ** 2)

        clf_v0 = LinearRegression()
        clf_v0.fit(dict_data['X'][OS_index], (dict_data['Y'][OS_index] - mu00_hat) ** 2)
        r0_hat = (clf_v1.predict(dict_data['X']))/(clf_v0.predict(dict_data['X']))
        ############# 修改加入 h(x)函数估计部分
        # 1. 从实验数据集中估计 Y(0) 的期望值
        clf0 = LinearRegression()
        clf0.fit(dict_data['X'][RCT_index], dict_data['Y'][RCT_index])  # 拟合实验数据中的 Y(0)

        # 2. 使用 h(x) 对外部数据集进行预测
        # 假设 h(x) 是线性关系
        h_function = LinearRegression()
        h_function.fit(clf0.predict(dict_data['X'][OS_index]).reshape(-1, 1), dict_data['Y(0)'][OS_index])  # 线性拟合

        # 3. 在外部数据集上预测 Y(0)
        predicted_Y0_OS = h_function.predict(clf0.predict(dict_data['X'][OS_index]).reshape(-1, 1))

        # 4. 计算 h(μ0(X)) 和 h'(μ0(X))
        # 这里需要对全样本计算，确保与训练时按 selected_idx 取 batch 的长度一致。
        h_mu0_X = h_function.predict(clf0.predict(dict_data['X']).reshape(-1, 1))
        h_prime_mu0_X = float(np.squeeze(h_function.coef_))
        if model==Model_policy4:
            r0_hat = h_prime_mu0_X ** 2 *(clf_v1.predict(dict_data['X']))/(clf_v0.predict(dict_data['X']))
        #####

        # G=1 Reward under assumption1
        model_our1 = model(input_dim=dict_data['X'].shape[1])
        model_our1.fit(X,A, G,Y, q,p_hat, s_hat, e_hat, r0_hat, mu1_hat, mu0_hat,h_mu0_X,h_prime_mu0_X,len(dict_data['X']), num_epoch=num_epoch, batch_size=batch_size, lr=lr)

        # (self, x, a, g, y, q,p, s, e, r0, mu1, mu0, N, num_epoch=1000, batch_size=64, lr=0.01, tol=1e-4)

        optimal_pi = np.where(dict_data['Y(1)'][RCT_index]-dict_data['Y(0)'][RCT_index] > 0, 1, 0)
        tau =  Y1 - Y0


        X_RCT = dict_data['X'][RCT_index]
        X_OS = dict_data['X'][OS_index]
        pi_x_RCT = model_our1.predict(X_RCT)

        pi_x_binary_RCT = np.random.binomial(1, pi_x_RCT).reshape(-1, 1)

        hatR1 = np.mean(pi_x_binary_RCT * Y1.reshape(-1,1) + (1 - pi_x_binary_RCT) * Y0.reshape(-1,1))
        Policy_error1 = np.mean((optimal_pi.reshape(-1,1) - pi_x_binary_RCT) ** 2)
        welfare1 = np.sum(tau.reshape(-1,1) * pi_x_binary_RCT)


        result1[i,0] = hatR1
        result1[i,1] = Policy_error1
        result1[i,2] = welfare1


        result1_mean = np.mean(result1,axis=0)
        result1_std = np.std(result1, axis=0)

    return result1_mean, result1_std


if __name__ == '__main__':
    data0 = pd.read_csv(
        r".\application\app_data\crime0_PC_less.csv")
    data1 = pd.read_csv(
        r".\application\app_data\crime1_PC_less.csv")

    data = pd.merge(data1, data0, how='outer')
    # data = torch.tensor(data.values)
    data = np.where(np.isnan(data),np.full_like(data, 0),data)

    dict_data = {'G': data[:, 0],
                 'X': data[:, 1:102],
                 'A': data[:, 107],
                 'Y(1)': data[:, 108],
                 'Y(0)': data[:, 109],
                 'Y': data[:, 110]
                 }

    RCT_index0 = []
    RCT_index1 = []
    for i in range(len(dict_data['G'])):
        if dict_data['G'][i] == 1 and dict_data['A'][i] == 0:
            RCT_index0.append(i)
        if dict_data['G'][i] == 1 and dict_data['A'][i] == 1:
            RCT_index1.append(i)

    RCT_index = []
    for i in range(len(dict_data['G'])):
        if dict_data['G'][i] == 1:
            RCT_index.append(i)

    OS_index = []
    for i in range(len(dict_data['G'])):
        if dict_data['G'][i] == 0:
            OS_index.append(i)


    trials = 50
    num_epoch = 1000
    batch_size = 256


    result1_OR_mean, result1_OR_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_OR1, trials, num_epoch, batch_size,lr=0.00012)
    result1_IPW1_mean, result1_IPW1_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_IPW1, trials, num_epoch, batch_size, lr=0.00012)
    result1_IPW2_mean, result1_IPW2_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_IPW2, trials, num_epoch, batch_size, lr=0.00012)
    result1_IPW3_mean, result1_IPW3_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_IPW3, trials, num_epoch, batch_size, lr=0.00012)
    result1_SE1_mean, result1_SE1_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy1, trials, num_epoch, batch_size, lr=0.00012)
    result1_SE2_mean, result1_SE2_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy2, trials, num_epoch, batch_size, lr=0.00012)
    result1_SE3_mean, result1_SE3_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy3, trials, num_epoch, batch_size, lr=0.0002)
    result1_SE4_mean, result1_SE4_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy4, trials, num_epoch, batch_size, lr=0.0002)

    print(
        "result1_OR_mean:", result1_OR_mean, "result1_OR_std:", result1_OR_std, "\n",
          "result1_IPW1_mean:", result1_IPW1_mean, "result1_IPW1_std:", result1_IPW1_std, "\n",
          "result1_IPW2_mean:", result1_IPW2_mean, "result1_IPW2_std:", result1_IPW2_std, "\n",
          "result1_SE1_mean:", result1_SE1_mean, "result1_SE1_std:", result1_SE1_std, "\n",
          "result1_SE2_mean:", result1_SE2_mean, "result1_SE2_std:", result1_SE2_std, "\n",
          "result1_IPW3_mean:", result1_IPW3_mean, "result1_IPW3_std:", result1_IPW3_std, "\n",
          "result1_SE3_mean:", result1_SE3_mean, "result1_SE3_std:", result1_SE3_std, "\n",
          "result1_SE4_mean:", result1_SE4_mean, "result1_SE4_std:", result1_SE4_std,
          sep='')

print("ok")

