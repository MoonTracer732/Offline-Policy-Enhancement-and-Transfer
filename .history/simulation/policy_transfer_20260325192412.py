import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from model_se import Model_policy1, Model_policy2 , Model_policy3 , Model_policy0
from model_dr import Model_policy_OR1, Model_policy_OR0
from model_ipw import Model_policy_IPW1, Model_policy_IPW2 , Model_policy_IPW3 , Model_policy_IPW0
from model_sn_ips import  Model_policy_SN_IPS0
from model_switch import Model_policy_SW0

data00 = pd.read_csv(R".\simulation\sim_data\data0_r0_2.csv")

A0 = data00['A'].values
Y0 = data00['Y(0)'].values
Y1 = data00['Y(1)'].values

# 计算 A
A = (Y1 > Y0).astype(int)

# 计算 R_optimal 和均值
R0_optimal = A * Y1 + (1 - A) * Y0
R0_optimal_mean = np.mean(R0_optimal)
print("R0_optimal:", R0_optimal_mean)

def pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index, model, trials, num_epoch, batch_size, lr):
def pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index, model, trials, num_epoch, batch_size, lr, data0, data1):
    result0 = np.zeros((trials,3))


    for i in range(trials):
        print(f"the {i}'th experiment.",i)

        X = dict_data['X']
        A = dict_data['A']
        Y = dict_data['Y']
        G = dict_data['G']
        Y1_ = dict_data['Y(1)'][OS_index]
        Y0_ = dict_data['Y(0)'][OS_index]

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


        # G=1 Reward under assumption1
        model_our1 = model(input_dim=dict_data['X'].shape[1])
        h_mu0_X = np.zeros(len(dict_data['X']))  # 未在模型中使用的参数
        h_prime_mu0_X = np.zeros(len(dict_data['X']))  # 未在模型中使用的参数
        model_our1.fit(X,A, G,Y, q,p_hat, s_hat, e_hat, r0_hat, mu1_hat, mu0_hat, h_mu0_X, h_prime_mu0_X, len(dict_data['X']), num_epoch=num_epoch, batch_size=batch_size, lr=lr)
        # (self, x, a, g, y, q,p, s, e, r0, mu1, mu0, N, num_epoch=1000, batch_size=64, lr=0.01, tol=1e-4)

        optimal_pi_ = np.where(dict_data['Y(1)'][OS_index] - dict_data['Y(0)'][OS_index] > 0, 1, 0)
        tau_ = Y1_ - Y0_

        # pi_x_binary_ = np.bernoulli(pi_x_)
        # pi_x_binary__ = np.bernoulli(pi_x_)

        X_OS = dict_data['X'][OS_index]
        pi_x_OS = model_our1.predict(X_OS)
        pi_x_binary_OS = np.random.binomial(1, pi_x_OS).reshape(-1, 1)


        hatR0 = np.mean(pi_x_binary_OS * Y1_.reshape(-1, 1) + (1 - pi_x_binary_OS) * Y0_.reshape(-1, 1))
        Policy_error0 = np.mean((optimal_pi_.reshape(-1, 1) - pi_x_binary_OS) ** 2)
        welfare0 = np.sum(tau_.reshape(-1, 1) * pi_x_binary_OS)


        result0[i, 0] = hatR0
        result0[i, 1] = Policy_error0
        result0[i, 2] = welfare0


        result0_mean = np.mean(result0, axis=0)
        result0_std = np.std(result0, axis=0)

    return result0_mean, result0_std


if __name__ == '__main__':
    data0 = pd.read_csv(
        r".\simulation\sim_data\data0_r0_2.csv")
    data1 = pd.read_csv(
        r".\simulation\sim_data\data1_r0_2.csv")

    data = pd.merge(data1, data0, how='outer')
    # data = torch.tensor(data.values)
    data = np.where(np.isnan(data),np.full_like(data, 0),data)

    dict_data = {'G': data[:, 0],
                 'X': data[:, 1:4],
                 'A': data[:, 4],
                 'Y(1)': data[:, 5],
                 'Y(0)': data[:, 6],
                 'Y': data[:, 7]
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
    batch_size = 512

    # result0_OR_mean, result0_OR_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_OR0, trials, num_epoch, batch_size, lr=0.0002)
    # result0_IPW_mean, result0_IPW_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_IPW0, trials, num_epoch, batch_size, lr=0.001)
    # result0_SN_IPS_mean, result0_SN_IPS_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index, Model_policy_SN_IPS0,
    #                                        trials, num_epoch, batch_size, lr=0.001)
    # result0_OR_mean, result0_OR_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_OR0, trials, num_epoch, batch_size, lr=0.0002, data0=data0, data1=data1)
    # result0_IPW_mean, result0_IPW_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_IPW0, trials, num_epoch, batch_size, lr=0.001, data0=data0, data1=data1)
    # result0_SN_IPS_mean, result0_SN_IPS_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index, Model_policy_SN_IPS0,
    #                                        trials, num_epoch, batch_size, lr=0.001, data0=data0, data1=data1)
    result0_SW_mean, result0_SW_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,
                                                   Model_policy_SW0,
                                                   trials, num_epoch, batch_size, lr=0.0002, data0=data0, data1=data1)

    # result0_SE_mean, result0_SE_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy0, trials, num_epoch, batch_size, lr=0.0005, data0=data0, data1=data1)

    print(
        # "result0_OR_mean:", result0_OR_mean, "result0_OR_std:", result0_OR_std, "\n",
        #   "result0_IPW_mean:", result0_IPW_mean, "result0_IPW1_std:", result0_IPW_std, "\n",
        #   "result0_SE_mean:", result0_SE_mean, "result0_SE1_std:", result0_SE_std, "\n",
        #   "result0_SN_IPS_mean:", result0_SN_IPS_mean, "result0_SN_IPS_std:", result0_SN_IPS_std, "\n",
          "result0_SW_mean:", result0_SW_mean, "result0_SW_std:", result0_SW_std, "\n",
          sep='')

print("ok")
