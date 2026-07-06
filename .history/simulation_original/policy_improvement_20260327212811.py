import argparse
import random
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
import torch
from model_se import Model_policy1, Model_policy2 , Model_policy3 , Model_policy0
from model_dr import Model_policy_OR1, Model_policy_OR0
from model_ipw import Model_policy_IPW1, Model_policy_IPW2 , Model_policy_IPW3 , Model_policy_IPW0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fmt3(value):
    arr = np.asarray(value)
    if arr.ndim == 0:
        return f"{float(arr):.3f}"
    return np.array2string(arr, formatter={"float_kind": lambda x: f"{x:.3f}"})


data11 = pd.read_csv(r".\simulation_original\sim_data\data1_r0_2.csv")

A1 = data11['A'].values
Y0 = data11['Y(0)'].values
Y1 = data11['Y(1)'].values

# 计算 A
A = (Y1 > Y0).astype(int)

# 计算 R_optimal 和均值
R1_optimal = A * Y1 + (1 - A) * Y0
R1_optimal_mean = np.mean(R1_optimal)
print("R1_optimal:", R1_optimal_mean)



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

        q = len(dict_data['Y(1)'][OS_index]) / (len(dict_data['Y(1)'][OS_index]) + len(dict_data['Y(1)'][RCT_index]))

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
        model_our1.fit(X,A, G,Y, q,p_hat, s_hat, e_hat, r0_hat, mu1_hat, mu0_hat,len(dict_data['X']), num_epoch=num_epoch, batch_size=batch_size, lr=lr)

        # (self, x, a, g, y, q,p, s, e, r0, mu1, mu0, N, num_epoch=1000, batch_size=64, lr=0.01, tol=1e-4)

        optimal_pi = np.where(dict_data['Y(1)'][RCT_index]-dict_data['Y(0)'][RCT_index] > 0, 1, 0)
        tau =  Y1 - Y0


        X_RCT = dict_data['X'][RCT_index]
        X_OS = dict_data['X'][OS_index]
        pi_x_RCT = model_our1.predict(X_RCT)
        # pi_x_RCT_IPW1 = model_our1_IPW1.predict(X_RCT)
        pi_x_binary_RCT = pi_x_RCT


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
    parser = argparse.ArgumentParser(description="Original policy improvement with fixed seed")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--num_epoch", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--data0", default=r".\simulation_original\sim_data\data0_r0_2.csv")
    parser.add_argument("--data1", default=r".\simulation_original\sim_data\data1_r0_2.csv")
    args = parser.parse_args()

    set_seed(args.seed)
    print("seed:", args.seed)

    data0 = pd.read_csv(args.data0)
    data1 = pd.read_csv(args.data1)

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


    trials = args.trials
    num_epoch = args.num_epoch
    batch_size = args.batch_size

    result1_OR_mean, result1_OR_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_OR1, trials, num_epoch, batch_size, lr=0.0001)
    result1_IPW1_mean, result1_IPW1_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_IPW1, trials, num_epoch, batch_size, lr=0.0001)
    result1_IPW2_mean, result1_IPW2_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_IPW2, trials, num_epoch, batch_size, lr=0.0001)
    result1_IPW3_mean, result1_IPW3_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy_IPW3, trials, num_epoch, batch_size, lr=0.0001)
    result1_SE1_mean, result1_SE1_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy1, trials, num_epoch, batch_size, lr=0.0001)
    result1_SE2_mean, result1_SE2_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy2, trials, num_epoch, batch_size, lr=0.0001)
    result1_SE3_mean, result1_SE3_std = pred(dict_data, RCT_index0, RCT_index1, RCT_index, OS_index,Model_policy3, trials, num_epoch, batch_size, lr=0.0005)

        print("result1_OR_mean:", fmt3(result1_OR_mean), "result1_OR_std:", fmt3(result1_OR_std), "\n",
            "result1_IPW1_mean:", fmt3(result1_IPW1_mean), "result1_IPW1_std:", fmt3(result1_IPW1_std), "\n",
            "result1_IPW2_mean:", fmt3(result1_IPW2_mean), "result1_IPW2_std:", fmt3(result1_IPW2_std), "\n",
            "result1_SE1_mean:", fmt3(result1_SE1_mean), "result1_SE1_std:", fmt3(result1_SE1_std), "\n",
            "result1_SE2_mean:", fmt3(result1_SE2_mean), "result1_SE2_std:", fmt3(result1_SE2_std), "\n",
            "result1_IPW3_mean:", fmt3(result1_IPW3_mean), "result1_IPW3_std:", fmt3(result1_IPW3_std), "\n",
            "result1_SE3_mean:", fmt3(result1_SE3_mean), "result1_SE3_std:", fmt3(result1_SE3_std),
            sep='')

print("ok")

