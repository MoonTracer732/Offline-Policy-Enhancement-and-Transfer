import inspect
import random

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression

from model_dr import Model_policy_OR1
from model_ipw import Model_policy_IPW1, Model_policy_IPW2, Model_policy_IPW3, Model_policy_IPW4
from model_se import Model_policy1, Model_policy2, Model_policy3, Model_policy4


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


def build_dataset(data0_path, data1_path):
    data0 = pd.read_csv(data0_path)
    data1 = pd.read_csv(data1_path)
    data = pd.merge(data1, data0, how="outer")
    data = np.where(np.isnan(data), np.full_like(data, 0), data)

    dict_data = {
        "G": data[:, 0],
        "X": data[:, 1:4],
        "A": data[:, 4],
        "Y(1)": data[:, 5],
        "Y(0)": data[:, 6],
        "Y": data[:, 7],
    }

    rct_index0 = [i for i in range(len(dict_data["G"])) if dict_data["G"][i] == 1 and dict_data["A"][i] == 0]
    rct_index1 = [i for i in range(len(dict_data["G"])) if dict_data["G"][i] == 1 and dict_data["A"][i] == 1]
    rct_index = [i for i in range(len(dict_data["G"])) if dict_data["G"][i] == 1]
    os_index = [i for i in range(len(dict_data["G"])) if dict_data["G"][i] == 0]

    return data0, data1, dict_data, rct_index0, rct_index1, rct_index, os_index


def estimate_nuisance(dict_data, rct_index0, rct_index1, rct_index, os_index, q):
    x = dict_data["X"]
    a = dict_data["A"]
    g = dict_data["G"]
    y = dict_data["Y"]

    clf0 = LinearRegression()
    clf0.fit(x[rct_index0], y[rct_index0])

    clf1 = LinearRegression()
    clf1.fit(x[rct_index1], y[rct_index1])

    mu0_hat = clf0.predict(x)
    mu1_hat = clf1.predict(x)

    clf_e = LogisticRegression(C=1, solver="lbfgs", max_iter=10000)
    clf_e.fit(x[rct_index], a[rct_index])

    clf_s = LogisticRegression(C=1, solver="lbfgs", max_iter=10000)
    clf_s.fit(x, g)

    clf_p = LogisticRegression(C=1, solver="lbfgs", max_iter=10000)
    clf_p.fit(x, a)

    e_hat = np.clip(clf_e.predict_proba(x)[:, 1], 0.1, 0.9)
    s_hat = np.clip(clf_s.predict_proba(x)[:, 1], 0.1, 0.9)
    p_hat = np.clip(clf_p.predict_proba(x)[:, 1], 0.1, 0.9)

    h_function = LinearRegression()
    h_function.fit(mu0_hat[os_index].reshape(-1, 1), y[os_index])

    alpha_hat = float(h_function.intercept_)
    beta_hat = float(np.asarray(h_function.coef_).reshape(-1)[0])

    h_mu0_x = alpha_hat + beta_hat * mu0_hat
    h_prime_mu0_x = np.full(len(x), beta_hat)

    mu0_hat_rct0 = clf0.predict(x[rct_index0])
    clf_v1 = LinearRegression()
    clf_v1.fit(x[rct_index0], (y[rct_index0] - mu0_hat_rct0) ** 2)

    h_mu0_hat_os = h_mu0_x[os_index]
    clf_v0 = LinearRegression()
    clf_v0.fit(x[os_index], (y[os_index] - h_mu0_hat_os) ** 2)

    var_rct0_hat = np.clip(clf_v1.predict(x), 1e-6, None)
    var_os0_hat = np.clip(clf_v0.predict(x), 1e-6, None)

    r0_hat = var_rct0_hat / var_os0_hat
    r0c_hat = (beta_hat ** 2) * r0_hat

    beta_safe = beta_hat if abs(beta_hat) >= 1e-8 else (1e-8 if beta_hat >= 0 else -1e-8)
    tilde_y0_h = (y - alpha_hat) / beta_safe

    return {
        "q": q,
        "p_hat": p_hat,
        "s_hat": s_hat,
        "e_hat": e_hat,
        "mu1_hat": mu1_hat,
        "mu0_hat": mu0_hat,
        "h_mu0_x": h_mu0_x,
        "h_prime_mu0_x": h_prime_mu0_x,
        "h_alpha_hat": alpha_hat,
        "h_beta_hat": beta_hat,
        "tilde_y0_h": tilde_y0_h,
        "r0_hat": r0_hat,
        "r0c_hat": r0c_hat,
        "clf0": clf0,
        "clf1": clf1,
        "clf_v1": clf_v1,
        "clf_v0": clf_v0,
        "h_function": h_function,
    }


def fit_model_with_adaptor(model_cls, x, a, g, y, nuisance, num_epoch, batch_size, lr):
    model_obj = model_cls(input_dim=x.shape[1])
    fit_sig = inspect.signature(model_obj.fit)

    base_kwargs = {
        "x": x,
        "a": a,
        "g": g,
        "y": y,
        "q": nuisance["q"],
        "p": nuisance["p_hat"],
        "s": nuisance["s_hat"],
        "e": nuisance["e_hat"],
        "r0": nuisance["r0_hat"],
        "mu1": nuisance["mu1_hat"],
        "mu0": nuisance["mu0_hat"],
        "N": len(x),
        "num_epoch": num_epoch,
        "batch_size": batch_size,
        "lr": lr,
    }

    if "h_mu0_X" in fit_sig.parameters:
        base_kwargs["h_mu0_X"] = nuisance["h_mu0_x"]
    if "h_prime_mu0_X" in fit_sig.parameters:
        base_kwargs["h_prime_mu0_X"] = nuisance["h_prime_mu0_x"]

    model_obj.fit(**base_kwargs)
    return model_obj


def run_experiment(dict_data, rct_index0, rct_index1, rct_index, os_index, model_cls, trials, num_epoch, batch_size, lr, q):
    result = np.zeros((trials, 3))

    for i in range(trials):
        print(f"the {i}'th experiment.", i)

        x = dict_data["X"]
        a = dict_data["A"]
        y = dict_data["Y"]
        g = dict_data["G"]
        y1 = dict_data["Y(1)"][rct_index]
        y0 = dict_data["Y(0)"][rct_index]

        nuisance = estimate_nuisance(dict_data, rct_index0, rct_index1, rct_index, os_index, q)

        if model_cls is Model_policy4:
            nuisance["r0_hat"] = nuisance["r0c_hat"]

        model_obj = fit_model_with_adaptor(model_cls, x, a, g, y, nuisance, num_epoch, batch_size, lr)

        optimal_pi = np.where(dict_data["Y(1)"][rct_index] - dict_data["Y(0)"][rct_index] > 0, 1, 0)
        tau = y1 - y0

        pi_x_rct = model_obj.predict(dict_data["X"][rct_index])
        pi_x_binary_rct = np.random.binomial(1, pi_x_rct).reshape(-1, 1)

        hat_r1 = np.mean(pi_x_binary_rct * y1.reshape(-1, 1) + (1 - pi_x_binary_rct) * y0.reshape(-1, 1))
        policy_error1 = np.mean((optimal_pi.reshape(-1, 1) - pi_x_binary_rct) ** 2)
        welfare1 = np.sum(tau.reshape(-1, 1) * pi_x_binary_rct)

        result[i, 0] = hat_r1
        result[i, 1] = policy_error1
        result[i, 2] = welfare1

    return np.mean(result, axis=0), np.std(result, axis=0)


def print_optimal_reward(data1_path):
    data11 = pd.read_csv(data1_path)
    a_opt = (data11["Y(1)"].values > data11["Y(0)"].values).astype(int)
    r1_optimal = a_opt * data11["Y(1)"].values + (1 - a_opt) * data11["Y(0)"].values
    print("R1_optimal:", fmt3(np.mean(r1_optimal)))


if __name__ == "__main__":
    data0_path = r".\simulation\sim_data\data0_r0_2.csv"
    data1_path = r".\simulation\sim_data\data1_r0_2.csv"

    trials = 50
    num_epoch = 1000
    batch_size = 512
    seed = 2026

    set_seed(seed)
    print("seed:", seed)
    print_optimal_reward(data1_path)

    data0, data1, dict_data, rct_index0, rct_index1, rct_index, os_index = build_dataset(data0_path, data1_path)
    q = len(data1) / (len(data1) + len(data0))

    suite_models = [
        ("OR1", Model_policy_OR1, 0.0001),
        ("IPW1", Model_policy_IPW1, 0.0001),
        ("IPW2", Model_policy_IPW2, 0.0001),
        ("IPW3", Model_policy_IPW3, 0.0001),
        ("IPW4", Model_policy_IPW4, 0.0001),
        ("SE1", Model_policy1, 0.0001),
        ("SE2", Model_policy2, 0.0001),
        ("SE3", Model_policy3, 0.0005),
        ("SE4", Model_policy4, 0.0005),
    ]

    all_results = {}
    for name, model_cls, lr in suite_models:
        mean, std = run_experiment(
            dict_data,
            rct_index0,
            rct_index1,
            rct_index,
            os_index,
            model_cls,
            trials,
            num_epoch,
            batch_size,
            lr,
            q,
        )
        all_results[name] = (mean, std)

    for name in all_results:
        mean, std = all_results[name]
        print(f"result1_{name}_mean:", fmt3(mean), f"result1_{name}_std:", fmt3(std))

    print("ok")
