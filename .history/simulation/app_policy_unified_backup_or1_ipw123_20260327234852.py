import argparse
import inspect
import random
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
import torch

from model_dr import Model_policy_OR1
from model_ipw import Model_policy_IPW1, Model_policy_IPW2, Model_policy_IPW3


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
    X = dict_data["X"]
    A = dict_data["A"]
    G = dict_data["G"]
    Y = dict_data["Y"]

    clf0 = LinearRegression()
    clf0.fit(X[rct_index0], Y[rct_index0])

    clf1 = LinearRegression()
    clf1.fit(X[rct_index1], Y[rct_index1])

    mu0_hat = clf0.predict(X)
    mu1_hat = clf1.predict(X)

    clf_e = LogisticRegression(C=1, solver="lbfgs", max_iter=10000)
    clf_e.fit(X[rct_index], A[rct_index])

    clf_s = LogisticRegression(C=1, solver="lbfgs", max_iter=10000)
    clf_s.fit(X, G)

    clf_p = LogisticRegression(C=1, solver="lbfgs", max_iter=10000)
    clf_p.fit(X, A)

    e_hat = np.clip(clf_e.predict_proba(X)[:, 1], 0.1, 0.9)
    s_hat = np.clip(clf_s.predict_proba(X)[:, 1], 0.1, 0.9)
    p_hat = np.clip(clf_p.predict_proba(X)[:, 1], 0.1, 0.9)

    mu10_hat = clf0.predict(X[rct_index0])
    mu00_hat = clf0.predict(X[os_index])
    clf_v1 = LinearRegression()
    clf_v1.fit(X[rct_index0], (Y[rct_index0] - mu10_hat) ** 2)

    clf_v0 = LinearRegression()
    clf_v0.fit(X[os_index], (Y[os_index] - mu00_hat) ** 2)

    r0_hat = clf_v1.predict(X) / clf_v0.predict(X)

    # Advanced parameters commented out for original-style compatibility
    # h_function = LinearRegression()
    # h_function.fit(mu0_hat[os_index].reshape(-1, 1), Y[os_index])
    # alpha_hat = float(h_function.intercept_)
    # beta_hat = float(np.asarray(h_function.coef_).reshape(-1)[0])
    # h_mu0_x = alpha_hat + beta_hat * mu0_hat
    # h_prime_mu0_x = np.full(len(X), beta_hat)

    return {
        "q": q,
        "p_hat": p_hat,
        "s_hat": s_hat,
        "e_hat": e_hat,
        "mu1_hat": mu1_hat,
        "mu0_hat": mu0_hat,
        "r0_hat": r0_hat,
        # "h_mu0_x": h_mu0_x,
        # "h_prime_mu0_x": h_prime_mu0_x,
        # "clf_v1": clf_v1,
        # "clf_v0": clf_v0,
    }


# fit_model_with_adaptor() commented out for original-style compatibility
# Use direct fit() call with fixed parameters instead
# def fit_model_with_adaptor(model_cls, X, A, G, Y, nuisance, num_epoch, batch_size, lr):
#     model_obj = model_cls(input_dim=X.shape[1])
#     fit_sig = inspect.signature(model_obj.fit)
#     base_kwargs = {
#         "x": X,
#         "a": A,
#         "g": G,
#         "y": Y,
#         "q": nuisance["q"],
#         "p": nuisance["p_hat"],
#         "s": nuisance["s_hat"],
#         "e": nuisance["e_hat"],
#         "r0": nuisance["r0_hat"],
#         "mu1": nuisance["mu1_hat"],
#         "mu0": nuisance["mu0_hat"],
#         "N": len(X),
#         "num_epoch": num_epoch,
#         "batch_size": batch_size,
#         "lr": lr,
#     }
#     if "h_mu0_X" in fit_sig.parameters:
#         base_kwargs["h_mu0_X"] = nuisance["h_mu0_x"]
#     if "h_prime_mu0_X" in fit_sig.parameters:
#         base_kwargs["h_prime_mu0_X"] = nuisance["h_prime_mu0_x"]
#     model_obj.fit(**base_kwargs)
#     return model_obj


def run_experiment(dict_data, rct_index0, rct_index1, rct_index, os_index, model_cls, trials, num_epoch, batch_size, lr, q):
    result = np.zeros((trials, 3))

    for i in range(trials):
        print(f"the {i}'th experiment.", i)

        X = dict_data["X"]
        A = dict_data["A"]
        Y = dict_data["Y"]
        G = dict_data["G"]
        y1 = dict_data["Y(1)"][rct_index]
        y0 = dict_data["Y(0)"][rct_index]

        nuisance = estimate_nuisance(dict_data, rct_index0, rct_index1, rct_index, os_index, q)
        
        # Direct fit() call with fixed parameters (original-style)
        model_obj = model_cls(input_dim=dict_data["X"].shape[1])
        model_obj.fit(
            X,
            A,
            G,
            Y,
            q,
            nuisance["p_hat"],
            nuisance["s_hat"],
            nuisance["e_hat"],
            nuisance["r0_hat"],
            nuisance["mu1_hat"],
            nuisance["mu0_hat"],
            len(dict_data["X"]),
            num_epoch=num_epoch,
            batch_size=batch_size,
            lr=lr,
        )

        optimal_pi = np.where(dict_data["Y(1)"][rct_index] - dict_data["Y(0)"][rct_index] > 0, 1, 0)
        tau = y1 - y0

        pi_x_rct = model_obj.predict(dict_data["X"][rct_index])
        pi_x_binary_rct = pi_x_rct  # Use probability directly (original-style), not binomial sampling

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


def get_backup_models():
    return [
        ("OR1", Model_policy_OR1, 0.0001),
        ("IPW1", Model_policy_IPW1, 0.0001),
        ("IPW2", Model_policy_IPW2, 0.0001),
        ("IPW3", Model_policy_IPW3, 0.0001),
    ]


def main():
    parser = argparse.ArgumentParser(description="Unified backup runner: OR1/IPW1/IPW2/IPW3 only")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--num_epoch", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--data0", default=r".\simulation\sim_data\data0_r0_2.csv")
    parser.add_argument("--data1", default=r".\simulation\sim_data\data1_r0_2.csv")
    args = parser.parse_args()

    set_seed(args.seed)
    print("seed:", args.seed)

    print_optimal_reward(args.data1)

    data0, data1, dict_data, rct_index0, rct_index1, rct_index, os_index = build_dataset(args.data0, args.data1)
    q = len(data1) / (len(data1) + len(data0))

    suite_models = get_backup_models()

    all_results = {}
    for name, model_cls, lr in suite_models:
        mean, std = run_experiment(
            dict_data,
            rct_index0,
            rct_index1,
            rct_index,
            os_index,
            model_cls,
            args.trials,
            args.num_epoch,
            args.batch_size,
            lr,
            q,
        )
        all_results[name] = (mean, std)

    for name in all_results:
        mean, std = all_results[name]
        print(f"result1_{name}_mean:", fmt3(mean), f"result1_{name}_std:", fmt3(std))

    print("ok")


if __name__ == "__main__":
    main()
