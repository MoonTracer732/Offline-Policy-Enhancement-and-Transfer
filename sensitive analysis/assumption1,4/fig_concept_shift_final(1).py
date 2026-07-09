"""
================================================================================
Concept-shift experiment under Assumptions 1 & 4  (final, self-contained)
================================================================================

Data-generating process
-----------------------
RCT sample (G=1, two arms), external one-sided control sample (G=0, A=0).

    mu0(X) = 6*X1 + 7*X2 + |6*X3|          RCT control mean
    mu1(X) = 12*X1 + |18*X2| + 14*X3       treated mean

    Covariate shift (gamma):  X | G=0  ~  N(mu_X + gamma * v,  Sigma0)
    Concept  shift (delta):   E[Y(0) | X, G=0] = h_delta( mu0(X) ),
                              h_delta(u) = (1 + delta) * u

  * delta = 0  ->  h is the identity  ->  Assumption 3 (equal conditional means)
                   holds, and the external controls are directly transportable.
  * delta > 0  ->  Assumption 3 fails, but Assumption 4 holds by construction.

h_delta is strictly monotone (h' = 1 + delta > 0), so the ASM4 correction term
(Y - h(mu0)) / h'(mu0) is numerically well behaved.  The RCT sample is drawn
before the external sample, hence the oracle reward R1_real does not depend on
delta and appears as a horizontal reference line.

Methods
-------
    SE1 = SE(A1)        experiment-only; never touches the external data
    SE2 = SE(A1, A2)    naive pooling
    SE3 = SE(A1, A3)    naive pooling + variance weighting by r0(X)
    SE4 = SE(A1, A4)    concept-shift corrected  <-- proposed

Metrics (evaluated on the RCT units against the oracle potential outcomes)
-------
    Reward estimator  R1 = E[ pi*Y(1) + (1-pi)*Y(0) ]      (R1_real = oracle)
    Policy error         = E[ (pi* - pi)^2 ]
    Welfare change       = sum( tau(X) * pi(X) ),  tau = Y(1) - Y(0)

Outputs
-------
    <out>_values.csv
    plot_concept_reward.pdf        main text  (y-axis zoomed to --zoom)
    plot_concept_reward_full.pdf   appendix   (full range; SE2 collapse visible)
    plot_concept_error.pdf, plot_concept_welfare.pdf
    (each also written as .png for quick preview)

Usage
-----
    python fig_concept_shift_final.py --trials 50            # paper setting
    python fig_concept_shift_final.py --trials 3 --num_epoch 300   # quick look
================================================================================
"""
import argparse
from collections import defaultdict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression

from model_se import Model_policy1, Model_policy2, Model_policy3, Model_policy4

# ------------------------------------------------------------------ constants
N1, N0 = 3000, 10000
MU_X = np.array([0.0, 0.0, 0.0])
V_SHIFT = np.array([-1.0, -1.0, -1.0])               # covariate-shift direction
SIGMA1 = np.array([[1, .5, .25], [.5, 1, .5], [.25, .5, 1]])
SIGMA0 = np.array([[2, 1, .5], [1, 2, 1], [.5, 1, 2]])

# name -> (class, learning rate, uses the ASM4 correction)
METHODS = {
    "SE1": (Model_policy1, 0.00015, False),
    "SE2": (Model_policy2, 0.0001,  False),
    "SE3": (Model_policy3, 0.0005,  False),
    "SE4": (Model_policy4, 0.0005,  True),
}
ORDER = ["SE1", "SE2", "SE3", "SE4"]

# style matched to plot4.pdf
STYLE = {
    "SE1":  dict(color="magenta",    ls="-.", marker="o", ms=9),
    "SE2":  dict(color="blue",       ls=":",  marker="s", ms=9),
    "SE3":  dict(color="green",      ls="--", marker="^", ms=9),
    "SE4":  dict(color="darkorange", ls="-",  marker="*", ms=14),
    # oracle is a REFERENCE line, not a method: no marker, thick, slightly
    # transparent, so SE4's stars remain legible where the two coincide.
    "real": dict(color="red",        ls="-",  marker="",  lw=3.2, alpha=0.75),
}


# ------------------------------------------------------------------ DGP
def _feats(X):
    a = 5 * X[:, 0] * X[:, 1]
    b = 5 * (X[:, 1] ** 2)
    c = 5 * X[:, 2] / np.maximum(5, a)
    return np.c_[a, b, c]


def _mu0(F):
    return 6 * F[:, 0] + 7 * F[:, 1] + np.abs(6 * F[:, 2])


def _mu1(F):
    return 12 * F[:, 0] + np.abs(18 * F[:, 1]) + 14 * F[:, 2]


def gen_data(gamma, delta, rng):
    # --- RCT (drawn first, so the oracle is invariant to gamma/delta) ---
    Fr = _feats(rng.multivariate_normal(MU_X, SIGMA1, N1))
    eps = rng.normal(0, 1, N1)
    Y1r, Y0r = _mu1(Fr) + eps, _mu0(Fr) + eps
    A = rng.binomial(1, 0.5, N1)
    Yr = np.where(A == 1, Y1r, Y0r)

    # --- external one-sided control ---
    Fe = _feats(rng.multivariate_normal(MU_X + gamma * V_SHIFT, SIGMA0, N0))
    Y0e = (1.0 + delta) * _mu0(Fe) + rng.normal(0, 2, N0)   # concept shift
    Y1e = _mu1(Fe) + rng.normal(0, 1, N0)                    # unobserved

    d = dict(X=np.vstack([Fr, Fe]),
             A=np.r_[A, np.zeros(N0)],
             G=np.r_[np.ones(N1), np.zeros(N0)],
             Y=np.r_[Yr, Y0e])
    d["Y(1)"] = np.r_[Y1r, Y1e]
    d["Y(0)"] = np.r_[Y0r, Y0e]
    idx = dict(rct0=np.where((d["G"] == 1) & (d["A"] == 0))[0],
               rct1=np.where((d["G"] == 1) & (d["A"] == 1))[0],
               rct=np.where(d["G"] == 1)[0],
               os=np.where(d["G"] == 0)[0])
    return d, idx


# ------------------------------------------------------------------ nuisance
def estimate_nuisance(d, idx, q):
    X, A, G, Y = d["X"], d["A"], d["G"], d["Y"]

    clf0 = LinearRegression().fit(X[idx["rct0"]], Y[idx["rct0"]])   # mu0
    clf1 = LinearRegression().fit(X[idx["rct1"]], Y[idx["rct1"]])   # mu1
    mu0_hat, mu1_hat = clf0.predict(X), clf1.predict(X)

    e_hat = np.clip(LogisticRegression(C=1, max_iter=10000)
                    .fit(X[idx["rct"]], A[idx["rct"]]).predict_proba(X)[:, 1], .1, .9)
    s_hat = np.clip(LogisticRegression(C=1, max_iter=10000)
                    .fit(X, G).predict_proba(X)[:, 1], .1, .9)
    p_hat = np.clip(LogisticRegression(C=1, max_iter=10000)
                    .fit(X, A).predict_proba(X)[:, 1], .1, .9)

    # linear h(u) = alpha + beta*u, fitted on the external controls
    hf = LinearRegression().fit(mu0_hat[idx["os"]].reshape(-1, 1), Y[idx["os"]])
    alpha, beta = float(hf.intercept_), float(hf.coef_[0])
    h_mu0 = alpha + beta * mu0_hat
    h_prime = np.full(len(X), beta)

    # variance models -> r0, and the ASM4-corrected ratio r0c = (h')^2 * r0
    v1 = LinearRegression().fit(X[idx["rct0"]],
                                (Y[idx["rct0"]] - clf0.predict(X[idx["rct0"]])) ** 2)
    v0 = LinearRegression().fit(X[idx["os"]], (Y[idx["os"]] - h_mu0[idx["os"]]) ** 2)
    r0 = np.clip(v1.predict(X), 1e-6, None) / np.clip(v0.predict(X), 1e-6, None)

    return dict(q=q, p=p_hat, s=s_hat, e=e_hat, mu0=mu0_hat, mu1=mu1_hat,
                r0=r0, r0c=(beta ** 2) * r0, h_mu0=h_mu0, h_prime=h_prime)


# ------------------------------------------------------------------ fit / eval
def _fit_predict(cls, d, idx, nu, lr, num_epoch, batch_size, use_asm4):
    N = len(d["X"])
    m = cls(input_dim=d["X"].shape[1])
    # NOTE: h_* must be passed as KEYWORDS -- N sits at position 12 in fit().
    m.fit(d["X"], d["A"], d["G"], d["Y"], nu["q"], nu["p"], nu["s"], nu["e"],
          nu["r0c"] if use_asm4 else nu["r0"], nu["mu1"], nu["mu0"], N,
          num_epoch=num_epoch, batch_size=batch_size, lr=lr,
          h_mu0_X=nu["h_mu0"] if use_asm4 else np.zeros(N),
          h_prime_mu0_X=nu["h_prime"] if use_asm4 else np.zeros(N))
    return m.predict(d["X"][idx["rct"]])


def evaluate(gamma, delta, trials, seed0, num_epoch, batch_size):
    acc = {n: [] for n in ORDER}
    reals = []
    for t in range(trials):
        rng = np.random.RandomState(seed0 + 1000 * t)
        torch.manual_seed(seed0 + 1000 * t)
        d, idx = gen_data(gamma, delta, rng)
        nu = estimate_nuisance(d, idx, N1 / (N1 + N0))

        rct = idx["rct"]
        y1, y0 = d["Y(1)"][rct], d["Y(0)"][rct]
        opt = (y1 > y0).astype(int)
        tau = (y1 - y0).reshape(-1, 1)
        reals.append(np.mean(opt * y1 + (1 - opt) * y0))

        for n in ORDER:
            cls, lr, asm4 = METHODS[n]
            pi = _fit_predict(cls, d, idx, nu, lr, num_epoch, batch_size, asm4)
            acc[n].append((
                np.mean(pi * y1.reshape(-1, 1) + (1 - pi) * y0.reshape(-1, 1)),
                np.mean((opt.reshape(-1, 1) - pi) ** 2),
                np.sum(tau * pi),
            ))
    return {n: np.mean(v, axis=0) for n, v in acc.items()}, float(np.mean(reals))


# ------------------------------------------------------------------ plotting
def _apply_style():
    plt.rcParams.update({
        "font.size": 16, "axes.labelsize": 20, "axes.labelweight": "bold",
        "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 13,
        "lines.linewidth": 2.6, "axes.linewidth": 1.4,
    })


def _panel(xs, series, ylabel, fname, prefix, real=None, ylim=None, loc="best"):
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    # reference first -> method curves are drawn on top of it
    if real is not None:
        ax.plot(xs, [real[x] for x in xs], label=f"{prefix}_real", **STYLE["real"])
    for n in ORDER:
        ax.plot(xs, [series[n][x] for x in xs], label=f"{prefix}_{n}", **STYLE[n])
    ax.set_xlabel("Degree of Concept Shift", fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    if ylim:
        ax.set_ylim(*ylim)
    handles, labels = ax.get_legend_handles_labels()
    if real is not None:      # move the reference entry to the end of the legend
        handles, labels = handles[1:] + handles[:1], labels[1:] + labels[:1]
    ax.legend(handles, labels, loc=loc, framealpha=0.85,
              edgecolor="lightgray", handlelength=2.2, borderpad=0.35)
    ax.tick_params(width=1.4, length=5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{fname}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved", fname)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Concept-shift experiment (ASM1 & ASM4)")
    ap.add_argument("--deltas", type=float, nargs="+",
                    default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="covariate shift level, held fixed across the sweep")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--num_epoch", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--zoom", type=float, nargs=2, default=[100.0, 125.0],
                    help="y-limits for the zoomed reward panel")
    ap.add_argument("--out", default="concept_shift")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    R, E, W = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    real = {}
    for dl in args.deltas:
        res, rr = evaluate(args.gamma, dl, args.trials, args.seed,
                           args.num_epoch, args.batch_size)
        real[dl] = rr
        for n in ORDER:
            R[n][dl], E[n][dl], W[n][dl] = res[n]
        print(f"delta={dl:<5} " + "  ".join(f"R_{n}={res[n][0]:7.2f}" for n in ORDER)
              + f"   R_real={rr:.2f}", flush=True)

    csv_path = f"{args.out}_values.csv"
    with open(csv_path, "w") as f:
        f.write("method,delta,reward,policy_error,welfare\n")
        for n in ORDER:
            for dl in args.deltas:
                f.write(f"{n},{dl},{R[n][dl]:.4f},{E[n][dl]:.4f},{W[n][dl]:.2f}\n")
        for dl in args.deltas:
            f.write(f"R_real,{dl},{real[dl]:.4f},,\n")
    print("saved", csv_path)

    _apply_style()
    xs = list(args.deltas)
    # main text: zoomed panel -- SE2 collapses far below and would otherwise
    # squash SE1/SE3/SE4 and the oracle into the top fifth of the axes,
    # hiding the SE3-crosses-SE1 point, which is the key evidence.
    _panel(xs, R, "Reward Estimators", "plot_concept_reward", "R1",
           real=real, ylim=tuple(args.zoom), loc="lower left")
    # appendix: full range, showing the magnitude of the SE2 collapse
    _panel(xs, R, "Reward Estimators", "plot_concept_reward_full", "R1",
           real=real, loc="center left")
    _panel(xs, E, "Policy Errors", "plot_concept_error", "Error", loc="upper left")
    _panel(xs, W, "Welfare Changes", "plot_concept_welfare", "Changes", loc="lower left")


if __name__ == "__main__":
    main()
