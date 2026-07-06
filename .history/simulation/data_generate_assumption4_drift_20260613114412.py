import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# =============================================================
# Assumption 4 (mean drift) data generator
#   RCT (G=1) control mean :  mu0(X) = 6*X1 + 7*X2 + |6*X3|
#   External (G=0) control :  E[Y(0)|X,G=0] = h(mu0(X)) = ALPHA + BETA * mu0(X)
# h is the identity (ALPHA=0, BETA=1) only under Assumption 2.
# Setting ALPHA != 0 and/or BETA != 1 makes the external control mean
# genuinely "drift" away from the RCT control mean -> this is ASM4.
# =============================================================

# ---- drift knobs (the whole point of this file) ----
ALPHA = 3.0     # additive shift of the external control mean
BETA  = 1.4     # multiplicative drift; equals h'(.) used in r0c = BETA**2 * r0

np.random.seed(7)


# ---- shared structural mean functions (same form in both samples) ----
def features(X):
    X1 = 5 * X[:, 0] * X[:, 1]
    X2 = 5 * (X[:, 1] ** 2)
    X3 = 5 * X[:, 2] / np.maximum(5, X1)
    return X1, X2, X3


def mu0_fn(X1, X2, X3):          # E[Y(0) | X, G=1]  (RCT control mean)
    return 6 * X1 + 7 * X2 + np.abs(6 * X3)


def mu1_fn(X1, X2, X3):          # E[Y(1) | X]
    return 12 * X1 + np.abs(18 * X2) + 14 * X3


# ============================ RCT (G=1) ============================
n1 = 3000
sigma1 = np.array([
    [1,   1/2, 1/4],
    [1/2, 1,   1/2],
    [1/4, 1/2, 1],
])
mu1 = np.array([-0.1, -0.1, -0.1])

X = np.random.multivariate_normal(mu1, sigma1, n1)
A1 = np.random.binomial(1, 0.5, size=n1)
eps1 = np.random.normal(0, 1, size=n1)

X1, X2, X3 = features(X)
Y0 = mu0_fn(X1, X2, X3) + eps1
Y1 = mu1_fn(X1, X2, X3) + eps1
Y = np.where(A1 == 1, Y1, Y0)

data1 = pd.DataFrame({
    'G': 1, 'X1': X1, 'X2': X2, 'X3': X3,
    'A': A1, 'Y(1)': Y1, 'Y(0)': Y0, 'Y': Y,
})


# ===================== External one-sided (G=0) =====================
# only control is observed (A=0), so the drift lives entirely on Y(0).
n0 = 10000
sigma0 = np.array([
    [2,   1,   1/2],
    [1,   2,   1],
    [1/2, 1,   2],
])
mu0 = np.array([0, 0, 0])

X_ = np.random.multivariate_normal(mu0, sigma0, n0)
eps0 = np.random.normal(0, 1, size=n0)       # for the (unobserved) treated arm
eps0_ = np.random.normal(0, 2, size=n0)      # larger control noise -> feeds r0 (ASM3)

X1_, X2_, X3_ = features(X_)
base0 = mu0_fn(X1_, X2_, X3_)                 # the RCT-control mean evaluated at external X

# >>> the drift <<<  E[Y(0)|X,G=0] = h(mu0(X)) = ALPHA + BETA*mu0(X)
Y0_ = ALPHA + BETA * base0 + eps0_
Y1_ = mu1_fn(X1_, X2_, X3_) + eps0            # stored but unobserved (G=0 is control-only)

data0 = pd.DataFrame({
    'G': 0, 'X1': X1_, 'X2': X2_, 'X3': X3_,
    'A': 0, 'Y(1)': Y1_, 'Y(0)': Y0_, 'Y': Y0_,
})


# ===================== sanity check: can h be recovered? =====================
# mimics estimate_nuisance: fit mu0_hat on RCT control, regress external Y on it.
rct0 = (A1 == 0)
clf0 = LinearRegression().fit(np.c_[X1, X2, X3][rct0], Y[rct0])
mu0_hat_ext = clf0.predict(np.c_[X1_, X2_, X3_])
h = LinearRegression().fit(mu0_hat_ext.reshape(-1, 1), Y0_)
print(f"true   (alpha, beta) = ({ALPHA}, {BETA})")
print(f"recov  alpha = {float(h.intercept_):.3f}  beta = {float(h.coef_[0]):.3f}")
# NOTE: beta (= h') recovers cleanly; the intercept absorbs the linear-nuisance
# approximation error of |6*X3|. If you want a clean intercept too, drop the abs()
# terms in mu0_fn/mu1_fn so the linear nuisance is well-specified.

# ============================== save ==============================
out_dir = os.path.join(".", "simulation", "sim_data")
os.makedirs(out_dir, exist_ok=True)
data1.to_csv(os.path.join(out_dir, "data1_r0_2_assumption4.csv"), index=False)
data0.to_csv(os.path.join(out_dir, "data0_r0_2_assumption4.csv"), index=False)
print("ok")
