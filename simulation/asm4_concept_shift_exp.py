import numpy as np
from numpy.polynomial import polynomial as P
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# ============================================================
# ASM4 concept-shift experiment (estimand level: ATE bias/SD/MSE)
#   RCT control mean   : mu0(X) = f0(X) = 1 + X1 + 0.5 X2^2 + sin(X3)
#   RCT treated mean   : mu1(X) = f0(X) + (1 + 0.5 X1)   -> ATE = 1
#   External control   : E[Y|X,G=0] = h(mu0(X))          (concept shift)
# Methods (differ only in how external controls are used for mu0):
#   RCT-only      : ignore external data
#   Naive         : pool external as-is  (assumes h = identity)
#   ASM4 (oracle) : pseudo-outcome correction with TRUE h, h'
#   ASM4 (est.)   : pseudo-outcome correction with ESTIMATED h, h' (flexible poly; swap NN here)
# ============================================================

rng_master = np.random.RandomState(2026)
p = 3
n1, n0 = 2000, 8000
ATE_TRUE = 1.0
B = 200
POLY = PolynomialFeatures(degree=2, include_bias=False)   # mu0/mu1 learner (shared by all methods)

def f0(X): return 1 + X[:,0] + 0.5*X[:,1]**2 + np.sin(X[:,2])
def f1(X): return f0(X) + (1 + 0.5*X[:,0])

# true h and h' for each setting
def make_h(setting, c):
    if setting=="identity": return (lambda u:u),        (lambda u:np.ones_like(u))
    if setting=="location": return (lambda u:u+c),      (lambda u:np.ones_like(u))
    if setting=="scale":    return (lambda u:(1+c)*u),  (lambda u:(1+c)*np.ones_like(u))
    if setting=="nonlinear":return (lambda u:u+c*u**2), (lambda u:1+2*c*u)

def fit_reg(X,y):
    return LinearRegression().fit(POLY.fit_transform(X), y)
def pred(reg,X):
    return reg.predict(POLY.transform(X))

def safe_hprime(v):                # keep away from 0, preserve sign
    s=np.sign(v); s[s==0]=1.0
    return s*np.maximum(np.abs(v),1e-3)

def one_rep(setting,c,seed):
    rng=np.random.RandomState(seed)
    h,hp=make_h(setting,c)
    # ----- RCT (same X dist for both groups: isolate concept shift) -----
    Xr=rng.normal(0,1,(n1,p)); A=rng.binomial(1,0.5,n1)
    Yr=np.where(A==1,f1(Xr),f0(Xr))+rng.normal(0,1,n1)
    Xc,Yc=Xr[A==0],Yr[A==0]; Xt,Yt=Xr[A==1],Yr[A==1]
    # ----- external one-sided control (drifted) -----
    Xe=rng.normal(0,1,(n0,p))
    Ye=h(f0(Xe))+rng.normal(0,1,n0)

    mu1=fit_reg(Xt,Yt)                       # treated mean, same for all methods
    mu0_anchor=fit_reg(Xc,Yc)                # RCT-only mu0, also the anchor for corrections

    def ate_from_mu0(mu0_reg):
        return np.mean(pred(mu1,Xr)-pred(mu0_reg,Xr))

    out={}
    # (1) RCT-only
    out["RCT_only"]=ate_from_mu0(mu0_anchor)
    # (2) Naive pool (external as-is)
    out["Naive"]=ate_from_mu0(fit_reg(np.vstack([Xc,Xe]),np.r_[Yc,Ye]))
    # (3) ASM4 oracle: pseudo-outcome with TRUE h,h'
    a=pred(mu0_anchor,Xe)
    ytil_o=a+(Ye-h(a))/safe_hprime(hp(a))
    out["ASM4_oracle"]=ate_from_mu0(fit_reg(np.vstack([Xc,Xe]),np.r_[Yc,ytil_o]))
    # (4) ASM4 estimated: fit flexible h_hat on (anchor, Ye), analytic derivative
    coef=P.polyfit(a,Ye,deg=3)               # h_hat(u)=sum coef_k u^k
    hh =lambda u:P.polyval(u,coef)
    hhp=lambda u:P.polyval(u,P.polyder(coef))
    ytil_e=a+(Ye-hh(a))/safe_hprime(hhp(a))
    out["ASM4_est"]=ate_from_mu0(fit_reg(np.vstack([Xc,Xe]),np.r_[Yc,ytil_e]))
    return out

methods=["RCT_only","Naive","ASM4_oracle","ASM4_est"]
settings=[("identity",[0.0]),("location",[0.25,0.5,1.0]),
          ("scale",[0.25,0.5,1.0]),("nonlinear",[0.25,0.5,1.0])]

print(f"ATE_true={ATE_TRUE}, B={B} reps\n")
print(f"{'setting':>10}{'c':>6} | "+ "".join(f"{m:>22}" for m in methods))
print(f"{'':>10}{'':>6} | "+ "".join(f"{'bias / sd / rmse':>22}" for _ in methods))
print("-"*(18+22*len(methods)))
for setting,cs in settings:
    for c in cs:
        ests={m:[] for m in methods}
        for b in range(B):
            r=one_rep(setting,c,1000*hash((setting,c))%99999 + b)
            for m in methods: ests[m].append(r[m])
        row=f"{setting:>10}{c:>6} | "
        for m in methods:
            e=np.array(ests[m]); bias=e.mean()-ATE_TRUE; sd=e.std(); rmse=np.sqrt(np.mean((e-ATE_TRUE)**2))
            row+=f"{bias:>6.3f}/{sd:>5.3f}/{rmse:>5.3f}   "
        print(row)
