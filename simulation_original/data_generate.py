import numpy as np
import pandas as pd
# 生成实验RCT数据
np.random.seed(7)
n1 = 3000
# mu1 = np.random.randint(10,21,3)
# mu1 = np.array([10, 3, 7])
sigma1 = np.array([
    [1,1/2,1/4],
    [1/2,1,1/2],
    [1/4,1/2,1],
    ])


mu1 = np.array([-0.1, -0.1, -0.1])
# sigma1 = np.array([
#      [2,0,0],
#      [0,2,0],
#      [0,0,2],
#      ])

X = np.random.multivariate_normal(mu1,sigma1,n1)
A1 = np.random.binomial(1, 0.5, size=n1)
epsilon1 = np.random.normal(0,1, size = n1)
# X1, X2, X3 = X[:, 0], X[:, 1], X[:, 2]
# Y0 = np.exp(0.5 * X1) + np.sin(X2) - 0.3 * X3**2  + epsilon1
# Y1 = Y0 + 10 * np.cos(X1 * X2) + epsilon1


X1 = 5*X[:, 0]*X[:, 1]
X2 = 5*(X[:,1]**2)
X3 = 5*X[:,2]/(np.maximum(5,X1))
Y1 = 12*X1 + abs(18*X2) + 14*X3 + epsilon1
Y0 = 6*X1 + 7*X2 + abs(6*X3) + epsilon1


Y = np.where(A1 == 1,Y1,Y0)
data1 = {
    'G': 1,
    'X1': X1,
    'X2': X2,
    'X3': X3,
    'A': A1,
    'Y(1)': Y1,
    'Y(0)': Y0,
    'Y': Y
}

data1 = pd.DataFrame(data1)



# 生成外部单边数据
# np.random.seed(49)
n0 = 10000
# mu0 = np.array([9, 4, 6])
sigma0 = np.array([
    [2,1,1/2],
    [1,2,1],
    [1/2,1,2],
    ])
mu0 = np.array([0, 0, 0])
# sigma0 = np.array([
#      [4,0,0],
#      [0,4,0],
#      [0,0,4],
#      ])

X_ = np.random.multivariate_normal(mu0,sigma0,n0)
# A0 = np.random.binomial(1, 0.5, size=n1)
epsilon0 = np.random.normal(0,1, size = n0)
epsilon0_ = np.random.normal(0,2, size = n0)
# X1_, X2_, X3_ = X_[:, 0], X_[:, 1], X_[:, 2]
# Y0_ = np.exp(0.5 * X1_) + np.sin(X2_) - 0.3 * X3_**2  + epsilon0
# Y1_ = Y0_ + 10 * np.cos(X1_ * X2_) + epsilon0
X1_ = 5*X_[:, 0]*X_[:, 1]
X2_ = 5*(X_[:,1]**2)
X3_ = 5* X_[:,2]/(np.maximum(5,X1_))
Y1_ = 12*X1_ + abs(18*X2_) + 14*X3_ + epsilon0
Y0_ = 6*X1_ + 7*X2_ + abs(6*X3_) + epsilon0_

data0 = {
    'G': 0,
    'X1': X1_,
    'X2': X2_,
    'X3': X3_,
    'A': 0,
    'Y(1)': Y1_,
    'Y(0)': Y0_,
    'Y': Y0_
}

data0 = pd.DataFrame(data0)



print("ok")
data1.to_csv(r"C:\Users\HONOR\Desktop\KDD_Supplementary_material\data&source_code\simulation\sim_data\data1_r0_2.csv",index = False)
data0.to_csv(r"C:\Users\HONOR\Desktop\KDD_Supplementary_material\data&source_code\simulation\sim_data\data0_r0_2.csv",index = False)

