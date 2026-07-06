# 数据处理
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 绘图
import seaborn as sns
import matplotlib.pyplot as plt
np.random.seed(7)
names_file_path = r'.\application\app_data\communities+and+crime\communities.names'
data_file_path = r'.\application\app_data\communities+and+crime\communities.data'

column_names = []
with open(names_file_path, 'r') as f:
    for line in f:
        if line.startswith('@attribute'):
            parts = line.split()
            column_names.append(parts[1])

crime0 = pd.read_csv(data_file_path, header=None, names=column_names, na_values="?")

missing_values = crime0.isnull().sum()
cdrop = [1, 2] + list(range(101, 118)) + list(range(121, 125)) + [126]

crime = crime0.drop(crime0.columns[cdrop], axis=1)
crime = crime.dropna()
# 将 state 列中值为 34 的转换为 1，其他的转换为 0
crime['state'] = (crime['state'] == 34).astype(int)
crime['state'].value_counts()
crime = crime.rename(columns={'state': 'G'})
crime = crime.drop(crime.columns[[1, 2]], axis=1)

crime_drop_G = crime.drop('G', axis=1)
scaler = StandardScaler()
scaled_data = scaler.fit_transform(crime_drop_G)


pca = PCA(n_components=5)

principal_components = pca.fit_transform(scaled_data)

# 将主成分作为新的列加入原始数据集
for i in range(5):
    crime[f'PC{i+1}'] = principal_components[:, i]


# 分割数据集
crime1 = crime[crime['G'] == 1]
crime0 = crime[crime['G'] == 0]
crime1 = crime1.copy()
crime0 = crime0.copy()

crime1['A'] = np.random.binomial(1, 0.5, crime1.shape[0])
epsilon1 = np.random.normal(0, 0.1, crime1.shape[0])
crime1['Y(1)'] =   7 * np.abs(crime1['PC1']) + 3 * crime1['PC2']  + 8 * np.abs(crime1['PC3'])  + 2 * crime1['PC4']  + 5*crime1['PC5'] + epsilon1
crime1['Y(0)'] =  5 * np.abs(crime1['PC1'] )+ 2 * crime1['PC2'] + 7 * np.abs(crime1['PC3']) + 1 * crime1['PC4'] + 3*crime1['PC5']+ epsilon1

crime1['Y'] = np.where(crime1['A'] == 1, crime1['Y(1)'], crime1['Y(0)'])

crime0['A'] = 0

epsilon0 = np.random.normal(0, 0.1, crime0.shape[0])
epsilon0_ = np.random.normal(0, 0.2, crime0.shape[0])

crime0['Y(1)'] =   7 * np.abs(crime0['PC1']) + 3 * crime0['PC2']  + 8 * np.abs(crime0['PC3'])  + 2 * crime0['PC4']  + 5*crime0['PC5'] + epsilon0
crime0['Y(0)'] =  5 * np.abs(crime0['PC1']) + 2 * crime0['PC2'] + 7 * np.abs(crime0['PC3']) + 1 * crime0['PC4'] + 3*crime0['PC5']+ epsilon0_
crime0['Y'] = crime0['Y(0)']

crime1.to_csv(r".\application\app_data\crime1_PC_less.csv", index=False)
crime0.to_csv(r".\application\app_data\crime0_PC_less.csv", index=False)



