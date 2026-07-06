import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

x = [1/6,1/4, 2/6, 3/6, 4/6, 5/6,1]
y1 = [1.15904690e+02, 1.16013532e+02, 1.16008136e+02, 1.15374599e+02, 1.16143803e+02, 1.15982407e+02, 1.16122475e+02]
y2 = [1.16052443e+02, 1.15969800e+02, 1.16007467e+02, 1.15978542e+02, 1.16058130e+02, 1.15775446e+02, 1.16079593e+02]
y3 = [1.18438364e+02, 1.17808707e+02, 1.18447516e+02, 1.18462554e+02, 1.18464667e+02, 1.18482609e+02, 1.18514073e+02]
y4 = [119.0388450432194, 119.0388450432194, 119.0388450432194, 119.0388450432194, 119.0388450432194,119.0388450432194,119.0388450432194]

y5 = [9.32382504e-02, 8.89579019e-02, 9.02557337e-02, 9.06176849e-02, 8.95982931e-02, 8.96521272e-02, 8.46623884e-02]
y6 = [8.40743446e-02, 8.46914275e-02, 8.64945707e-02, 8.33975816e-02, 8.31041114e-02, 8.94720846e-02, 8.43279969e-02]
y7 = [2.98063979e-02, 3.74606096e-02, 2.95407366e-02, 2.88250964e-02, 2.80339662e-02, 2.84563498e-02, 2.65497952e-02]

y8 = [1.87891101e+05, 1.88217629e+05, 1.88201441e+05, 1.86300830e+05, 1.88608441e+05, 1.88124251e+05, 1.88544455e+05]
y9 = [1.88334361e+05, 1.88086433e+05, 1.88199434e+05, 1.88112657e+05, 1.88351423e+05, 1.87503371e+05, 1.88415810e+05]
y10 = [1.95492123e+05, 1.93603153e+05, 1.95519580e+05, 1.95564693e+05, 1.95571033e+05, 1.95624860e+05, 1.95719250e+05]

plt.figure()

plt.plot(x, y1, linestyle='dashdot',  color='Magenta',marker='o', label='R_SE1')
plt.plot(x, y2, linestyle='dotted', color='blue', marker='s', label='R_SE2')
plt.plot(x, y3, linestyle='--', color='green', marker='^', label='R_SE3')
plt.plot(x, y4, linestyle='solid', color='red', marker='d', label='R_real')

plt.title('')
# plt.xlabel('Chebyshev Distance')
# plt.ylabel('Reward Estimators')
plt.tick_params(axis='both', which='major', labelsize=16)
plt.xlabel('r0', fontsize=20, fontweight='bold')  # x 轴标签字体变大且加粗
plt.ylabel('Reward Estimators', fontsize=20, fontweight='bold')  # y 轴标签字体变大且加粗

# 设置图例的字体大小和加粗
plt.legend(prop={'size': 15})

# 添加图例
plt.savefig('plot1.pdf', bbox_inches='tight')

# 显示图形
plt.show()

plt.figure()

plt.plot(x, y5, linestyle='dashdot',  color='Magenta',marker='o', label='Error_SE1')
plt.plot(x, y6, linestyle='dotted', color='blue', marker='s', label='Error_SE2')
plt.plot(x, y7, linestyle='--', color='green', marker='^', label='Error_SE3')

# 添加标题和标签
plt.title('')
# plt.xlabel('Chebyshev Distance')
# plt.ylabel('Policy Errors')
plt.tick_params(axis='both', which='major', labelsize=16)
plt.xlabel('r0', fontsize=20, fontweight='bold')  # x 轴标签字体变大且加粗
plt.ylabel('Policy Errors', fontsize=20, fontweight='bold')  # y 轴标签字体变大且加粗

# 设置图例的字体大小和加粗
plt.legend(prop={'size': 15})

# 添加图例
plt.savefig('plot2.pdf', bbox_inches='tight')

# 显示图形
plt.show()

plt.figure()

# 绘制四条虚线折线图
plt.plot(x, y8, linestyle='dashdot',  color='Magenta',marker='o', label='Changes_SE1')
plt.plot(x, y9, linestyle='dotted', color='blue', marker='s', label='Changes_SE2')
plt.plot(x, y10, linestyle='--', color='green', marker='^', label='Changes_SE3')

# 添加标题和标签
plt.title('')
plt.tick_params(axis='both', which='major', labelsize=16)
plt.xlabel('r0', fontsize=20, fontweight='bold')  # x 轴标签字体变大且加粗
plt.ylabel('Welfare Changes', fontsize=20, fontweight='bold')  # y 轴标签字体变大且加粗

# 设置图例的字体大小和加粗
plt.legend(prop={'size': 15})
plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
# 添加图例
plt.savefig('plot3.pdf', bbox_inches='tight')

# 显示图形
plt.show()
