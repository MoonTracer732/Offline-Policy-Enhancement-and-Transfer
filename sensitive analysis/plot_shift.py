import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

x = [0, 1 ,2, 3, 4, 5, 6]

# RCT
y1 = [1.15835369e+02, 1.15960335e+02, 1.14842073e+02, 1.16019822e+02, 1.14721611e+02, 1.15426628e+02, 1.15404460e+02]
y2 = [1.15144713e+02, 1.15994196e+02, 1.15895021e+02, 1.15158188e+02, 1.15915317e+02, 1.15928391e+02, 1.13636806e+02]
y3 = [1.17820117e+02,1.18076419e+02, 1.17625860e+02,1.17688914e+02 , 1.18356631e+02, 1.18295847e+02, 1.18036833e+02]
y4 = [118.91774327613021, 118.91774327613021, 118.91774327613021, 118.91774327613021, 118.91774327613021, 118.91774327613021, 118.91774327613021]

y5 = [9.10352242e-02, 8.52342969e-02, 9.12219132e-02, 8.52972301e-02, 9.41324526e-02, 9.10675616e-02, 8.73374251e-02]
y6 = [8.66887931e-02, 8.23313220e-02, 8.76219656e-02, 9.11532345e-02, 8.87020404e-02, 8.63407465e-02, 9.66316025e-02]
y7 = [3.11048190e-02, 4.12753268e-02, 6.14326734e-02, 4.12847687e-02, 2.88964477e-02, 3.13553930e-02, 3.67735037e-02]

y8 = [1.89101014e+05, 1.89475911e+05, 1.86121124e+05, 1.89654371e+05, 1.85759740e+05,1.87874790e+05 , 1.87808287e+05]
y9 = [1.87029045e+05, 1.89577495e+05, 1.89279968e+05, 1.87069471e+05, 1.89340857e+05, 1.89380080e+05, 1.82505324e+05]
y10 = [1.95055258e+05, 1.95824163e+05, 1.94472485e+05, 1.94661647e+05, 1.96664799e+05, 1.96482448e+05, 1.95705405e+05]

y11 = [2.32882046e+02, 3.67413527e+02, 8.52664922e+02, 1.58277724e+03, 2.58131533e+03, 3.94986870e+03, 5.34439488e+03]
y12 = [2.05949850e+02, 2.47788917e+02, 4.65759760e+02, 7.53199101e+02, 1.21984067e+03, 1.74439248e+03, 2.90658089e+03]
y13 = [2.36766279e+02, 3.73947461e+02, 8.56728461e+02, 1.61224442e+03, 2.66453034e+03, 3.99668304e+03, 5.64235820e+03]
y14 = [243.0554771933094, 379.9105858926553, 862.0094462677876, 1615.4105397805922, 2668.7417483088993, 4023.171235584045, 5678.36755695737]

y15 = [2.03100000e-01, 1.94530000e-01, 1.06200000e-01, 7.50660000e-02, 7.37520000e-02, 3.81240000e-02, 1.06850000e-01]
y16 = [3.63858000e-01, 5.18892000e-01, 7.00570000e-01, 8.89514000e-01, 9.40634000e-01, 9.92320000e-01, 8.57896000e-01]
y17 = [1.96992000e-01, 1.87856000e-01, 8.41720000e-02, 2.95620000e-02, 1.52600000e-02, 1.52980000e-02, 1.35740000e-02]

y18 = [1.27558595e+06, 1.99684428e+06, 4.82710721e+06, 8.86522319e+06, 1.42860455e+07, 2.21019854e+07, 2.88743861e+07]
y19 = [1.00124569e+06, 9.81656897e+05, 9.58055588e+05, 5.69441846e+05, 6.71298899e+05, 4.72232083e+04, 4.49624618e+06]
y20 = [1.33008513e+06, 2.06218362e+06, 4.86774261e+06, 9.15989500e+06, 1.51181956e+07, 2.25701288e+07, 3.18540192e+07]






plt.figure()

plt.plot(x, y1, linestyle='dashdot',  color='Magenta',marker='o', label='R1_SE1')
plt.plot(x, y2, linestyle='dotted', color='blue', marker='s', label='R1_SE2')
plt.plot(x, y3, linestyle='--', color='green', marker='^', label='R1_SE3')
plt.plot(x, y4, linestyle='solid', color='red', marker='d', label='R1_real')

plt.title('')
# plt.xlabel('Chebyshev Distance')
# plt.ylabel('Reward Estimators')
plt.tick_params(axis='both', which='major', labelsize=16)
plt.xlabel('Degree of Covariate Shift', fontsize=20, fontweight='bold')  # x 轴标签字体变大且加粗
plt.ylabel('Reward Estimators', fontsize=20, fontweight='bold')  # y 轴标签字体变大且加粗

# 设置图例的字体大小和加粗
plt.legend(prop={'size': 15})

# 添加图例
plt.savefig('plot4.pdf', bbox_inches='tight')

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
plt.xlabel('Degree of Covariate Shift', fontsize=20, fontweight='bold')  # x 轴标签字体变大且加粗
plt.ylabel('Policy Errors', fontsize=20, fontweight='bold')  # y 轴标签字体变大且加粗

# 设置图例的字体大小和加粗
plt.legend(prop={'size': 15})

# 添加图例
plt.savefig('plot5.pdf', bbox_inches='tight')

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
plt.xlabel('Degree of Covariate Shift', fontsize=20, fontweight='bold')  # x 轴标签字体变大且加粗
plt.ylabel('Welfare Changes', fontsize=20, fontweight='bold')  # y 轴标签字体变大且加粗

# 设置图例的字体大小和加粗
plt.legend(prop={'size': 15})
plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
# 添加图例
plt.savefig('plot6.pdf', bbox_inches='tight')

# 显示图形
plt.show()

plt.figure()

plt.plot(x, y11, linestyle='dashdot',  color='Magenta',marker='o', label='R0_Direct')
plt.plot(x, y12, linestyle='dotted', color='blue', marker='s', label='R0_IPW')
plt.plot(x, y13, linestyle='--', color='green', marker='^', label='R0_SE')
plt.plot(x, y14, linestyle='solid', color='red', marker='d', label='R0_real')

plt.title('')
# plt.xlabel('Chebyshev Distance')
# plt.ylabel('Reward Estimators')
plt.tick_params(axis='both', which='major', labelsize=16)
plt.xlabel('Degree of Covariate Shift', fontsize=20, fontweight='bold')  # x 轴标签字体变大且加粗
plt.ylabel('Reward Estimators', fontsize=20, fontweight='bold')  # y 轴标签字体变大且加粗

# 设置图例的字体大小和加粗
plt.legend(prop={'size': 15})

# 添加图例
plt.savefig('plot7.pdf', bbox_inches='tight')

# 显示图形
plt.show()

plt.figure()

plt.plot(x, y15, linestyle='dashdot',  color='Magenta',marker='o', label='Error_Direct')
plt.plot(x, y16, linestyle='dotted', color='blue', marker='s', label='Error_IPW')
plt.plot(x, y17, linestyle='--', color='green', marker='^', label='Error_SE')

# 添加标题和标签
plt.title('')
# plt.xlabel('Chebyshev Distance')
# plt.ylabel('Policy Errors')
plt.tick_params(axis='both', which='major', labelsize=16)
plt.xlabel('Degree of Covariate Shift', fontsize=20, fontweight='bold')  # x 轴标签字体变大且加粗
plt.ylabel('Policy Errors', fontsize=20, fontweight='bold')  # y 轴标签字体变大且加粗

# 设置图例的字体大小和加粗
plt.legend(prop={'size': 15})

# 添加图例
plt.savefig('plot8.pdf', bbox_inches='tight')

# 显示图形
plt.show()

plt.figure()

# 绘制四条虚线折线图
plt.plot(x, y18, linestyle='dashdot',  color='Magenta',marker='o', label='Changes_Direct')
plt.plot(x, y19, linestyle='dotted', color='blue', marker='s', label='Changes_IPW')
plt.plot(x, y20, linestyle='--', color='green', marker='^', label='Changes_SE')

# 添加标题和标签
plt.title('')
plt.tick_params(axis='both', which='major', labelsize=16)
plt.xlabel('Degree of Covariate Shift', fontsize=20, fontweight='bold')  # x 轴标签字体变大且加粗
plt.ylabel('Welfare Changes', fontsize=20, fontweight='bold')  # y 轴标签字体变大且加粗

# 设置图例的字体大小和加粗
plt.legend(prop={'size': 15})
plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
# 添加图例
plt.savefig('plot9.pdf', bbox_inches='tight')

# 显示图形
plt.show()



