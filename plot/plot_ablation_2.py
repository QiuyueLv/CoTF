import matplotlib.pyplot as plt
import numpy as np

# # 数据
# categories = ['+X', '-X', '-X&+Y', '-X&-Y', '-X&G', 'All']
# mse_values = [0.420, 0.419, 0.417, 0.416, 0.409, 0.406]
# x_values = np.arange(len(categories))  # 柱状图的x位置
#
# # 创建图表
# fig, ax1 = plt.subplots()
#
# # 绘制柱状图
# ax1.bar(x_values, mse_values, color='peachpuff', label='MSE')
# ax1.set_xlabel('Variates')
# ax1.set_ylabel('MSE', color='peachpuff')
# ax1.set_xticks(x_values)
# ax1.set_xticklabels(categories)
# ax1.tick_params(axis='y', labelcolor='peachpuff')
#
# line_values = [0.420, 0.419, 0.417, 0.416, 0.409, 0.406]  # 折线图的数据
# ax1.plot(x_values, line_values, color='red', marker='o', label='Line')
# ax1.set_ylabel('Line Value', color='red')
# ax1.tick_params(axis='y', labelcolor='red')
#
# # 添加标题
# plt.title('(a) Traffic')
#
# # 显示图表
# plt.show()







x = ['1', '2', '4', '6', '8', '10']
Alibaba_5min = [34.937,	34.802,	34.392,	34.561,	34.947,	35.027]
# plt.figure(figsize=(6, 3.75))
plt.plot(x, Alibaba_5min, color="black", marker='o', markersize=4, linewidth=0.8, zorder=10)
plt.bar(x, Alibaba_5min, color="#F2A36E", width=0.7, zorder=5)
# plt.xlim([375, 850])
# plt.xlim([1100, 1500])
plt.xticks(x, fontsize=17)
plt.yticks(fontsize=17)
plt.ylim([33.5, 35.5])

# plt.plot(real_data, color="blue")
plt.xlabel('The number of feature maps in TFD', fontsize=16)
plt.ylabel('MAPE', fontsize=15)
# plt.title('Azure 2017 Trace')
# plt.legend(fontsize=14)
plt.grid(b='true', axis='y', alpha=0.6, zorder=0)
plt.tight_layout()
plt.savefig('../figure/7_1.eps')
plt.savefig('../figure/7_1.png')
plt.savefig('../figure/7_1.svg')
plt.show()






# x = ['1', '2', '4', '6', '8', '10']
# Alibaba_5min = [39.7, 39.902,	39.065,	39.739,	39.744,	40.253]
# # plt.figure(figsize=(6, 3.75))
# plt.plot(x, Alibaba_5min, color="black", marker='o', markersize=4, linewidth=0.8, zorder=10)
# plt.bar(x, Alibaba_5min, color="#F2A36E", width=0.7, zorder=5)
# # plt.xlim([375, 850])
# # plt.xlim([1100, 1500])
# plt.xticks(x, fontsize=17)
# plt.yticks(fontsize=17)
# plt.ylim([38.5, 40.5])
#
# # plt.plot(real_data, color="blue")
# plt.xlabel('The number of feature maps in TFD', fontsize=16)
# plt.ylabel('MAPE', fontsize=15)
# # plt.title('Azure 2017 Trace')
# # plt.legend(fontsize=14)
# plt.grid(b='true', axis='y', alpha=0.6, zorder=0)
# plt.tight_layout()
# plt.savefig('../figure/7_2.eps')
# plt.savefig('../figure/7_2.png')
# plt.savefig('../figure/7_2.svg')
# plt.show()






# x = ['1', '2', '4', '6', '8', '10']
# Alibaba_5min = [31.727,	31.618,	31.461,	31.244,	31.832,	31.684]
# # plt.figure(figsize=(6, 3.75))
# plt.plot(x, Alibaba_5min, color="black", marker='o', markersize=4, linewidth=0.8, zorder=10)
# plt.bar(x, Alibaba_5min, color="#F2A36E", width=0.7, zorder=5)
# plt.xticks(x, fontsize=17)
# plt.yticks(fontsize=17)
# plt.ylim([30.5, 32])
#
# plt.xlabel('The number of feature maps in TFD', fontsize=18)
# plt.ylabel('MAPE', fontsize=17)
# # plt.title('Azure 2017 Trace')
# # plt.legend(fontsize=14)
# plt.grid(b='true', axis='y', alpha=0.6, zorder=0)
# plt.tight_layout()
# plt.savefig('../figure/7_3.eps')
# plt.savefig('../figure/7_3.png')
# plt.savefig('../figure/7_3.svg')
# plt.show()