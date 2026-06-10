
# import numpy as np
# import matplotlib.pyplot as plt
#
# # 数据
# Alibaba_1min = [1.756874, 1.736671, 1.563278, 1.574810, 1.692913, 1.700726, 1.743790, 1.564163, 1.895279]
# Azure2017_10min = [1.753029, 1.735878, 1.500835, 1.588360, 1.692913, 1.700726, 1.743790, 1.560196, 1.896133]
# Azure2019_1min = [1.752113, 1.735085, 1.502239, 1.583843, 1.692913, 1.700000, 1.743790, 1.560196, 1.896133]
# datasets = ['DEL4CW', 'DeIP4CW', 'N-Beats', 'WGAN-gp', 'LSTM', 'RNN', 'GRU', 'Dlinear', 'TimesNet']
#
# # 柱宽与位置
# x = np.arange(len(datasets))
# width = 0.25  # 三组柱子稍微窄一点，防止重叠
#
# # 画图
# fig, ax = plt.subplots(figsize=(7, 3))
# ax.bar(x - width, Alibaba_1min, width, label='Alibaba-2018_1min', color='#1f77b4')
# ax.bar(x, Azure2017_10min, width, label='Azure-2017_10min', color='#5797c6')
# ax.bar(x + width, Azure2019_1min, width, label='Azure-2019_1min', color='#8fbbd9')
#
# # 坐标轴与样式
# ax.set_ylabel('Peak GPU Memory (GB)', fontsize=11)
# ax.set_xticks(x)
# ax.set_xticklabels(datasets, rotation=20)
# # ax.set_xticklabels(datasets, rotation=20, ha='right')
#
# # ✅ 关键：设置横坐标范围，防止两侧柱子被截断
# ax.set_xlim(-0.5, len(datasets) - 0.5)
# ax.set_ylim([0.0, 2.5])
#
# # 图例与细节
# ax.legend(frameon=False, fontsize=10.5, ncol=3)
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# ax.grid(axis='y', linestyle='--', alpha=0.3)
#
# plt.tight_layout()
#
# # plt.savefig('../figure/Peak_GPU_Memory.eps')
# # plt.savefig('../figure/Peak_GPU_Memory.png')
# plt.show()




import numpy as np
import matplotlib.pyplot as plt

# ===========================
# 数据定义
# ===========================
datasets = ['Alibaba-2018_1min', 'Azure-2017_10min', 'Azure-2019_1min']
algorithms = ['DEL4CW', 'DeIP4CW', 'N-Beats', 'WGAN-gp', 'LSTM', 'RNN', 'GRU', 'Dlinear', 'TimesNet']

Alibaba_1min = [1.756874, 1.736671, 1.563278, 1.574810, 1.692913, 1.700726, 1.743790, 1.564163, 1.895279]
Azure2017_10min = [1.753029, 1.735878, 1.500835, 1.588360, 1.692913, 1.700726, 1.743790, 1.560196, 1.896133]
Azure2019_1min = [1.752113, 1.735085, 1.502239, 1.583843, 1.692913, 1.700000, 1.743790, 1.560196, 1.896133]

# 合并数据（3 × 9）
data = np.array([Alibaba_1min, Azure2017_10min, Azure2019_1min])

# ===========================
# 绘图
# ===========================
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11})

fig, ax = plt.subplots(figsize=(7.5, 3))

# 基础参数
num_datasets = len(datasets)
num_algorithms = len(algorithms)
width = 0.1  # 每个小柱的宽度
x = np.arange(num_datasets)

# 颜色渐变（蓝色系）
colors = [
    '#E76254', '#EF8A47', '#F7AA58', '#FFD06F', '#FFE6B7',
    '#AADCE0', '#72BCD5', '#528FAD', '#376795'
]

# 绘制每个算法的柱子
for i in range(num_algorithms):
    ax.bar(
        x + (i - num_algorithms/2) * width + width/2,
        data[:, i],
        width,
        label=algorithms[i],
        color=colors[i]
    )

# ===========================
# 坐标轴与样式
# ===========================
ax.set_ylabel('Peak GPU Memory (GB)', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(datasets, rotation=0, fontsize=12)
# ax.set_xticklabels(datasets, rotation=15, fontsize=12)
ax.set_ylim(0, 2.5)
ax.set_xlim(-0.5, len(datasets) - 0.5)

# 图例
ax.legend(frameon=False, ncol=5, fontsize=11, bbox_to_anchor=(0.5, 1.15), loc='upper center')

# 美化
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout()

plt.savefig('../figure/Peak_GPU_Memory.eps')
plt.savefig('../figure/Peak_GPU_Memory.png')
plt.show()



