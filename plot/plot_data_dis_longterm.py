import numpy as np
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt

def divide_data(data):
    # 计算每个子集的大小
    num_elements = len(data)
    subset_size = int(num_elements / 8)
    # 初始化子集列表
    subsets = []
    # 计算每个子集的起始和结束索引
    for i in range(0, num_elements, subset_size):
        # 计算结束索引，确保不会超出数据集长度
        end = min(i + subset_size, num_elements)
        # 将子集添加到列表中
        subsets.append(data[i:end])
    return subsets

def calculate_gaussian_kde(data):
    # 初始化核密度估计
    kde = gaussian_kde(data)

    # 定义x的范围
    x_min = data.min()
    x_max = data.max()
    x = np.linspace(x_min, x_max, 1000)

    # 计算概率密度
    density = kde(x)

    # 绘制结果
    plt.figure(figsize=(8, 4))
    plt.plot(x, density, label='KDE')

# 示例数据
# data = np.random.normal(loc=0, scale=1, size=1000)  # 生成正态分布数据
data = np.load('../data/alibaba/alibaba_cluster_2018.npy', allow_pickle=True)[:10000]
# slice = int(len(data)/3)
first = 64
second = 24
third = 336

data_slice_1 = data[:first]
data_slice_2 = data[first: first + second]
data_slice_3 = data[first + second: first + second + third]
# data_slice_4 = data[slice*3:slice*4]
# data_slice_5 = data[slice*4:slice*5]
# data_slice_6 = data[slice*5:slice*6]
# data_slice_7 = data[slice*6:slice*7]
# data_slice_8 = data[slice*7:slice*8]

# 初始化核密度估计
kde_1 = gaussian_kde(data_slice_1)
kde_2 = gaussian_kde(data_slice_2)
kde_3 = gaussian_kde(data_slice_3)
# kde_4 = gaussian_kde(data_slice_4)
# kde_5 = gaussian_kde(data_slice_5)
# kde_6 = gaussian_kde(data_slice_6)
# kde_7 = gaussian_kde(data_slice_7)
# kde_8 = gaussian_kde(data_slice_8)

# 定义x的范围
x_1 = np.linspace(data_slice_1.min(), data_slice_1.max(), first)
x_2 = np.linspace(data_slice_2.min(), data_slice_2.max(), second)
x_3 = np.linspace(data_slice_3.min(), data_slice_3.max(), third)
# x_4 = np.linspace(data_slice_4.min(), data_slice_4.max(), slice)
# x_5 = np.linspace(data_slice_5.min(), data_slice_5.max(), slice)
# x_6 = np.linspace(data_slice_6.min(), data_slice_6.max(), slice)
# x_7 = np.linspace(data_slice_7.min(), data_slice_7.max(), slice)
# x_8 = np.linspace(data_slice_8.min(), data_slice_8.max(), slice)

# 计算概率密度
density_1 = kde_1(x_1)
density_2 = kde_2(x_2)
density_3 = kde_3(x_3)
# density_4 = kde_4(x_4)
# density_5 = kde_5(x_5)
# density_6 = kde_6(x_6)
# density_7 = kde_7(x_7)
# density_8 = kde_8(x_8)

# print(x_1)
# print(sum(density_1))
# print(sum(density_2))
# print(sum(density_3))

# 绘制结果
plt.figure(figsize=(6, 3.75))
# plt.plot(x_1, density_1, label='Day_1', color='red', linestyle='solid')
# plt.plot(x_2, density_2, label='Day_2', color='green', linestyle='dashed')
# plt.plot(x_3, density_3, label='Day_3', color='black', linestyle='dashdot')
# plt.plot(x_4, density_4, label='Day_4', color='red', linestyle='dotted')
# plt.plot(x_5, density_5, label='Day_5', color='green', linestyle='solid')
# plt.plot(x_6, density_6, label='Day_6', color='black', linestyle='dashed')
# plt.plot(x_7, density_7, label='Day_7', color='red', linestyle='dashdot')
# plt.plot(x_8, density_8, label='Day_8', color='black', linestyle='dotted')


plt.plot(x_1, density_1, label='Training', linestyle='dashed')
plt.plot(x_2, density_2, label='Forecast_Short', linestyle='dashed')
plt.plot(x_3, density_3, label='Forecast_Long', linestyle='dashed')
# plt.plot(x_4, density_4, label='Day_4', linestyle='dashed')
# plt.plot(x_5, density_5, label='Day_5', linestyle='dashed')
# plt.plot(x_6, density_6, label='Day_6', linestyle='dashed')
# plt.plot(x_7, density_7, label='Day_7', linestyle='dashed')
# plt.plot(x_8, density_8, label='Day_8', linestyle='dashed')

# plt.hist(data, bins=30, density=True, alpha=0.5, label='Histogram')
plt.legend(fontsize='12')
# plt.title('Kernel Density Estimation')
plt.xlabel('Job Counts', fontsize='14')
plt.ylabel('Probability Density', fontsize='14')

plt.xticks([0, 100000, 200000, 300000, 400000],fontsize='14')
plt.yticks(fontsize='14')

# plt.savefig('../figure/distribution_shift_long-term.eps', bbox_inches='tight')
# plt.savefig('../figure/distribution_shift_long-term.png', bbox_inches='tight')
# plt.savefig('../figure/distribution_shift_long-term.svg', bbox_inches='tight')

plt.show()