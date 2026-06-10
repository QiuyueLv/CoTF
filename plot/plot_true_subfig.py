import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


# # config = {"font.family": "SimSun","font.size": 14,"mathtext.fontset": "stix"}
# # mpl.rcParams.update(config)
#
# x_data = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
# y_data_1 = [8.179,7.345,7.029,6.751,6.611,6.507,6.319,6.196,6.086,6.006,5.923,5.81,5.76,5.705,5.644,5.583,5.523,5.436,5.485,5.378,5.343,5.309,5.257,]
# y_data_2 = [7.191,6.637,6.292,6.112,6.094,5.74,5.709,5.667,5.583,5.506,5.41,5.307,5.239,5.303,5.282,5.11,5.075,5.083,4.971,4.976,4.993,4.963,5.138]
#
# # 创建画布
# fig, ax = plt.subplots(1, 1)
# # 画图
# ax.plot(x_data, y_data_1, linestyle=":", color="r", linewidth=1.5,marker="o",markersize=5,markeredgecolor="black",markerfacecolor="C3")
# ax.plot(x_data, y_data_2, linestyle=":", color="g", linewidth=1.5,marker="o",markersize=5,markeredgecolor="black",markerfacecolor="C2")
# ax.legend(labels=["训练集", "测试集"], ncol=2, loc="lower left")
# plt.xlabel("训练轮次", fontsize=14, fontdict={"family": "SimSun", "size": 14})
# plt.ylabel("损失", fontsize=14, fontdict={"family": "SimSun", "size": 14})
#
# # 要放大的区域
# sx = [20, 24, 24, 20, 20]
# sy = [4.9, 4.9, 5.5, 5.5, 4.9]
# plt.plot(sx, sy, lw=2, c="black")
#
# # 插入子坐标并绘图
# axins = inset_axes(ax, width="40%", height="30%", loc='lower left',bbox_to_anchor=(0.4, 0.6, 1, 1),bbox_transform=ax.transAxes)
# axins.plot(x_data, y_data_1, linestyle=":",color="r", linewidth=1.5,marker="o",markersize=5,markeredgecolor="black",markerfacecolor="C3")
# axins.plot(x_data, y_data_2, linestyle=":",color="g", linewidth=1.5,marker="o",markersize=5,markeredgecolor="black",markerfacecolor="C2")
# axins.set_xlim(20, 24)
# axins.set_ylim(4.9, 5.5)
#
# # 给极值处添加标签
# # axins.annotate("训练集上的最小损失5.257",ha="center",va="bottom",xytext=(20, 5.2),xy=(24, 5.257),arrowprops={'facecolor': 'red', 'shrink': 0.05})
# # axins.annotate("测试集上的最小损失4.963",ha="center",va="bottom",xytext=(20, 5.05),xy=(23, 4.963),arrowprops={'facecolor': 'red', 'shrink': 0.05})
#
# # 绘制放大图与原图像之间的连线
# xy = (20, 5.5)
# xy2 = (20, 4.9)
# con = ConnectionPatch(xyA=xy2, xyB=xy, coordsA="data", coordsB="data", axesA=axins, axesB=ax, linestyle='--')
# axins.add_artist(con)
# xy = (24, 5.5)
# xy2 = (24, 4.9)
# con = ConnectionPatch(xyA=xy2, xyB=xy, coordsA="data", coordsB="data", axesA=axins, axesB=ax, linestyle='--')
# axins.add_artist(con)
#
# plt.show()


















# real_data = np.load('./data/azure/azure_2017_v2_10min.npy', allow_pickle=True)
# real_data_1 = real_data
# real_data_2 = real_data
# # real_data_1 = real_data[375: 850]
# # real_data_2 = real_data[1100: 1500]
# plt.figure(figsize=(6, 3.75))
#
#
# ax1 = plt.subplot(2, 1, 1)
# plt.plot(real_data, color="#4472C4")
# plt.xlabel('Interval(10min)')
# plt.ylabel('Job Counts')
# # plt.title('Azure 2017 Trace')
# # 要放大的区域
# sx = [375, 850, 850, 375, 375]
# sy = [0, 0, 900, 900, 0]
# plt.plot(sx, sy, lw=0.8, c="black", linestyle='--')
#
# sx = [1100, 1500, 1500, 1100, 1100]
# sy = [0, 0, 900, 900, 0]
# plt.plot(sx, sy, lw=0.8, c="black", linestyle='--')
#
#
#
# ax2 = plt.subplot(2, 2, 3)
# plt.xlim([375, 850])
# plt.ylim([0, 900])
# plt.plot(real_data_1, color="#4472C4")
# ax3 = plt.subplot(2, 2, 4)
# plt.xlim([1100, 1500])
# plt.ylim([0, 900])
# plt.plot(real_data_2, color="#4472C4")
#
# # 空白部分
# plt.tight_layout(pad=0.3)
#
#
# xy = (375, 0)
# xy2 = (375, 900)
# con = ConnectionPatch(xyA=xy2, xyB=xy, coordsA="data", coordsB="data", axesA=ax2, axesB=ax1, linestyle='--', lw=0.8)
# ax2.add_artist(con)
# xy = (850, 0)
# xy2 = (850, 900)
# con = ConnectionPatch(xyA=xy2, xyB=xy, coordsA="data", coordsB="data", axesA=ax2, axesB=ax1, linestyle='--', lw=0.8)
# ax2.add_artist(con)
#
# xy = (1100, 0)
# xy2 = (1100, 900)
# con = ConnectionPatch(xyA=xy2, xyB=xy, coordsA="data", coordsB="data", axesA=ax3, axesB=ax1, linestyle='--', lw=0.8)
# ax3.add_artist(con)
# xy = (1500, 0)
# xy2 = (1500, 900)
# con = ConnectionPatch(xyA=xy2, xyB=xy, coordsA="data", coordsB="data", axesA=ax3, axesB=ax1, linestyle='--', lw=0.7)
# ax3.add_artist(con)
#
#
#
# # plt.savefig('apicture/1_5.eps')
# # plt.savefig('apicture/1_5.png')
# # plt.savefig('apicture/1_5.svg')
# plt.show()

















real_data = np.load('../data/azure/azure_2017_v2_1min.npy', allow_pickle=True)
real_data_1 = real_data
real_data_2 = real_data
# real_data_1 = real_data[375: 850]
# real_data_2 = real_data[1100: 1500]
plt.figure(figsize=(6, 3.75))


ax1 = plt.subplot(2, 1, 1)
plt.plot(real_data, color="#4472C4")
plt.xlabel('Interval(5min)')
plt.ylabel('Job Counts')
# plt.title('Azure 2017 Trace')

# 要放大的区域
sx = [500, 3000, 3000, 500, 500]
sy = [0, 0, 1000, 1000, 0]
plt.plot(sx, sy, lw=0.8, c="black", linestyle='--')

sx = [6400, 7200, 7200, 6400, 6400]
sy = [0, 0, 1000, 1000, 0]
plt.plot(sx, sy, lw=0.8, c="black", linestyle='--')



ax2 = plt.subplot(2, 2, 3)
plt.xlim([500, 3000])
plt.ylim([0, 1000])
plt.plot(real_data_1, color="#4472C4")

ax3 = plt.subplot(2, 2, 4)
plt.xlim([6400, 7200])
plt.ylim([0, 1000])
plt.plot(real_data_2, color="#4472C4")

# 空白部分
plt.tight_layout(pad=0.3)


xy = (500, 0)
xy2 = (500, 1000)
con = ConnectionPatch(xyA=xy2, xyB=xy, coordsA="data", coordsB="data", axesA=ax2, axesB=ax1, linestyle='--', lw=0.7)
ax2.add_artist(con)
xy = (3000, 0)
xy2 = (3000, 1000)
con = ConnectionPatch(xyA=xy2, xyB=xy, coordsA="data", coordsB="data", axesA=ax2, axesB=ax1, linestyle='--', lw=0.7)
ax2.add_artist(con)

xy = (6400, 0)
xy2 = (6400, 1000)
con = ConnectionPatch(xyA=xy2, xyB=xy, coordsA="data", coordsB="data", axesA=ax3, axesB=ax1, linestyle='--', lw=0.7)
ax3.add_artist(con)
xy = (7200, 0)
xy2 = (7200, 1000)
con = ConnectionPatch(xyA=xy2, xyB=xy, coordsA="data", coordsB="data", axesA=ax3, axesB=ax1, linestyle='--', lw=0.7)
ax3.add_artist(con)



plt.savefig('apicture/1_5.eps')
plt.savefig('apicture/1_5.png')
plt.savefig('apicture/1_5.svg')
plt.show()
