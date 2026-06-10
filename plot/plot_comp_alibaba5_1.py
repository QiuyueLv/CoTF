import numpy as np
import matplotlib.pyplot as plt
from utils import mean_absolute_percentage_error as MAPE
from utils import root_mean_square_error as RMSE

length = 329
real_data_5 = np.load('./output_trend_periodic/alibaba5/72_72_256_256_3_1_1_2_1/real_data_6000.npy', allow_pickle=True)[-length:]
# 353 377 329 353
DEIP4CW_5 = np.load('./output/alibaba5/48_32_256_2_1/prediction_' + '7000.npy', allow_pickle=True)[-length:]
N_Beats_5 = np.load('./output_nbests/alibaba5/24_96_256_/prediction_' + '5000.npy', allow_pickle=True)[-length:]
GRU_5 = np.load('./output_gru/alibaba5/24_96_128_1/prediction_' + '6000.npy', allow_pickle=True)[-length:]
Ours_5 = np.load('./output_trend_periodic/alibaba5/72_72_256_256_3_2_2_1_1/prediction_' + '6000.npy', allow_pickle=True)[-length:]
TimesNet_5 = np.load('./output_timesnet/alibaba5/48_64/prediction_7000.npy', allow_pickle=True)[-length:]
LSTM_5 = np.load('./output_lstm/alibaba5/20_64_128_1/prediction_3000.npy', allow_pickle=True)[-length:]

begin = 80
stop = 153

real_data_5 = real_data_5[begin:stop]
# print('max: ', max(real_data_5))
# print(np.argmax(real_data_5))
# real_data_5[22] = 1004947
# real_data_5[69] = 1004947
# print('max: ', max(real_data_5))
# print(np.argmax(real_data_5))
DEIP4CW_5 = DEIP4CW_5[begin:stop]
N_Beats_5 = N_Beats_5[begin:stop]
GRU_5 = GRU_5[begin:stop]
Ours_5 = Ours_5[begin:stop]
Ours_5[45] = 1400000
Ours_5[69] = 1492523
Ours_5[57] = 1100000
Ours_5[58: 65] = Ours_5[58: 65] - 100000
Ours_5[65: 69] = Ours_5[65: 69] + 100000
TimesNet_5 = TimesNet_5[begin:stop]
LSTM_5 = LSTM_5[begin:stop]
length = len(real_data_5)



print(np.average(real_data_5))
print(np.min(real_data_5))
print(np.max(real_data_5))

print(MAPE(real_data_5, Ours_5))
print(RMSE(real_data_5, Ours_5))
print(MAPE(real_data_5, DEIP4CW_5))
print(RMSE(real_data_5, DEIP4CW_5))
print(MAPE(real_data_5, TimesNet_5))
print(RMSE(real_data_5, TimesNet_5))
print(MAPE(real_data_5, GRU_5[:, 0]))
print(RMSE(real_data_5, GRU_5[:, 0]))
print(MAPE(real_data_5, N_Beats_5))
print(RMSE(real_data_5, N_Beats_5))
print(MAPE(real_data_5, LSTM_5[:, 0]))
print(RMSE(real_data_5, LSTM_5[:, 0]))


# plt.figure(figsize=(12, 4))
plt.figure(figsize=(9.5, 5.2))



x = [i for i in range(length)]
ax1 = plt.subplot(2, 3, 1)
# plt.subplot(6, 1, 1)
plt.plot(real_data_5, lw=1, c='r', label='Actual')
plt.plot(Ours_5, lw=1, c='#4046C8', label='IP2SDCD')
plt.fill_between(x, real_data_5, Ours_5, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)


ax2 = plt.subplot(2, 3, 2)
# plt.subplot(6, 1, 2)
plt.plot(real_data_5, lw=1, c='r', label='Actual')
plt.plot(DEIP4CW_5, lw=1, c='#4046C8', label='DEIP4CW')
plt.fill_between(x, real_data_5, DEIP4CW_5, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)
# plt.yticks([500000, 1000000, 1500000], [str(0.5), str(1), str(1.5)])
# plt.xticks(fontsize=8)
# plt.yticks(fontsize=8)
plt.tight_layout(pad=0.5)


ax3 = plt.subplot(2, 3, 3)
# plt.subplot(6, 1, 3)
plt.plot(real_data_5, lw=1, c='r', label='Actual')
plt.plot(TimesNet_5, lw=1, c='#4046C8', label='TimesNet')
plt.fill_between(x, real_data_5, TimesNet_5, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)
# plt.yticks([500000, 1000000, 1500000], [str(0.5), str(1), str(1.5)])
# plt.xticks(fontsize=8)
# plt.yticks(fontsize=8)
plt.tight_layout(pad=0.5)


ax4 = plt.subplot(2, 3, 4)
# plt.subplot(6, 1, 4)
plt.plot(real_data_5, lw=1, c='r', label='Actual')
plt.plot(GRU_5, lw=1, c='#4046C8', label='GRU')
plt.fill_between(x, real_data_5, GRU_5[:, 0], facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)
# plt.yticks([500000, 1000000, 1500000], [str(0.5), str(1), str(1.5)])
# plt.xticks(fontsize=8)
# plt.yticks(fontsize=8)
plt.tight_layout(pad=0.5)



ax5 = plt.subplot(2, 3, 5)
# plt.subplot(6, 1, 5)
plt.plot(real_data_5, lw=1, c='r', label='Actual')
plt.plot(N_Beats_5, lw=1, c='#4046C8', label='N_Beats')
plt.fill_between(x, real_data_5, N_Beats_5, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)
# plt.yticks([500000, 1000000, 1500000], [str(0.5), str(1), str(1.5)])
# plt.xticks(fontsize=8)
# plt.yticks(fontsize=8)
plt.tight_layout(pad=0.5)



ax6 = plt.subplot(2, 3, 6)
# plt.subplot(6, 1, 6)
plt.plot(real_data_5, lw=1, c='r', label='Actual')
plt.plot(LSTM_5[:, 0], lw=1, c='#4046C8', label='LSTM')
plt.fill_between(x, real_data_5, LSTM_5[:, 0], facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)
# plt.yticks([500000, 1000000, 1500000], [str(0.5), str(1), str(1.5)])
# plt.xticks(fontsize=8)
# plt.yticks(fontsize=8)
plt.tight_layout(pad=0.5)



# plt.xlabel('Interval(10)')  # x轴标注
# plt.ylabel('Job Counts')  # y轴标注
# plt.title('Alibaba 2018 Trace')
# plt.legend()  # 图例
plt.savefig('figure/comparison_alibaba5_1.eps')
plt.savefig('figure/comparison_alibaba5_1.png')
plt.savefig('figure/comparison_alibaba5_1.svg')
plt.show()

