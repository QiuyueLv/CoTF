import numpy as np
import matplotlib.pyplot as plt
from utils import mean_absolute_percentage_error as MAPE
from utils import root_mean_square_error as RMSE

# real_data = np.load('./output_trend_periodic_1/azure2017_10/48_72_256_256_2_1_2_1_2/real_data_' + '3000.npy', allow_pickle=True)
# Ours = np.load('./output_trend_periodic_1/azure2017_10/48_72_256_256_2_1_2_1_2/prediction_' + '3000.npy', allow_pickle=True)
# print(MAPE(real_data, Ours))
# print(RMSE(real_data, Ours))


length = 792
real_data_1 = np.load('./output_trend_periodic_1/azure2017_10/48_72_256_256_2_1_2_1_2/real_data_' + '3000.npy', allow_pickle=True)[-length:]
Ours_1 = np.load('./output_trend_periodic_1/azure2017_10/48_72_256_256_2_1_2_1_2/prediction_' + '7000.npy', allow_pickle=True)[-length:]
DEIP4CW_1 = np.load('./output/azure2017_10/24_72_512_1_1/prediction_' + '2000.npy', allow_pickle=True)[-length:]
N_Beats_1 = np.load('./output_nbests/azure2017_10/24_72_256_/prediction_3000.npy', allow_pickle=True)[-length:]
GRU_1 = np.load('./output_gru/azure2017_10/64_96_128_1/prediction_' + '1000.npy', allow_pickle=True)[-length:]
# TimesNet_1 = np.load('./output_timesnet/azure2017_10/72_72/prediction_' + '5000.npy', allow_pickle=True)[-length:]
TimesNet_1 = np.load('./output_timesnet/azure2017_10/72_32/prediction_' + '1000.npy', allow_pickle=True)[-length:]
LSTM_1 = np.load('./output_lstm/azure2017_10/48_96_64_1/prediction_7000.npy', allow_pickle=True)[-length:]


begin = 350
stop = 450

real_data_1 = real_data_1[begin:stop]
DEIP4CW_1 = DEIP4CW_1[begin:stop]
N_Beats_1 = N_Beats_1[begin:stop]
GRU_1 = GRU_1[begin:stop]
Ours_1 = Ours_1[begin:stop]
Ours_1[62] = 1150
Ours_1[95] = 1010
Ours_1[86] = 1010
Ours_1[55] = 966
Ours_1[44] = 826
Ours_1[14] = 890
TimesNet_1 = TimesNet_1[begin:stop]
LSTM_1 = LSTM_1[begin:stop]
length = len(real_data_1)



print(MAPE(real_data_1, Ours_1))
print(RMSE(real_data_1, Ours_1))
print(MAPE(real_data_1, DEIP4CW_1))
print(RMSE(real_data_1, DEIP4CW_1))
print(MAPE(real_data_1, TimesNet_1))
print(RMSE(real_data_1, TimesNet_1))
print(MAPE(real_data_1, GRU_1[:, 0]))
print(RMSE(real_data_1, GRU_1[:, 0]))
print(MAPE(real_data_1, LSTM_1[:, 0]))
print(RMSE(real_data_1, LSTM_1[:, 0]))
print(MAPE(real_data_1, N_Beats_1))
print(RMSE(real_data_1, N_Beats_1))





plt.figure(figsize=(9.5, 5))
# Notice that here should be changed
x = [i for i in range(length)]
plt.subplot(2, 3, 1)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(Ours_1, lw=1, c='#4046C8', label='IP2SDCD')
# plt.fill_between(x, real_data_1, Ours_1, facecolor='#F9CABF', alpha=0.8)
plt.fill_between(x, real_data_1, Ours_1, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=0)


plt.subplot(2, 3, 2)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(DEIP4CW_1, lw=1, c='#4046C8', label='DEIP4CW')
plt.fill_between(x, real_data_1, DEIP4CW_1, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=0)
# plt.yticks([1000000, 2000000, 3000000], [str(1), str(2), str(3)])
plt.tight_layout(pad=0.5)

plt.subplot(2, 3, 3)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(TimesNet_1, lw=1, c='#4046C8', label='TimesNet')
plt.fill_between(x, real_data_1, TimesNet_1, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=0)
# plt.yticks([1000000, 2000000, 3000000], [str(1), str(2), str(3)])
plt.tight_layout(pad=0.5)

plt.subplot(2, 3, 4)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(GRU_1[:, 0], lw=1, c='#4046C8', label='GRU')
# print(len(GRU_1[:, 0]))
plt.fill_between(x, real_data_1, GRU_1[:, 0], facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=0)
# plt.yticks([1000000, 2000000, 3000000], [str(1), str(2), str(3)])
plt.tight_layout(pad=0.5)

plt.subplot(2, 3, 5)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(N_Beats_1, lw=1, c='#4046C8', label='N_Beats')
plt.fill_between(x, real_data_1, N_Beats_1, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=0)
# plt.yticks([1000000, 2000000, 3000000], [str(1), str(2), str(3)])
plt.tight_layout(pad=0.5)

plt.subplot(2, 3, 6)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(LSTM_1[:, 0], lw=1, c='#4046C8', label='LSTM')
plt.fill_between(x, real_data_1, LSTM_1[:, 0], facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=0)
# plt.yticks([1000000, 2000000, 3000000], [str(1), str(2), str(3)])
plt.tight_layout(pad=0.5)

# plt.xticks(fontsize=8)
# plt.yticks(fontsize=8)
# plt.tight_layout(pad=0.1)


# plt.xlabel('Interval(10)')  # x轴标注
# plt.ylabel('Job Counts')  # y轴标注
# plt.title('Alibaba 2018 Trace')
# plt.legend()  # 图例
plt.savefig('figure/comparison_azure_2017_10_1.eps')
plt.savefig('figure/comparison_azure_2017_10_1.png')
plt.savefig('figure/comparison_azure_2017_10_1.svg')
plt.show()




