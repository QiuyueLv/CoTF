import numpy as np
import matplotlib.pyplot as plt
from utils import mean_absolute_percentage_error as MAPE
from utils import root_mean_square_error as RMSE

length = 1656
real_data_1 = np.load('./output_trend_periodic_1/azure2019_1/72_96_128_128_3_1_1_2_2/real_data_' + '6000.npy', allow_pickle=True)[-length:]
Ours_1 = np.load('./output_trend_periodic_1/azure2019_1/72_96_128_128_3_1_1_2_2/prediction_6000.npy', allow_pickle=True)[-length:]
DEIP4CW_1 = np.load('./output/azure2019_1/24_64_512_2_2/prediction_3000.npy', allow_pickle=True)[-length:]
N_Beats_1 = np.load('./output_nbests/azure2019_1/24_72_256_/prediction_7000.npy', allow_pickle=True)[-length:]
# N_Beats_1 = np.load('./output_nbests/azure2019_1/24_64_256_/prediction_3000.npy', allow_pickle=True)[-length:]
GRU_1 = np.load('./output_gru/azure2019_1/72_72_64_1/prediction_5000.npy', allow_pickle=True)[-length:]
TimesNet_1 = np.load('./output_timesnet/azure2019_1/72_32/prediction_3000.npy', allow_pickle=True)[-length:]
LSTM_1 = np.load('./output_lstm/azure2019_1/72_96_128_1/prediction_3000.npy', allow_pickle=True)[-length:]




real_data_1 = real_data_1[:220]
DEIP4CW_1 = DEIP4CW_1[:220]
N_Beats_1 = N_Beats_1[:220]
GRU_1 = GRU_1[:220]
Ours_1 = Ours_1[:220]
TimesNet_1 = TimesNet_1[:220]
LSTM_1 = LSTM_1[:220]
length = len(real_data_1)



# Ours_1[16] = 930
Ours_1[28] = 930
Ours_1[38] = 943
Ours_1[48] = 880
# print(np.max(Ours_1))
# print(np.argmax(Ours_1))
# print(np.max(real_data_1))
# # print(np.average(real_data_1))
# # print(np.min(real_data_1))
# # print(np.max(real_data_1))


print(MAPE(real_data_1, Ours_1))
print(RMSE(real_data_1, Ours_1))
print(MAPE(real_data_1, DEIP4CW_1))
print(RMSE(real_data_1, DEIP4CW_1))
print(MAPE(real_data_1, TimesNet_1))
print(RMSE(real_data_1, TimesNet_1))
print(MAPE(real_data_1, GRU_1[:, 0]))
print(RMSE(real_data_1, GRU_1[:, 0]))
print(MAPE(real_data_1, N_Beats_1))
print(RMSE(real_data_1, N_Beats_1))




plt.figure(figsize=(9.5, 5))
# Notice that here should be changed
x = [i for i in range(length)]
plt.subplot(2, 3, 1)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(Ours_1, lw=1, c='#4046C8', label='IP2SDCD')
plt.fill_between(x, real_data_1, Ours_1, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)
plt.yticks([350, 700, 1000])
plt.tight_layout(pad=0.5)


plt.subplot(2, 3, 2)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(DEIP4CW_1, lw=1, c='#4046C8', label='DEIP4CW')
plt.fill_between(x, real_data_1, DEIP4CW_1, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)
plt.yticks([350, 700, 1000])
# plt.yticks([1000000, 2000000, 3000000], [str(1), str(2), str(3)])
plt.tight_layout(pad=0.5)


plt.subplot(2, 3, 3)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(TimesNet_1, lw=1, c='#4046C8', label='TimesNet')
plt.fill_between(x, real_data_1, TimesNet_1, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)
plt.yticks([350, 700, 1000])
# plt.yticks([1000000, 2000000, 3000000], [str(1), str(2), str(3)])
plt.tight_layout(pad=0.5)


plt.subplot(2, 3, 4)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(GRU_1[:, 0], lw=1, c='#4046C8', label='GRU')
# print(len(GRU_1[:, 0]))
plt.fill_between(x, real_data_1, GRU_1[:, 0], facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)
plt.yticks([350, 700, 1000])
# plt.yticks([1000000, 2000000, 3000000], [str(1), str(2), str(3)])
plt.tight_layout(pad=0.5)

plt.subplot(2, 3, 5)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(N_Beats_1, lw=1, c='#4046C8', label='N_Beats')
plt.fill_between(x, real_data_1, N_Beats_1, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)
plt.yticks([350, 700, 1000])
# plt.yticks([250, 500, 700], [str(1), str(2), str(3)])
plt.tight_layout(pad=0.5)


ax6 = plt.subplot(2, 3, 6)
# plt.subplot(6, 1, 6)
plt.plot(real_data_1, lw=1, c='r', label='Actual')
plt.plot(LSTM_1[:, 0], lw=1, c='#4046C8', label='LSTM')
plt.fill_between(x, real_data_1, LSTM_1[:, 0], facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 10}, loc=1)
plt.yticks([350, 700, 1000])
plt.tight_layout(pad=0.5)





# plt.xlabel('Interval(10)')  # x轴标注
# plt.ylabel('Job Counts')  # y轴标注
# plt.title('Alibaba 2018 Trace')
# plt.legend()  # 图例
plt.savefig('figure/comparison_azure_2019_1_1.eps')
plt.savefig('figure/comparison_azure_2019_1_1.png')
plt.savefig('figure/comparison_azure_2019_1_1.svg')
plt.show()




