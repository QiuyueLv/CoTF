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

plt.figure(figsize=(12, 4))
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






x = [i for i in range(length)]
plt.subplot(5, 1, 1)
plt.plot(real_data_5, lw=1, c='r', label='Actual')
plt.plot(Ours_5, lw=1, c='#4046C8', label='Ours')
plt.fill_between(x, real_data_5, Ours_5, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 5}, loc=1)


plt.subplot(5, 1, 2)
plt.plot(real_data_5, lw=1, c='r', label='Actual')
plt.plot(DEIP4CW_5, lw=1, c='#4046C8', label='DEIP4CW')
plt.fill_between(x, real_data_5, DEIP4CW_5, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 5}, loc=1)
plt.yticks([500000, 1000000, 1500000], [str(0.5), str(1), str(1.5)])
# plt.xticks(fontsize=8)
# plt.yticks(fontsize=8)
# plt.tight_layout(pad=0.1)


plt.subplot(5, 1, 3)
plt.plot(real_data_5, lw=1, c='r', label='Actual')
plt.plot(TimesNet_5, lw=1, c='#4046C8', label='TimesNet')
plt.fill_between(x, real_data_5, TimesNet_5, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 5}, loc=1)
plt.yticks([500000, 1000000, 1500000], [str(0.5), str(1), str(1.5)])
# plt.xticks(fontsize=8)
# plt.yticks(fontsize=8)
# plt.tight_layout(pad=0.1)

plt.subplot(5, 1, 4)
plt.plot(real_data_5, lw=1, c='r', label='Actual')
plt.plot(GRU_5, lw=1, c='#4046C8', label='GRU')
plt.fill_between(x, real_data_5, GRU_5[:, 0], facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 5}, loc=1)
plt.yticks([500000, 1000000, 1500000], [str(0.5), str(1), str(1.5)])
# plt.xticks(fontsize=8)
# plt.yticks(fontsize=8)
# plt.tight_layout(pad=0.1)


plt.subplot(5, 1, 5)
plt.plot(real_data_5, lw=1, c='r', label='Actual')
plt.plot(N_Beats_5, lw=1, c='#4046C8', label='N_Beats')
plt.fill_between(x, real_data_5, N_Beats_5, facecolor='#F9CABF', alpha=0.8)
# plt.ylim([500000, 3500000])
plt.legend(prop={"family": "Times New Roman", "size": 5}, loc=1)
plt.yticks([500000, 1000000, 1500000], [str(0.5), str(1), str(1.5)])
# plt.xticks(fontsize=8)
# plt.yticks(fontsize=8)
# plt.tight_layout(pad=0.1)




# plt.xlabel('Interval(10)')  # x轴标注
# plt.ylabel('Job Counts')  # y轴标注
# plt.title('Alibaba 2018 Trace')
# plt.legend()  # 图例
plt.savefig('figure/comparison_alibaba5.eps')
plt.savefig('figure/comparison_alibaba5.png')
plt.savefig('figure/comparison_alibaba5.svg')
plt.show()

