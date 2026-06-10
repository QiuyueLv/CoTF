import numpy as np
import matplotlib.pyplot as plt
from utils import mean_absolute_percentage_error as MAPE
from utils import root_mean_square_error as RMSE

plt.rcParams['font.size'] = 13


# x = [1, 2, 3, 4, 5]
# Alibaba_10min = [16.77, 	16.57, 	15.47, 	16.18, 	16.63]
# Azure2017_60min = [15.23, 	14.51, 	13.91, 	14.69, 	15.30]
# Azure2019_30min = [14.54, 	14.46, 	14.38, 	14.33, 	14.59]
#
# # plt.figure(figsize=(6, 4.25))
# plt.plot(x, Alibaba_10min, color="#4046C8", label='Alibaba_10min', marker='o', markersize=4, linewidth=2.5)
# plt.plot(x, Azure2017_60min, color="#EC5D3B", label='Azure2017_60min', marker='o', markersize=4, linewidth=2.5)
# plt.plot(x, Azure2019_30min, color="#696969", label='Azure2019_30min', marker='o', markersize=4, linewidth=2.5)
# # plt.xlim([375, 850])
# # plt.xlim([1100, 1500])
# plt.xticks(x)
# plt.ylim([12.5, 17.25])
#
# # plt.plot(real_data, color="blue")
# plt.xlabel('The number of intermediate feature representations', fontsize=16)
# plt.ylabel('MAPE', fontsize=14)
# # plt.title('Azure 2017 Trace')
# plt.legend(fontsize=14, loc="lower left")
# plt.grid(b='True', axis='y')
# plt.savefig('apicture/8_1.eps')
# plt.savefig('apicture/8_1.png')
# plt.savefig('apicture/8_1.svg')
# plt.show()





# x = [3, 6, 9, 12, 15, 18]
# Alibaba_10min =	[326.97, 	316.62, 	304.94, 	325.21, 	327.02, 	329.86 ]
# Azure2019_30min	= [310.04, 	307.63, 	309.12, 	311.66, 	310.93, 	311.56 ]
#
#
# # plt.figure(figsize=(6, 3.75))
# plt.plot(x, Alibaba_10min, color="#4046C8", label='Alibaba_10min', marker='o', markersize=4, linewidth=2.5)
# plt.plot(x, Azure2019_30min, color="#EC5D3B", label='Azure2019_30min', marker='o', markersize=4, linewidth=2.5)
# # plt.plot(x, Azure2019_30min, color="#7F7F7F", label='Azure2019_30min', marker='o', markersize=4)
# # plt.xlim([375, 850])
# # plt.xlim([1100, 1500])
# plt.xticks(x)
# plt.ylim([295, 334])
#
# # plt.plot(real_data, color="blue")
# plt.xlabel('The number of deep expansion layers', fontsize=16)
# plt.ylabel('RMSE', fontsize=14)
# # plt.title('Azure 2017 Trace')
# plt.legend(fontsize=14)
# plt.grid(b='True', axis='y')
# plt.savefig('apicture/8_3.eps')
# plt.savefig('apicture/8_3.png')
# plt.savefig('apicture/8_3.svg')
# plt.show()





x = [1, 2, 3, 4, 5]
Alibaba_5min = [19.76, 	19.68, 	18.76, 	19.60, 	19.63]
Azure2017_30min = [22.12, 	22.13, 	21.43, 	22.02, 	21.49]
Azure2019_1min = [17.64, 	17.75, 	17.58, 	17.67, 	17.72]
# plt.figure(figsize=(6, 3.75))
plt.plot(x, Alibaba_5min, color="#4046C8", label='Alibaba_5min', marker='o', markersize=4, linewidth=2.5)
plt.plot(x, Azure2017_30min, color="#EC5D3B", label='Azure2017_30min', marker='o', markersize=4, linewidth=2.5)
plt.plot(x, Azure2019_1min, color="#696969", label='Azure2019_1min', marker='o', markersize=4, linewidth=2.5)
# plt.xlim([375, 850])
# plt.xlim([1100, 1500])
plt.xticks(x)
plt.ylim([15, 23])

# plt.plot(real_data, color="blue")
plt.xlabel('The number of heads in periodicity module', fontsize=16)
plt.ylabel('MAPE', fontsize=14)
# plt.title('Azure 2017 Trace')
plt.legend(fontsize=14)
plt.grid(b='True', axis='y', )
# plt.savefig('apicture/8_2.eps')
# plt.savefig('apicture/8_2.png')
# plt.savefig('apicture/8_2.svg')
plt.show()