import numpy as np
import matplotlib.pyplot as plt
from utils import mean_absolute_percentage_error as MAPE
from utils import root_mean_square_error as RMSE


# real_data = np.load('./output_trend_periodic/alibaba1/64_64_256_256_3_1_1_1_1/real_data_' + '1000.npy', allow_pickle=True)
# forecast = np.load('./output_trend_periodic/alibaba1/64_64_256_256_3_1_1_1_1/prediction_' + '1000.npy', allow_pickle=True)
# plt.figure(figsize=(6, 3.75))
# # plt.plot(real_data, color="#A80326", label='Real_Data')
# # plt.plot(forecast, color="#4472C4", label='Prediction_Data')
# plt.plot(real_data, color="#EC5D3B", label='Real_Data')
# plt.plot(forecast, color="#4472C4", label='Prediction_Data')
#
# # plt.plot(real_data, color="red")
# # plt.plot(forecast, color="blue")
# plt.xlabel('Interval(1)')
# plt.ylabel('Job Counts')
# # plt.title('Alibaba 2018 Trace')
# plt.legend()
# plt.savefig('apicture/7_1.eps')
# plt.savefig('apicture/7_1.png')
# plt.savefig('apicture/7_1.svg')
# plt.show()






# real_data = np.load('./output_trend_periodic/azure2017_30/72_72_256_256_2_1_2_1_1/real_data_' + '3000.npy', allow_pickle=True)
# forecast = np.load('./output_trend_periodic/azure2017_30/72_72_256_256_2_1_2_1_1/prediction_' + '3000.npy', allow_pickle=True)
# plt.figure(figsize=(6, 3.75))
# # plt.plot(real_data, color="#A80326", label='Real_Data')
# # plt.plot(forecast, color="#4472C4", label='Prediction_Data')
# plt.plot(real_data, color="#EC5D3B", label='Real_Data')
# plt.plot(forecast, color="#4472C4", label='Prediction_Data')
#
# # plt.plot(real_data, color="red")
# # plt.plot(forecast, color="blue")
# plt.xlabel('Interval(30)')
# plt.ylabel('Job Counts')
# # plt.title('Azure 2017 Trace')
# plt.legend()
# plt.savefig('apicture/7_2.eps')
# plt.savefig('apicture/7_2.png')
# plt.savefig('apicture/7_2.svg')
# plt.show()






# real_data = np.load('./output_trend_periodic/azure2017_30/48_32_256_128_2_2_1_2_1/real_data_' + '3000.npy', allow_pickle=True)[5:]
# forecast = np.load('./output_trend_periodic/azure2017_30/48_32_256_128_2_2_1_2_1/prediction_' + '3000.npy', allow_pickle=True)[5:]
#
# print(MAPE(real_data, forecast))
# print(RMSE(real_data, forecast))
#
# plt.plot(real_data, color="red")
# plt.plot(forecast, color="blue")
# plt.xlabel('Interval(60)')
# plt.ylabel('Job Counts')
# plt.title('Azure 2017 Trace')
# plt.legend()
# plt.savefig('figure/true_pre_azure2017_60_min.eps')
# plt.savefig('figure/true_pre_azure2017_60_min.png')
# plt.show()





# real_data = np.load('./output_trend_periodic/azure2019_60/64_72_256_128_2_2_1_2_1/real_data_' + '1000.npy', allow_pickle=True)[5:]
# forecast = np.load('./output_trend_periodic/azure2019_60/64_72_256_128_2_2_1_2_1/prediction_' + '1000.npy', allow_pickle=True)[5:]
#
# print(MAPE(real_data, forecast))
# print(RMSE(real_data, forecast))
#
# plt.plot(real_data, color="red", label='Real_Data')
# plt.plot(forecast, color="blue", label='Prediction_Data')
# plt.xlabel('Interval(60)')
# plt.ylabel('Job Counts')
# plt.title('Azure 2019 Trace')
# plt.legend()
# plt.savefig('figure/true_pre_azure2019_60.eps')
# plt.savefig('figure/true_pre_azure2019_60.png')
# plt.show()







real_data = np.load('../main/output_tfc/azure2019_60/32_32_64_12_2_64_2_2/real_data_' + '3000.npy', allow_pickle=True).reshape(4928, 1)
forecast = np.load('../main/output_tfc/azure2019_60/32_32_64_12_2_64_2_2/prediction_' + '3000.npy', allow_pickle=True).reshape(4928, 1)
print(forecast)
print(real_data)
print(MAPE(real_data, forecast))
print(RMSE(real_data, forecast))

plt.plot(real_data, color="red", label='Real_Data')
plt.plot(forecast, color="blue", label='Prediction_Data')
plt.xlabel('Interval(60)')
plt.ylabel('Job Counts')
plt.title('Azure 2019 Trace')
plt.legend()
# plt.savefig('figure/true_pre_azure2019_60.eps')
plt.savefig('../figure/true_pre_azure2019_60.png')
plt.show()



