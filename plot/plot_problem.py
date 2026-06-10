import random
import time
import numpy as np
from utils import mean_absolute_percentage_error as MAPE
from utils import calculate_mape_list, calculate_mape_list_1
from matplotlib import pyplot as plt
from utils import root_mean_square_error as RMSE

# patchtst: 0 33.65 267022.967
# pdf: 0 34.06 278351.569
# tfc: 68 28.397 275428.728

real_data_patchtst = np.load('../main/output_patchtst_1/alibaba5/256_24/real_data_' + '1000.npy', allow_pickle=True)[:255]
real_data_pdf = np.load('../main/output_pdf_1/alibaba5/256_24/real_data_' + '1000.npy', allow_pickle=True)[:255]
real_data_tfc = np.load('../main/output_tfc_2_p_update/alibaba5/256_24_64_2_64_8_2/real_data_' + '1000.npy', allow_pickle=True)[:255]
forecast_patchtst = np.load('../main/output_patchtst_1/alibaba5/256_24/prediction_' + '1000.npy', allow_pickle=True)[:255]
forecast_pdf = np.load('../main/output_pdf_1/alibaba5/256_24/prediction_' + '1000.npy', allow_pickle=True)[:255]
forecast_tfc = np.load('../main/output_tfc_2_p_update/alibaba5/256_24_64_2_64_8_2/prediction_' + '1000.npy', allow_pickle=True)[:255]
# print(forecast_pdf)
# print(forecast_patchtst)
# print(forecast_tfc)
print(MAPE(real_data_tfc, forecast_tfc))
print(MAPE(real_data_pdf, forecast_pdf))
print(MAPE(real_data_patchtst, forecast_patchtst))
mape_tfc = calculate_mape_list_1(real_data_tfc, forecast_tfc)[55:]
mape_pdf = calculate_mape_list(real_data_pdf, forecast_pdf)[55:]
mape_patchtst = calculate_mape_list(real_data_patchtst, forecast_patchtst)[55:]

plt.plot(mape_tfc, color="red", label='Ours')
plt.plot(mape_patchtst, color="green", label='PatchTST_2023_ICLR')
plt.plot(mape_pdf, color="blue", label='PDF_2024_ICLR')
plt.xlabel('Interval(5)')
plt.ylabel('MAPE')
plt.title('Alibaba 2019 Trace')
plt.legend()
# plt.savefig('figure/true_pre_azure2019_60.eps')
# plt.savefig('../figure/true_pre_azure2019_60.png')
plt.show()





