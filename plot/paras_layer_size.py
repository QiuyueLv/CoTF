import random

import matplotlib.pyplot as plt
import numpy as np
import torch.nn
import pmdarima as pm
from tqdm import tqdm
from utils import create_dir
import config
from utils import plot_data
from utils import mean_absolute_percentage_error as MAPE
from utils import root_mean_square_error as RMSE
from utils import DataSampler, DataLoader
from model.model_trend_periodic import NBEATSU
from utils import default_device, to_tensor
from torch.nn import functional as F
import os



# os.environ["CUDA_VISIBLE_DEVICES"] = "3"


# os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(10)


data_name = 'alibaba1'
PERCENT = 0.8

horizon = 1
dropout = 0.1
pre_layer = 1
res_layer = 1

look_back = 72
batch_size = 64
layer_size = 512
layer_num = 2
d_model = 4
epochs = 7000
units = 128
thetas_dim = 3
device = default_device()
test_window = [1000, 2000, 3000, 5000, 6000, 7000]

for k in config.data_config:
    data_name = k
    print('-----------------' + data_name + '----------------')
    total_count = 8 * 4 * 4 * 4
    cur_count = 1
    train_record = list()
    Mape = list()
    Rmse = list()
    for look_back in [24, 48, 64, 72]:
        for batch_size in [32, 64, 72, 96]:
            for layer_size in [128, 256]:
                for units in [128, 256]:
                    for thetas_dim in [2, 3]:
                        for tre_layer in [1]:
                            for pre_layer in [1]:
                                for res_layer in [1]:
                                    for layer_num in [3, 4, 5, 6]:
                                        print('----------' + str(cur_count) + '----' + str(total_count) + '------------')
                                        # get batch_size train_data, test_data, test_trend with batch_sze
                                        train_data, test_data = DataLoader(data_name).split_data(PERCENT)
                                        train_data_sampler = DataSampler(train_data, look_back, horizon, batch_size)
                                        # the usage of __iter__ func, to iterator and then using next() to get next iterator data
                                        iter_train_sampler = iter(train_data_sampler)
                                        test_data_sampler = DataSampler(test_data, look_back, horizon, batch_size)
                                        test_x, test_y = test_data_sampler.get_test_window()
                                        # test_trend_sampler = DataSampler(test_trend, look_back, horizon, batch_size)
                                        # test_trend_x, test_trend_y = test_trend_sampler.get_test_window()

                                        nbeatsu = NBEATSU(look_back, horizon, dropout, pre_layer, layer_size, res_layer,
                                                          layer_num,
                                                          d_model, units, thetas_dim, device, tre_layer).to(default_device())
                                        loss_fn = torch.nn.L1Loss()
                                        # loss_fn = torch.nn.MSELoss()
                                        optimizer = torch.optim.Adam(nbeatsu.parameters(), lr=0.001)

                                        # train model
                                        for i in tqdm(range(epochs + 1)):
                                            nbeatsu.train()
                                            x, y = map(to_tensor, next(iter_train_sampler))
                                            # print(x.size())
                                            forecast, _, _, _ = nbeatsu(x)
                                            loss = loss_fn(forecast, y)
                                            # break when loss vanish
                                            if torch.isnan(loss):
                                                break
                                            optimizer.zero_grad()
                                            loss.backward()
                                            optimizer.step()

                                            # test model when train [2000, 3000, 5000, 6000,  7000]
                                            if i in test_window:
                                                nbeatsu.eval()
                                                with torch.no_grad():
                                                    # catch trend, seasonal, residual through model prediction
                                                    forecast = list()
                                                    t_forecast = list()
                                                    p_forecast = list()
                                                    r_forecast = list()
                                                    for w in tqdm(range(len(test_x))):
                                                        # get trend information by arima
                                                        # model = pm.auto_arima(test_trend_x[w], trace=False, stepwise=False, n_jobs=10)
                                                        # for_trend = model.predict(1)
                                                        # get forecast, seasonal and residual
                                                        tx = to_tensor(test_x[w]).view(1, -1)
                                                        # print("------------tx size: {}".format(tx.size()))
                                                        f, t_f, p_f, r_f = nbeatsu(tx, "test")

                                                        # add trend information
                                                        forecast.append(f.item())
                                                        # t_forecast.append(t_f.item())
                                                        # p_forecast.append(p_f.item())
                                                        # r_forecast.append(r_f.item())

                                                    # the result of each stack in nbeatsu
                                                    nbeatsu.p_forecast1 = list()
                                                    nbeatsu.p_forecast2 = list()
                                                    nbeatsu.p_forecast3 = list()
                                                    nbeatsu.p_forecast4 = list()

                                                    mape = MAPE(np.array(test_y), forecast)
                                                    rmse = RMSE(np.array(test_y), forecast)
                                                    Mape.append(mape)
                                                    Rmse.append(rmse)

                                                    print("mape:", mape, "rmse:", rmse, "total time:",
                                                          nbeatsu.time / len(test_x))
                                                    # plot_data(test_y, forecast, ".")
                                                    # create directory
                                                    output_path = config.output_data_path_paras_layer_size + '/' + data_name + '/' + str(
                                                        look_back) + '_' + str(batch_size) + '_' + str(layer_size) + '_' + str(
                                                        units) + '_' + str(thetas_dim) + '_' + str(tre_layer)\
                                                        + '_' + str(pre_layer) + '_' + str(res_layer) + '_' + str(layer_num)
                                                    create_dir(output_path)
                                                    # record forecast, seasonal, trend, residual, seasonal for each stack
                                                    np.save(output_path + '/prediction_' + str(i) + '.npy', forecast)
                                                    # np.save(output_path + '/p_forecast_' + str(i) + '.npy', p_forecast)
                                                    # np.save(output_path + '/t_forecast_' + str(i) + '.npy', t_forecast)
                                                    # np.save(output_path + '/r_forecast_' + str(i) + '.npy', r_forecast)
                                                    # np.save(output_path + '/p_forecast_1_' + str(i) + '.npy', nbeatsu.p_forecast1)
                                                    # np.save(output_path + '/p_forecast_2_' + str(i) + '.npy', nbeatsu.p_forecast2)
                                                    # np.save(output_path + '/p_forecast_3_' + str(i) + '.npy', nbeatsu.p_forecast3)
                                                    # np.save(output_path + '/p_forecast_4_' + str(i) + '.npy', nbeatsu.p_forecast4)
                                                    np.save(output_path + '/real_data_' + str(i) + '.npy',
                                                            np.array(test_y))
                                                    train_record.append(
                                                        [look_back, batch_size, layer_size, pre_layer, layer_num, mape,
                                                         rmse])
                                        cur_count += 1
                                        del nbeatsu
        np.save(output_path + '/train_record.npy', train_record)
    np.save(config.output_data_path_paras_layer_size + '/' + data_name + '/' + 'MAPE.npy', Mape)
    np.save(config.output_data_path_paras_layer_size + '/' + data_name + '/' + 'RMSE.npy', Rmse)
