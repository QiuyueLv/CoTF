import numpy as np


list1 = list()
list2 = list()
list3 = list()
list4 = list()

dict_list = {0: list1,
             1: list2,
             2: list3,
             3: list4}

mape = np.load('./output_paras_layer_size/alibaba10/RMSE.npy')
# mape = [i for i in range(240)]
# print(mape)
print(len(mape))
flag = 0

while(flag <= len(mape)):
    for i in range(4):
        dict_list[i].extend(mape[flag: flag + 1])
        flag += 1

print(mape)
for i in range(4):
    print(dict_list[i])
    print(i, len(dict_list[i]), min(dict_list[i]))

