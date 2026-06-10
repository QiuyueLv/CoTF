import numpy as np


list1 = list()
list2 = list()
list3 = list()
list4 = list()
list5 = list()
list6 = list()
list7 = list()
list8 = list()

dict_list = {0: list1,
             1: list2,
             2: list3,
             3: list4,
             4: list5,
             5: list6,
             6: list7,
             7: list8}

mape = np.load('./output_trend_periodic/azure2017_60/RMSE.npy')
# mape = [i for i in range(240)]
# print(mape)
print(len(mape))
flag = 0

while(flag <= len(mape)):
    for i in range(8):
        dict_list[i].extend(mape[flag: flag + 6])
        flag += 6

print(mape)
for i in range(8):
    print(dict_list[i])
    print(i, len(dict_list[i]), min(dict_list[i]))

