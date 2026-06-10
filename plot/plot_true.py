import numpy as np
import matplotlib.pyplot as plt
from utils import mean_absolute_percentage_error as MAPE
from utils import root_mean_square_error as RMSE

# real_data = np.load('./data/azure/azure_2017_v2_10min.npy', allow_pickle=True)[:2000]
# plt.figure(figsize=(6, 3.75))
# plt.plot(real_data, color="#4472C4")
# # plt.xlim([375, 850])
# plt.xlim([1100, 1500])
# plt.ylim([0, 1200])
#
# # plt.plot(real_data, color="blue")
# plt.xlabel('Interval(10min)')
# plt.ylabel('Job Counts')
# plt.title('Azure 2017 Trace')
# # plt.legend()
# plt.savefig('apicture/1_4.eps')
# plt.savefig('apicture/1_4.png')
# plt.savefig('apicture/1_4.svg')
# plt.show()

real_data = np.load('../data/azure/azure_2017_v2_10min.npy', allow_pickle=True)[:1000]
# real_data = np.load('../data/azure/azure_2017_v2_10min.npy', allow_pickle=True)[:2000]

# plt.figure(figsize=(6, 3.75))
plt.figure(figsize=(6, 3))
plt.plot(real_data, color="#8FAADC")

# plt.plot(real_data, color="blue")
plt.xlabel('Interval(10min)', fontsize=14)
plt.ylabel('Job Counts', fontsize=14)
# plt.title('Alibaba 2018 Trace')
# plt.legend()
plt.xticks([0, 200, 400, 600, 800, 1000], fontsize=14)
# plt.xticks([0, 400, 800, 1200, 1600, 2000], fontsize=14)
plt.yticks(fontsize=14)
plt.savefig('../figure/desktop.svg', bbox_inches='tight')
# plt.savefig('../figure/1_2.eps', bbox_inches='tight')
# plt.savefig('../figure/1_2.png', bbox_inches='tight')
# plt.savefig('../figure/1_2.svg', bbox_inches='tight')
# plt.tight_layout()
plt.show()



# real_data = np.load('../data/alibaba/alibaba_cluster_2018_5.npy', allow_pickle=True)[:2000]
#
# plt.figure(figsize=(6, 3.75))
# plt.plot(real_data, color="#4472C4")
#
# # plt.plot(real_data, color="blue")
# plt.xlabel('Interval(5min)', fontsize=14)
# plt.ylabel('Job Counts', fontsize=14)
# # plt.title('Alibaba 2018 Trace')
# # plt.legend()
# plt.xticks([0, 400, 800, 1200, 1600, 2000], fontsize=14)
# plt.yticks(fontsize=14)
# plt.savefig('../figure/1_1.eps', bbox_inches='tight')
# plt.savefig('../figure/1_1.png', bbox_inches='tight')
# plt.savefig('../figure/1_1.svg', bbox_inches='tight')
# # plt.tight_layout()
# plt.show()






# real_data = np.load('./data/azure/azure_2017_v2_10min.npy', allow_pickle=True)[:2000]
#
# plt.figure(figsize=(6, 3.75))
# plt.plot(real_data, color="#4472C4")
#
# # plt.plot(real_data, color="blue")
# plt.xlabel('Interval(10min)')
# plt.ylabel('Job Counts')
# # plt.title('Azure 2017 Trace')
# # plt.legend()
# plt.savefig('apicture/1_2.eps')
# plt.savefig('apicture/1_2.png')
# plt.savefig('apicture/1_2.svg')
# # plt.tight_layout()
# plt.show()



# real_data = np.load('./data/alibaba/alibaba_cluster_2018.npy', allow_pickle=True)
#
# plt.figure(figsize=(6, 3.75))
# # plt.figure(figsize=(8, 5.5))
# plt.plot(real_data, color="#4472C4")
# # plt.plot(real_data[3200:3400], color="#4472C4")
# # print(len(real_data))
# # plt.plot(real_data[7800:8500], color="#4472C4")
# # plt.plot(real_data, color="black")
# # plt.xlim([375, 850])
# # plt.ylim([0, 1200])
#
# # plt.plot(real_data, color="blue")
# plt.xlabel('Interval(1min)', fontsize=17)
# plt.ylabel('Job Counts', fontsize=17)
# plt.xticks(fontsize=17)
# plt.yticks(fontsize=17)
# # plt.title('Alibaba 2018 Trace')
# # plt.legend()
#
# plt.savefig('apicture/6_1.eps', bbox_inches='tight')
# plt.savefig('apicture/6_1.png', bbox_inches='tight')
# plt.savefig('apicture/6_1.svg', bbox_inches='tight')
#
# plt.show()



# real_data = np.load('./data/azure/azure_2017_v2_10min.npy', allow_pickle=True)
# plt.figure(figsize=(6, 3.75))
# # plt.figure(figsize=(8, 5.5))
# plt.plot(real_data, color="#4472C4")
# # plt.plot(real_data[3200:3400], color="#4472C4")
# # print(len(real_data))
# # plt.plot(real_data[7800:8500], color="#4472C4")
# # plt.plot(real_data, color="black")
# # plt.xlim([375, 850])
# # plt.ylim([0, 1200])
#
# # plt.plot(real_data, color="blue")
# plt.xlabel('Interval(10min)', fontsize=17)
# plt.ylabel('Job Counts', fontsize=17)
# plt.xticks(fontsize=17)
# plt.yticks(fontsize=17)
# # plt.title('Alibaba 2018 Trace')
# # plt.legend()
#
# plt.savefig('apicture/6_2.eps', bbox_inches='tight')
# plt.savefig('apicture/6_2.png', bbox_inches='tight')
# plt.savefig('apicture/6_2.svg', bbox_inches='tight')
#
# plt.show()




# real_data = np.load('./data/azure/azure_2017_v2_10min.npy', allow_pickle=True)
# plt.figure(figsize=(6, 3.75))
# plt.plot(real_data, color="#4472C4")
# # plt.xlim([375, 850])
# # plt.ylim([0, 1200])
#
# # plt.plot(real_data, color="blue")
# plt.xlabel('Interval(10min)')
# plt.ylabel('Job Counts')
# # plt.title('Azure 2017 Trace')
# # plt.legend()
# plt.savefig('apicture/6_2.eps')
# plt.savefig('apicture/6_2.png')
# plt.savefig('apicture/6_2.svg')
# plt.show()


# real_data = np.load('./data/azure/azure_2019_v2_30min.npy', allow_pickle=True)
# plt.figure(figsize=(6, 3.75))
# # plt.figure(figsize=(8, 5.5))
# plt.plot(real_data, color="#4472C4")
# # plt.plot(real_data[3200:3400], color="#4472C4")
# # print(len(real_data))
# # plt.plot(real_data[7800:8500], color="#4472C4")
# # plt.plot(real_data, color="black")
# # plt.xlim([375, 850])
# # plt.ylim([0, 1200])
#
# # plt.plot(real_data, color="blue")
# plt.xlabel('Interval(30min)', fontsize=17)
# plt.ylabel('Job Counts', fontsize=17)
# plt.xticks(fontsize=17)
# plt.yticks(fontsize=17)
# # plt.title('Alibaba 2018 Trace')
# # plt.legend()
#
# plt.savefig('apicture/6_3.eps', bbox_inches='tight')
# plt.savefig('apicture/6_3.png', bbox_inches='tight')
# plt.savefig('apicture/6_3.svg', bbox_inches='tight')
#
# plt.show()