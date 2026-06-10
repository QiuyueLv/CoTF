from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
data_path = str(PROJECT_ROOT / "data")
output_data_path_cotf = str(PROJECT_ROOT / "outputs" / "cotf")


data_config = {
    "alibaba1": {
        "data_path": "/alibaba/alibaba_cluster_2018.npy",
        "time_path": "/alibaba/alibaba_time.npy",
    },
    "alibaba5": {
        "data_path": "/alibaba/alibaba_cluster_2018_5.npy",
        "time_path": "/alibaba/alibaba_time_5.npy",
    },
    "alibaba10": {
        "data_path": "/alibaba/alibaba_cluster_2018_10.npy",
        "time_path": "/alibaba/alibaba_time_10.npy",
    },
    "azure2017_1": {
        "data_path": "/azure/azure_2017_v2_1min.npy",
        "time_path": "/azure/azure_2017_v2_time_1min.npy",
    },
    "azure2017_10": {
        "data_path": "/azure/azure_2017_v2_10min.npy",
        "time_path": "/azure/azure_2017_v2_time_10min.npy",
    },
    "azure2017_30": {
        "data_path": "/azure/azure_2017_v2_30min.npy",
        "time_path": "/azure/azure_2017_v2_time_30min.npy",
    },
    "azure2017_60": {
        "data_path": "/azure/azure_2017_v2_60min.npy",
        "time_path": "/azure/azure_2017_v2_time_60min.npy",
    },
    "azure2019_1": {
        "data_path": "/azure/azure_2019_v2_1min.npy",
        "time_path": "/azure/azure_2019_v2_time_1min.npy",
    },
    "azure2019_10": {
        "data_path": "/azure/azure_2019_v2_10min.npy",
        "time_path": "/azure/azure_2019_v2_time_10min.npy",
    },
    "azure2019_30": {
        "data_path": "/azure/azure_2019_v2_30min.npy",
        "time_path": "/azure/azure_2019_v2_time_30min.npy",
    },
    "azure2019_60": {
        "data_path": "/azure/azure_2019_v2_60min.npy",
        "time_path": "/azure/azure_2019_v2_time_60min.npy",
    },
}
