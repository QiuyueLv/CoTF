
import math
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import config
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import statsmodels.api as sm
import math
from typing import TYPE_CHECKING, Any, Callable, Optional
import torch
import torch.optim
import tqdm


class TorchStandardScaler:
    def fit(self, data):
        self.mean = data.mean(0, keepdim=True)
        self.std = data.std(0, keepdim=True)
        return self

    def transform(self, data):
        return (data - self.mean) / (self.std + 1e-8)

    def inverse_transform(self, data):
        return data * (self.std + 1e-8) + self.mean


class TorchMinMaxScaler:
    def __init__(self, feature_range=(0.0, 1.0), eps=1e-8):
        self.feature_range = feature_range
        self.eps = eps
        self.data_min = None
        self.data_max = None

    def fit(self, x):
        """
        x: torch.Tensor
        """
        self.data_min = torch.min(x)
        self.data_max = torch.max(x)
        return self

    def transform(self, x):
        min_val, max_val = self.feature_range

        x_std = (x - self.data_min) / (self.data_max - self.data_min + self.eps)
        x_scaled = x_std * (max_val - min_val) + min_val

        return x_scaled

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)

    def inverse_transform(self, x_scaled):
        min_val, max_val = self.feature_range

        x_std = (x_scaled - min_val) / (max_val - min_val + self.eps)
        x = x_std * (self.data_max - self.data_min + self.eps) + self.data_min

        return x


class DataLoader:
    def __init__(self, data_name):
        data_path = config.data_path + config.data_config[data_name]['data_path']
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        # self.datasets = np.load(data_path, allow_pickle=True)
        self.datasets = np.genfromtxt(data_path, delimiter=',')
        self.datasets = self.scaler.fit_transform(self.datasets.reshape(-1, 1)).reshape(-1)
        # res = sm.tsa.seasonal_decompose(self.datasets, period=401, model="Add")
        # self.datasets = self.datasets[200:-200] - res.trend[200:-200]

    def split_data(self, percent):
        cut_point_1 = math.floor(self.datasets.shape[0] * percent)
        cut_point_2 = math.floor(self.datasets.shape[0] * 0.1)
        return self.datasets[:cut_point_1], self.datasets[cut_point_1: cut_point_1+cut_point_2], self.datasets[cut_point_1+cut_point_2:]


class DataSampler:
    def __init__(self, datasets, look_back, horizon, batch_size):
        self.datasets = datasets
        self.batch_size = batch_size
        self.look_back = look_back
        self.horizon = horizon
        self.start_index_sample = 0
        self.end_index_sample = self.datasets.shape[0] - look_back - horizon

    def __iter__(self):
        while True:
            sample_history = np.zeros((self.batch_size, self.look_back))
            sample_horizon = np.zeros((self.batch_size, self.horizon))
            # sampled batch_size times from start_index to end_indexs
            sampled_ts_indices = np.random.randint(self.start_index_sample, self.end_index_sample, size=self.batch_size)
            for i, sampled_index in enumerate(sampled_ts_indices):
                sample_back_window = self.datasets[sampled_index: sampled_index + self.look_back]
                sample_history[i, :] = sample_back_window
                sample_look_window = self.datasets[
                                     sampled_index + self.look_back:sampled_index + self.look_back + self.horizon]
                sample_horizon[i, :] = sample_look_window
            yield sample_history, sample_horizon

    # # test_data and test_label
    # def get_test_window(self):
    #     sample_history = list()
    #     sample_horizon = list()
    #     index = 0
    #     while index < self.datasets.shape[0] - self.look_back - self.horizon + 1:
    #         tmp_history = self.datasets[index: index + self.look_back]
    #         tmp_horizon = self.datasets[index + self.look_back: index + self.look_back + self.horizon]
    #         index += 1
    #         sample_history.append(tmp_history)
    #         sample_horizon.append(tmp_horizon[0])
    #     # the shape: [len-input-output_update+1, input], [len-input-output_update+1, output_update]
    #     return sample_history, sample_horizon


    # test_data and test_label for long term forecasting

    def get_val_window(self):
        sample_history = list()
        sample_horizon = list()
        index = 0
        while index < self.datasets.shape[0] - self.look_back - self.horizon + 1:
            tmp_history = self.datasets[index: index + self.look_back]
            # print(len(tmp_history))
            tmp_horizon = self.datasets[index + self.look_back: index + self.look_back + self.horizon]
            # print(len(tmp_history))
            index += 1
            sample_history.append(tmp_history)
            sample_horizon.append(tmp_horizon)
        # the shape: [len-input-output_update+1, input], [len-input-output_update+1, output_update]
        return sample_history, sample_horizon

    def get_test_window(self):
        sample_history = list()
        sample_horizon = list()
        index = 0
        while index < self.datasets.shape[0] - self.look_back - self.horizon + 1:
            tmp_history = self.datasets[index: index + self.look_back]
            # print(len(tmp_history))
            tmp_horizon = self.datasets[index + self.look_back: index + self.look_back + self.horizon]
            # print(len(tmp_history))
            index += 1
            sample_history.append(tmp_history)
            sample_horizon.append(tmp_horizon)
        # the shape: [len-input-output_update+1, input], [len-input-output_update+1, output_update]
        return sample_history, sample_horizon


class DataLoader_multi:
    def __init__(self, data_name):
        data_path = config.data_path + config.data_config[data_name]['data_path']
        self.scaler = TorchMinMaxScaler(feature_range=(0.0, 1.0))
        self.datasets = torch.from_numpy(np.load(data_path, allow_pickle=True)).float().to(default_device())

        self.datasets = self.scaler.fit_transform(self.datasets).unsqueeze(1)
        # print(self.datasets.size())

    def split_data(self, percent):
        cut_point_1 = math.floor(self.datasets.shape[0] * 0.4)
        cut_point_2 = math.floor(self.datasets.shape[0] * 0.3)
        # print(cut_point_1, cut_point_2, self.datasets.shape[0])
        return self.datasets[:cut_point_1], self.datasets[cut_point_1: cut_point_1+cut_point_2], self.datasets[cut_point_1+cut_point_2:], self.scaler


class DataSampler_multi_diffusion:
    def __init__(self, datasets, look_back, horizon, batch_size, batch):
        self.datasets = datasets
        self.batch_size = batch_size
        self.look_back = look_back
        self.horizon = horizon
        self.batch = batch
        self.start_index_sample = 0
        self.end_index_sample = self.datasets.shape[0] - look_back - horizon
        self.ndim = self.datasets.shape[1]

    def __iter__(self):
        while True:
            sample_history = torch.empty((self.batch_size, self.look_back, self.ndim)).to(default_device())
            sample_horizon = torch.empty((self.batch_size, self.horizon, self.ndim)).to(default_device())
            # sampled batch_size times from start_index to end_indexs
            sampled_ts_indices = torch.randint(self.start_index_sample, self.end_index_sample, size=(self.batch_size,))
            for i, sampled_index in enumerate(sampled_ts_indices):
                sample_back_window = self.datasets[sampled_index: sampled_index + self.look_back, ]
                sample_history[i, :] = sample_back_window

                sample_look_window = self.datasets[
                                     sampled_index + self.look_back:sampled_index + self.look_back + self.horizon, ]
                sample_horizon[i, :] = sample_look_window

            yield sample_history, sample_horizon

    def get_val_window_batch(self):
        sample_history = list()
        sample_horizon = list()
        temp_batch_history = list()
        temp_batch_horizon = list()
        index = 0
        while index < self.datasets.shape[0] - self.look_back - self.horizon + 1:
            tmp_history = self.datasets[index: index + self.look_back, ]
            tmp_horizon = self.datasets[index + self.look_back: index + self.look_back + self.horizon, ]
            index += 1
            temp_batch_history.append(tmp_history)
            temp_batch_horizon.append(tmp_horizon)
            if index % self.batch == 0:
                sample_history.append(temp_batch_history)
                sample_horizon.append(temp_batch_horizon)
                temp_batch_history = []
                temp_batch_horizon = []
        sample_history_tensor = torch.stack([torch.stack(batch, dim=0) for batch in sample_history], dim=0)
        sample_horizon_tensor = torch.stack([torch.stack(batch, dim=0) for batch in sample_horizon], dim=0)
        return sample_history_tensor, sample_horizon_tensor

    def get_test_window_batch(self):
        sample_history = list()
        sample_horizon = list()
        temp_batch_history = list()
        temp_batch_horizon = list()
        index = 0
        while index < self.datasets.shape[0] - self.look_back - self.horizon + 1:
            tmp_history = self.datasets[index: index + self.look_back, ]
            tmp_horizon = self.datasets[index + self.look_back: index + self.look_back + self.horizon, ]
            index += 1
            temp_batch_history.append(tmp_history)
            temp_batch_horizon.append(tmp_horizon)
            if index % self.batch == 0:
                sample_history.append(temp_batch_history)
                sample_horizon.append(temp_batch_horizon)
                temp_batch_history = []
                temp_batch_horizon = []
        # the shape: [len-input-output_update+1, input], [len-input-output_update+1, output_update]
        sample_history_tensor = torch.stack([torch.stack(batch, dim=0) for batch in sample_history], dim=0)
        sample_horizon_tensor = torch.stack([torch.stack(batch, dim=0) for batch in sample_horizon], dim=0)
        return sample_history_tensor, sample_horizon_tensor


class EarlyStopping:
    def __init__(self, patience=10, delta=1e-4, verbose=True):
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = float('inf')

    def __call__(self, val_loss):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.val_loss_min = val_loss
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                pass
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            if self.verbose:
                pass
            self.best_score = score
            self.val_loss_min = val_loss
            self.counter = 0



def default_device() -> torch.device:
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def to_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.tensor(array, requires_grad=True, dtype=torch.float32).to(default_device())


def plot_data(y_true, y_prediction, output_path):
    x = [i for i in range(len(y_true))]
    plt.plot(x, y_true, 'r', label='true')
    plt.plot(x, y_prediction, 'b', label='prediction')
    plt.legend()
    # plt.savefig(output_path + '/prediction.jpg', dpi=750,
    #             bbox_inches='tight')
    plt.show()


# def mean_absolute_percentage_error(y_true, y_pred):
#     y_true, y_pred = np.array(y_true), np.array(y_pred)
#     return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
#
# def root_mean_square_error(y_true, y_pred):
#     y_true, y_pred = np.array(y_true), np.array(y_pred)
#     # averageTest = sum(y_true) / len(y_true)
#     score = np.sqrt(np.mean((y_pred - y_true)**2)) #/ averageTest
#     # return np.sqrt(np.mean((y_pred - y_true)**2))
#     return score


def mean_absolute_percentage_error(y_true, y_pred, eps=1e-8):
    """
    y_true, y_pred: torch.Tensor
    return: torch.Tensor
    """
    y_true = y_true.float()
    y_pred = y_pred.float()

    return torch.mean(torch.abs((y_true - y_pred) / (y_true + eps))) * 100


def root_mean_square_error(y_true, y_pred):
    """
    y_true, y_pred: torch.Tensor
    return: torch.Tensor
    """
    y_true = y_true.float()
    y_pred = y_pred.float()

    return torch.sqrt(torch.mean((y_pred - y_true) ** 2))


def mean_absolute_error(y_true, y_pred):
    """
    Compute Mean Absolute Error (MAE) using PyTorch.
    Args:
        y_true, y_pred: tensors or arrays of the same shape
    Returns:
        scalar tensor (mean absolute error)
    """
    if not isinstance(y_true, torch.Tensor):
        y_true = torch.tensor(y_true).to(default_device())
    if not isinstance(y_pred, torch.Tensor):
        y_pred = torch.tensor(y_pred).to(default_device())

    # device = y_pred.device
    # y_true = y_true.to(device)
    mae = torch.mean(torch.abs(y_true - y_pred))
    return mae.item()


def mean_square_error(y_true, y_pred):
    """
    Compute Mean Square Error (MSE) using PyTorch.
    Args:
        y_true, y_pred: tensors or arrays of the same shape
    Returns:
        scalar tensor (mean square error)
    """
    if not isinstance(y_true, torch.Tensor):
        y_true = torch.tensor(y_true).to(default_device())
    if not isinstance(y_pred, torch.Tensor):
        y_pred = torch.tensor(y_pred).to(default_device())

    mse = torch.mean((y_pred - y_true) ** 2)

    return mse.item()





def mean_absolute_scaled_error(y_true, y_pred):
    """
    (y_pred - target).abs() / all_targets[:, :-1] - all_targets[:, 1:]).mean(1)
    MASE is the mean absolute error of the forecast values, divided by the mean
    absolute error of the in-sample one-step naive forecast
    """
    y_true, y_pred = np.array(y_true).flatten(), np.array(y_pred).flatten()
    n = y_true.shape[0]
    # Not applicable : differencing is done at axis = 1 beacuse we have a a 3D array [window size, batch_size, features]
    d = np.abs(np.diff(y_true, axis=-1)).sum()/(n-1)
    errors = np.abs(y_true - y_pred)
    return errors.mean()/d



def create_dir(path_name):
    if not os.path.isdir(path_name):
        Path(path_name).mkdir(parents=True, exist_ok=True)



if TYPE_CHECKING:
    from torch.optim.optimizer import _params_t
else:
    _params_t = Any


class MADGRAD(torch.optim.Optimizer):
    """
    # Copyright (c) Facebook, Inc. and its affiliates.
    #
    # This source code is licensed under the MIT license found in the
    # LICENSE file in the root directory of this source tree.

    MADGRAD_: A Momentumized, Adaptive, Dual Averaged Gradient Method for Stochastic
    Optimization.
    .. _MADGRAD: https://arxiv.org/abs/2101.11075
    MADGRAD is a general purpose optimizer that can be used in place of SGD or
    Adam may converge faster and generalize better. Currently GPU-only.
    Typically, the same learning rate schedule that is used for SGD or Adam may
    be used. The overall learning rate is not comparable to either method and
    should be determined by a hyper-parameter sweep.
    MADGRAD requires less weight decay than other methods, often as little as
    zero. Momentum values used for SGD or Adam's beta1 should work here also.
    On sparse problems both weight_decay and momentum should be set to 0.
    Arguments:
        params (iterable):
            Iterable of parameters to optimize or dicts defining parameter groups.
        lr (float):
            Learning rate (default: 1e-2).
        momentum (float):
            Momentum value in  the range [0,1) (default: 0.9).
        weight_decay (float):
            Weight decay, i.e. a L2 penalty (default: 0).
        eps (float):
            Term added to the denominator outside of the root operation to improve numerical stability. (default: 1e-6).
    """

    def __init__(
        self, params: _params_t, lr: float = 1e-2, momentum: float = 0.9, weight_decay: float = 0, eps: float = 1e-6,
    ):
        if momentum < 0 or momentum >= 1:
            raise ValueError(f"Momentum {momentum} must be in the range [0,1]")
        if lr <= 0:
            raise ValueError(f"Learning rate {lr} must be positive")
        if weight_decay < 0:
            raise ValueError(f"Weight decay {weight_decay} must be non-negative")
        if eps < 0:
            raise ValueError(f"Eps must be non-negative")

        defaults = dict(lr=lr, eps=eps, momentum=momentum, weight_decay=weight_decay, k=0)
        super().__init__(params, defaults)

        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]

                state["grad_sum_sq"] = torch.zeros_like(p.data).detach()
                state["s"] = torch.zeros_like(p.data).detach()
                if momentum != 0:
                    state["x0"] = torch.clone(p.data).detach()

    @property
    def supports_memory_efficient_fp16(self) -> bool:
        return False

    @property
    def supports_flat_params(self) -> bool:
        return True

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        """
        Performs a single optimization step.
        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            eps = group["eps"]
            k = group["k"]
            lr = group["lr"] + eps
            decay = group["weight_decay"]
            momentum = group["momentum"]

            ck = 1 - momentum
            lamb = lr * math.pow(k + 1, 0.5)

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                state = self.state[p]

                if momentum != 0.0 and grad.is_sparse:
                    raise RuntimeError("momentum != 0 is not compatible with sparse gradients")

                grad_sum_sq = state["grad_sum_sq"]
                s = state["s"]

                # Apply weight decay
                if decay != 0:
                    if grad.is_sparse:
                        raise RuntimeError("weight_decay option is not compatible with sparse gradients")

                    grad.add_(p.data, alpha=decay)

                if grad.is_sparse:
                    grad = grad.coalesce()
                    grad_val = grad._values()

                    p_masked = p.sparse_mask(grad)
                    grad_sum_sq_masked = grad_sum_sq.sparse_mask(grad)
                    s_masked = s.sparse_mask(grad)

                    # Compute x_0 from other known quantities
                    rms_masked_vals = grad_sum_sq_masked._values().pow(1 / 3).add_(eps)
                    x0_masked_vals = p_masked._values().addcdiv(s_masked._values(), rms_masked_vals, value=1)

                    # Dense + sparse op
                    grad_sq = grad * grad
                    grad_sum_sq.add_(grad_sq, alpha=lamb)
                    grad_sum_sq_masked.add_(grad_sq, alpha=lamb)

                    rms_masked_vals = grad_sum_sq_masked._values().pow_(1 / 3).add_(eps)

                    s.add_(grad, alpha=lamb)
                    s_masked._values().add_(grad_val, alpha=lamb)

                    # update masked copy of p
                    p_kp1_masked_vals = x0_masked_vals.addcdiv(s_masked._values(), rms_masked_vals, value=-1)
                    # Copy updated masked p to dense p using an add operation
                    p_masked._values().add_(p_kp1_masked_vals, alpha=-1)
                    p.data.add_(p_masked, alpha=-1)
                else:
                    if momentum == 0:
                        # Compute x_0 from other known quantities
                        rms = grad_sum_sq.pow(1 / 3).add_(eps)
                        x0 = p.data.addcdiv(s, rms, value=1)
                    else:
                        x0 = state["x0"]

                    # Accumulate second moments
                    grad_sum_sq.addcmul_(grad, grad, value=lamb)
                    rms = grad_sum_sq.pow(1 / 3).add_(eps)

                    # Update s
                    s.data.add_(grad, alpha=lamb)

                    # Step
                    if momentum == 0:
                        p.data.copy_(x0.addcdiv(s, rms, value=-1))
                    else:
                        z = x0.addcdiv(s, rms, value=-1)

                        # p is a moving average of z
                        p.data.mul_(1 - ck).add_(z, alpha=ck)

            group["k"] = group["k"] + 1
        return loss


def torch_pad_nan(arr, left=0, right=0, dim=0):
    if left > 0:
        padshape = list(arr.shape)
        padshape[dim] = left
        arr = torch.cat((torch.full(padshape, np.nan), arr), dim=dim)
    if right > 0:
        padshape = list(arr.shape)
        padshape[dim] = right
        arr = torch.cat((arr, torch.full(padshape, np.nan)), dim=dim)
    return arr


def pad_nan_to_target(array, target_length, axis=0, both_side=False):
    assert array.dtype in [np.float16, np.float32, np.float64]
    pad_size = target_length - array.shape[axis]
    if pad_size <= 0:
        return array
    npad = [(0, 0)] * array.ndim
    if both_side:
        npad[axis] = (pad_size // 2, pad_size - pad_size//2)
    else:
        npad[axis] = (0, pad_size)
    return np.pad(array, pad_width=npad, mode='constant', constant_values=np.nan)


def split_with_nan(x, sections, axis=0):
    assert x.dtype in [np.float16, np.float32, np.float64]
    arrs = np.array_split(x, sections, axis=axis)
    target_length = arrs[0].shape[axis]
    for i in range(len(arrs)):
        arrs[i] = pad_nan_to_target(arrs[i], target_length, axis=axis)
    return arrs


def take_per_row(A, indx, num_elem):
    all_indx = indx[:,None] + np.arange(num_elem)
    return A[torch.arange(all_indx.shape[0])[:,None], all_indx]


def centerize_vary_length_series(x):
    prefix_zeros = np.argmax(~np.isnan(x).all(axis=-1), axis=1)
    suffix_zeros = np.argmax(~np.isnan(x[:, ::-1]).all(axis=-1), axis=1)
    offset = (prefix_zeros + suffix_zeros) // 2 - prefix_zeros
    rows, column_indices = np.ogrid[:x.shape[0], :x.shape[1]]
    offset[offset < 0] += x.shape[1]
    column_indices = column_indices - offset[:, np.newaxis]
    return x[rows, column_indices]


