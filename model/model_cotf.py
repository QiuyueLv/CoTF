
import math
import os
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from scipy.spatial.distance import cosine


# the final version


def _attention_chunk_size():
    try:
        return max(1, int(os.environ.get("COTF_ATTN_CHUNK_SIZE", "128")))
    except ValueError:
        return 128

def _scaled_dot_product_attention(q, k, v, chunk_size=None):
    if hasattr(F, "scaled_dot_product_attention"):
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

    if chunk_size is None:
        chunk_size = _attention_chunk_size()

    scale = q.size(-1) ** -0.5
    k_t = k.transpose(-2, -1)

    def attend(q_chunk, key_t, value):
        attn_scores = torch.matmul(q_chunk, key_t) * scale
        attn_probs = F.softmax(attn_scores, dim=-1)
        return torch.matmul(attn_probs, value)

    outputs = []
    use_checkpoint = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    for start in range(0, q.size(-2), chunk_size):
        q_chunk = q[:, :, start:start + chunk_size, :]
        if use_checkpoint:
            try:
                outputs.append(checkpoint(attend, q_chunk, k_t, v, use_reentrant=False))
            except TypeError:
                outputs.append(checkpoint(attend, q_chunk, k_t, v))
        else:
            outputs.append(attend(q_chunk, k_t, v))

    return torch.cat(outputs, dim=-2)

# transfer historical view
class Transfer(nn.Module):
    def __init__(self, look_back, horizon):
        super().__init__()
        self.look_back = look_back
        self.horizon = horizon
        self.fc = nn.Linear(look_back, horizon)

    def forward(self, x):
        transfer_x = self.fc(x)
        return transfer_x


# decompose series from temporal domain and frequency domain
class Decompose(nn.Module):
    """
    look_back
    global_units
    local_units
    sample_number:
    block_number
    """
    def __init__(self, look_back, decompose_units, embed_dim, block_number, device, n_head, dropout, horizon):
        super().__init__()
        self.look_back = look_back
        self.decompose_units = decompose_units
        self.block_number = block_number
        self.horizon = horizon

        self.feature_temporal = Temporal_Feature(decompose_units, embed_dim, n_head, device, look_back, dropout, horizon)
        self.feature_frequency = Frequency_Feature(decompose_units, device, look_back, horizon)
        self.device = device

    def forward(self, x):
        representation_temporal = 0
        representation_frequency = 0
        # get temporal and frequency domain data
        x_temporal = x
        x_frequency, frequency = self.transform_frequency_domain(x_temporal)
        x_frequency_sampled = self.sample_x_frequency_domain(x_frequency, frequency)

        # # transform to temporal domain
        res_temporal = x
        res_frequency = x_frequency_sampled

        for i in range(self.block_number):
            # decompose the data from temporal and frequency view
            res_temporal, representation_temporal_feature = self.feature_temporal(res_temporal)
            res_frequency, representation_frequency_feature = self.feature_frequency(res_frequency)

            representation_temporal = representation_temporal + representation_temporal_feature
            representation_frequency = representation_frequency + representation_frequency_feature

        return representation_temporal, representation_frequency


    def transform_frequency_domain(self, x_temporal):
        x_temporal = x_temporal.detach().to(device="cpu", dtype=torch.float32)
        look_back = x_temporal.shape[1]
        x_frequency = torch.fft.fft(x_temporal, dim=1).to(torch.complex64)
        frequency = torch.fft.fftfreq(look_back, 1 / look_back)
        return x_frequency, frequency


    def transform_temporal_domain(self, x_frequency):
        # x_frequency = x_frequency.cpu().detach()
        return torch.fft.ifft(x_frequency, dim=1).real


    def sample_x_frequency_domain(self, x_frequency, frequency):
        frequency_number = frequency.shape[0]
        sample_number = frequency_number // 3
        x_frequency_filtered = x_frequency.clone()

        if (sample_number < frequency_number // 2):
            start_1 = sample_number // 2
            start_2 = - frequency_number // 2 + sample_number // 2
            end_1 = frequency_number // 2 - start_1
            end_2 = - start_1
            mask = ((frequency >= start_1) & (frequency < end_1)) | \
                   ((frequency >= start_2) & (frequency < end_2))
            x_frequency_filtered[:, mask] = 0

        # if batch_size == 1:
        #     x_frequency_filtered = x_frequency_filtered[0]
        #     frequency = frequency[0]
        #     if (sample_number < frequency_number // 2):
        #         # x_frequency_filtered = x_frequency.copy()
        #         start_1 = sample_number // 2
        #         start_2 = - frequency_number // 2 + sample_number // 2
        #         end_1 = frequency_number // 2 - start_1
        #         end_2 = - start_1
        #         print(start_1, end_1)
        #         print(start_2, end_2)
        #         print(x_frequency_filtered)
        #         print(frequency)
        #         print((frequency >= start_1) * (frequency < end_1))
        #         print((frequency >= start_2) * (frequency < end_2))
        #         x_frequency_filtered[(frequency >= start_1) * (frequency < end_1)] = 0
        #         x_frequency_filtered[(frequency >= start_2) * (frequency < end_2)] = 0
        # else:
        #     for i in range(batch_size):
        #         if (sample_number < frequency_number // 2):
        #             # x_frequency_filtered = x_frequency.copy()
        #             start_1 = sample_number // 2
        #             start_2 = - frequency_number // 2 + sample_number // 2
        #             end_1 = frequency_number // 2 - start_1
        #             end_2 = - start_1
        #             # print(start_1, end_1)
        #             # print(start_2, end_2)
        #             # print((frequency[i] >= start_1) * (frequency[i] < end_1))
        #             # print((frequency[i] >= start_2) * (frequency[i] < end_2))
        #             x_frequency_filtered[(frequency[i] >= start_1) * (frequency[i] < end_1)] = 0
        #             x_frequency_filtered[(frequency[i] >= start_2) * (frequency[i] < end_2)] = 0

        return x_frequency_filtered


class Temporal_Feature(nn.Module):
    def __init__(self, units, embed_dim, n_head, device, look_back, dropout, horizon):
        super(Temporal_Feature, self).__init__()
        self.units = units
        self.look_back = look_back
        self.device = device
        self.n_head = n_head
        self.dropout = dropout
        self.embed_dim = embed_dim
        self.horizon = horizon
        # adopt conv to obtain local feature
        kernel_size = [7, 2]
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=embed_dim, kernel_size=(kernel_size[0],)),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=kernel_size[1], stride=1)
        )
        self.fc1 = nn.Linear(look_back - sum(kernel_size) + len(kernel_size), self.units)

        # adopt multi-attention mechanism to capture short trend information
        self.pe = PositionalEncoding(embed_dim, dropout)
        self.multi_attention = MultiHeadAttention(embed_dim, n_head)
        self.dropout = nn.Dropout(dropout)

        # 2 Linear with relu active function
        self.fc2 = nn.Linear(embed_dim * self.units, self.units)
        self.fc3 = nn.Linear(self.units, look_back)
        self.relu = nn.LeakyReLU()

    def forward(self, x):
        res_x = x.unsqueeze(1)
        representation = 0
        out = self.conv1(res_x)
        out = self.relu(self.fc1(out))

        q = self.pe(out)
        k = self.pe(out)
        v = self.pe(out)
        out = self.multi_attention(q, k, v)
        out = torch.sum(out, dim=2)

        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.relu(self.fc3(out))

        res_x = res_x.squeeze(1) - out
        representation = out

        return res_x, representation


class Frequency_Feature(nn.Module):
    def __init__(self, units, device, look_back, horizon):
        super(Frequency_Feature, self).__init__()
        self.units = units
        self.look_back = look_back
        self.device = device
        # first of all, 4 Linear with relu active function
        self.fc1 = nn.Linear(look_back, units)
        self.fc2 = nn.Linear(look_back, units)
        self.fc3 = nn.Linear(units, units)
        self.fc4 = nn.Linear(units, units)
        self.fc5 = nn.Linear(units, look_back)
        self.fc6 = nn.Linear(units, look_back)
        self.relu = nn.LeakyReLU()

    def forward(self, x):
        res_x_real = x.real.to(device=self.device, dtype=torch.float32)
        res_x_imag = x.imag.to(device=self.device, dtype=torch.float32)
        representation = 0

        out_real = self.relu(self.fc1(res_x_real))
        out_imag = self.relu(self.fc2(res_x_imag))
        out_real = self.relu(self.fc3(out_real))
        out_imag = self.relu(self.fc4(out_imag))
        out = out_imag + out_real
        out_real = self.fc5(out)
        out_imag = self.fc6(out)

        with torch.no_grad():
            x = torch.complex(
                (res_x_real - out_real).detach().cpu(),
                (res_x_imag - out_imag).detach().cpu()
            )
        representation = out_real

        return x, representation


# adopt dual multi-head cross attention mechanism
class Fusion(nn.Module):
    """
    fusion_units: the units of linear layer in Fusion module
    embed_dim: the embed dim of position encoding
    horizon: the predict length
    head_number
    """
    def __init__(self, embed_dim, head_number):
        super().__init__()
        self.head_number = head_number
        self.cross_attention = MultiHead_Cross_Attention(embed_dim, head_number)
        self.pe = PositionalEncoding_Fusion(embed_dim)

    def forward(self, representation_temporal, representation_frequency):

        q_1 = self.pe(representation_temporal)
        k_1 = self.pe(representation_frequency)
        v_1 = self.pe(representation_frequency)

        q_2 = self.pe(representation_frequency)
        k_2 = self.pe(representation_temporal)
        v_2 = self.pe(representation_temporal)

        out_1 = self.cross_attention(q_1, k_1, v_1)
        out_2 = self.cross_attention(q_2, k_2, v_2)

        # flatten, the shape: [batch_size, input_window * d_model]
        out_1 = out_1.view(out_1.size()[0], -1)
        out_2 = out_2.view(out_2.size()[0], -1)

        out = out_1 + out_2

        return out


# adopt dual cross attention mechanism
class Predict(nn.Module):
    """
    fusion_units: the units of linear layer in Fusion module
    embed_dim: the embed dim of position encoding
    horizon: the predict length
    head_number
    """
    def __init__(self, look_back, fusion_units, embed_dim, horizon):
        super().__init__()
        self.relu = nn.LeakyReLU()
        self.linear_1 = nn.Linear(embed_dim * look_back, fusion_units)
        self.linear_2 = nn.Linear(fusion_units, fusion_units)
        self.linear_3 = nn.Linear(fusion_units, horizon)

    def forward(self, representation_fusion):
        # feedback through three FC
        out = self.relu(self.linear_1(representation_fusion))
        out = self.relu(self.linear_2(out))
        out = self.linear_3(out)

        return out


# MultiHead_Cross_Attention
class MultiHead_Cross_Attention(nn.Module):
    def __init__(self, embed_dim, head_number):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_number = head_number

        # linear transformations for query, key, and value
        self.q_linear = nn.Linear(self.embed_dim, self.head_number * self.embed_dim)
        self.k_linear = nn.Linear(self.embed_dim, self.head_number * self.embed_dim)
        self.v_linear = nn.Linear(self.embed_dim, self.head_number * self.embed_dim)

        # linear transformation for concatenated outputs
        self.fc = nn.Linear(self.embed_dim * self.head_number, self.embed_dim)

    def forward(self, input_q, input_k, input_v):
        """
                X_embedding: [batch_size,sequence_length,embedding dimension]
                input_Q: [batch_size, len_q(=len_k=input_window), d_model]
                input_K: [batch_size, len_k, d_model]
                input_V: [batch_size, len_v, d_model]
                attn_mask: [batch_size, seq_len, seq_len]
        """
        batch_size = input_q.shape[0]
        q = self.q_linear(input_q).view(batch_size, -1, self.head_number, self.embed_dim).transpose(1, 2)
        k = self.k_linear(input_k).view(batch_size, -1, self.head_number, self.embed_dim).transpose(1, 2)
        v = self.v_linear(input_v).view(batch_size, -1, self.head_number, self.embed_dim).transpose(1, 2)

        # scaled dot-product attention
        out = _scaled_dot_product_attention(q, k, v)

        # concatenate and fully connect outputs
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_dim * self.head_number)
        out = self.fc(out)
        return out



class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super(MultiHeadAttention, self).__init__()

        self.n_heads = n_heads
        self.embed_dim = d_model

        # linear transformations for query, key, and value
        self.q_linear = nn.Linear(self.embed_dim, n_heads * self.embed_dim)
        self.k_linear = nn.Linear(self.embed_dim, n_heads * self.embed_dim)
        self.v_linear = nn.Linear(self.embed_dim, n_heads * self.embed_dim)

        # linear transformation for concatenated outputs
        self.fc = nn.Linear(self.embed_dim * self.n_heads, self.embed_dim)

    def forward(self, input_q, input_k, input_v, mask=None):
        """
                X_embedding: [batch_size,sequence_length,embedding dimension]
                input_Q: [batch_size, len_q(=len_k=input_window), d_model]
                input_K: [batch_size, len_k, d_model]
                input_V: [batch_size, len_v, d_model]
                attn_mask: [batch_size, seq_len, seq_len]
        """
        batch_size = input_q.shape[0]
        q = self.q_linear(input_q).view(batch_size, -1, self.n_heads, self.embed_dim).transpose(1, 2)
        k = self.k_linear(input_k).view(batch_size, -1, self.n_heads, self.embed_dim).transpose(1, 2)
        v = self.v_linear(input_v).view(batch_size, -1, self.n_heads, self.embed_dim).transpose(1, 2)

        # scaled dot-product attention
        out = _scaled_dot_product_attention(q, k, v)

        # concatenate and fully connect outputs
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_dim * self.n_heads)
        out = self.fc(out)
        return out



class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.embed_dim = embed_dim

        pe = torch.zeros(max_len, self.embed_dim)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.embed_dim, 2) *
                             -(math.log(10000.0) / self.embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # the shape of x: [batch_size, input_window, 1]
        x = x.unsqueeze(-1)
        x = x + self.pe[:, :, :x.size(2), :]
        return self.dropout(x)



class PositionalEncoding_Fusion(nn.Module):
    def __init__(self, embed_dim, dropout=0.1, max_len=5000):
        super(PositionalEncoding_Fusion, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.embed_dim = embed_dim

        pe = torch.zeros(max_len, self.embed_dim)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.embed_dim, 2) *
                             -(math.log(10000.0) / self.embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # the shape of x: [batch_size, input_window, 1]
        x = x.unsqueeze(-1)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)



class Model_CoTF(nn.Module):
    def __init__(self, look_back, horizon, decompose_units, block_number, fusion_units, embed_dim, head_number, device, dropout, t):
        """
        look_back
        horizon
        decompose_units
        sample_number
        block_number
        fusion_units
        embed_dim
        head_number
        device
        t
        """
        super().__init__()
        self.t = t
        self.look_back = look_back
        self.horizon = horizon
        self.decompose_units = decompose_units
        self.block_number = block_number
        self.Transfer_historical = Transfer(look_back, horizon)
        self.Decompose_historical = Decompose(horizon, decompose_units, embed_dim, block_number, device, head_number, dropout, horizon)
        self.Decompose_future = Decompose(horizon, decompose_units, embed_dim, block_number, device, head_number, dropout, horizon)
        self.Fusion_historical = Fusion(embed_dim, head_number)
        self.Fusion_future = Fusion(embed_dim, head_number)
        self.Predict_historical = Predict(horizon, fusion_units, embed_dim, horizon)
        self.Predict_future = Predict(horizon, fusion_units, embed_dim, horizon)


    def forward(self, x, y=None, mode = "train"):
        if mode == "train":
            x = x.squeeze(-1)
            y = y.squeeze(-1)
            # transfer historical view
            x = self.Transfer_historical(x)
            # decompose temporal and frequency information from historical and future views layer by layer
            x_temporal_repre, x_frequency_repre = self.Decompose_historical(x)
            y_temporal_repre, y_frequency_repre = self.Decompose_future(y)
            # fusion the representations of two domain
            historical_fusion = self.Fusion_historical(x_temporal_repre, x_frequency_repre)
            future_fusion = self.Fusion_future(y_temporal_repre, y_frequency_repre)
            # calculate temporal loss, frequency loss and fusion loss
            temporal_loss = self.Temporal_Contrast(x_temporal_repre, y_temporal_repre, self.t)
            frequency_loss = self.Frequency_Contrast(x_frequency_repre, y_frequency_repre, self.t)
            fusion_loss = 0
            # forecast and reconstruction
            historical_forecast = self.Predict_historical(historical_fusion)
            future_forecast = self.Predict_future(future_fusion)
        else:
            # transfer the x of historical view
            x = x.squeeze(-1)
            x = self.Transfer_historical(x)
            # decompose workload from temporal and frequency domain layer by layer
            x_temporal_repre, x_frequency_repre = self.Decompose_historical(x)
            # calculate temporal loss and frequency loss
            fusion_loss = 0
            temporal_loss = 0
            frequency_loss = 0
            # fusion the representations of two domain for forecasting
            historical_fusion = self.Fusion_historical(x_temporal_repre, x_frequency_repre)
            historical_forecast = self.Predict_historical(historical_fusion)

            future_forecast = 0

        return historical_forecast, future_forecast, fusion_loss + temporal_loss + frequency_loss


    def Fusion_Contrast(self, historical_representation, future_representation):
        part = []
        num = []
        historical_representation = historical_representation.cpu().detach()
        future_representation = future_representation.cpu().detach()
        batch_size = historical_representation.shape[0]
        for i in range(batch_size):
            member = math.exp(self.Similarity(historical_representation[i], future_representation[i]))
            for j in range(batch_size):
                if i == j:
                    part_1 = 0
                    part_2 = 0
                    part_3 = 0
                else:
                    part_1 = math.exp(self.Similarity(historical_representation[i], historical_representation[j]))
                    part_2 = math.exp(self.Similarity(historical_representation[i], future_representation[j]))
                    part_3 = math.exp(self.Similarity(future_representation[i], future_representation[j]))
                part.append(part_1 + part_2 + part_3)
            num.append(math.log(member / sum(part)))
        fusion_loss = - sum(num) / batch_size
        return fusion_loss


    def Temporal_Contrast(self, historical_temporal, future_temporal, t):
        part = []
        num = []
        historical_temporal = historical_temporal.cpu().detach()
        future_temporal = future_temporal.cpu().detach()
        batch_size = historical_temporal.shape[0]
        for i in range(batch_size):
            member = math.exp(self.Similarity(historical_temporal[i], future_temporal[i]))
            for j in range(batch_size):
                if i == j:
                    part_1 = 0
                    part_2 = 0
                    part_3 = 0
                else:
                    part_1 = math.exp(self.Similarity(historical_temporal[i], historical_temporal[j]) / t)
                    part_2 = math.exp(self.Similarity(historical_temporal[i], future_temporal[j]) / t)
                    part_3 = math.exp(self.Similarity(future_temporal[i], future_temporal[j]) / t)
                part.append(part_1 + part_2 + part_3)
            num.append(math.log(member / sum(part)))
        temporal_loss = - sum(num) / batch_size
        return temporal_loss


    def Frequency_Contrast(self, historical_frequency, future_frequency, t):
        part = []
        num = []
        historical_frequency = historical_frequency.cpu().detach()
        future_frequency = future_frequency.cpu().detach()
        batch_size = historical_frequency.shape[0]
        for i in range(batch_size):
            member = math.exp(self.Similarity(historical_frequency[i], future_frequency[i]))
            for j in range(batch_size):
                if i == j:
                    part_1 = 0
                    part_2 = 0
                    part_3 = 0
                else:
                    part_1 = math.exp(self.Similarity(historical_frequency[i], historical_frequency[j]) / t)
                    part_2 = math.exp(self.Similarity(historical_frequency[i], future_frequency[j]) / t)
                    part_3 = math.exp(self.Similarity(future_frequency[i], future_frequency[j]) / t)
                part.append(part_1 + part_2 + part_3)
            num.append(math.log(member / sum(part)))
        frequency_loss = - sum(num) / batch_size
        return frequency_loss


    def Similarity(self, data_a, data_b):
        cosine_similarity = cosine(data_a, data_b)
        return cosine_similarity


