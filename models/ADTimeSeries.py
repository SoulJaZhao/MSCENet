import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from layers.Embed import DataEmbedding
from layers.time_series.DAB import DeformAtten1D
from layers.time_series.FECAttention import dct_channel_block
from layers.time_series.GatedSlotAttention import GatedSlotAttention
from layers.time_series.ICBandASB import ICB, Adaptive_Spectral_Block
from layers.time_series.ModernTCN import Stage
from layers.time_series.TimesNet import TimesBlock
from layers.time_series.ScaleGraphBlock import GraphBlock, Attention_Block
from layers.fusion.MSTC import MultiScale_TemporalConv
from layers.time_series.MSGBlock import MultiGraphBlock

def FFT_for_Period(x, k=2):
    # [B, T, C]
    xf = torch.fft.rfft(x, dim=1)
    # find period by amplitudes
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list
    return period, abs(xf).mean(-1)[:, top_list]

class ADTimeSeriesBlock(nn.Module):
    def __init__(self, configs):
        super(ADTimeSeriesBlock, self).__init__()
        self.configs = configs
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.k = configs.top_k

        if configs.time_series == 'DAB':
            seq_len = configs.seq_len
            d_model = configs.d_model
            n_heads = 4
            dropout = 0.1
            kernel = 5
            n_groups = 4
            no_off = False
            rpb = True
            self.time_series = DeformAtten1D(seq_len, d_model, n_heads, dropout, kernel, n_groups, no_off, rpb)
        elif configs.time_series == 'FECAttention':
            self.time_series = dct_channel_block(channel=configs.d_model)
        elif configs.time_series == 'GatedSlotAttention':
            num_heads = 4
            m = 64  # Number of memory slots
            tau = 0.1
            self.time_series = GatedSlotAttention(dim=configs.d_model, num_heads=num_heads, m=m, tau=tau)
        elif configs.time_series == 'ICB':
            self.time_series = ICB(in_features=configs.d_model, hidden_features=configs.d_ff)
        elif configs.time_series == 'ASB':
            self.time_series = Adaptive_Spectral_Block(dim=configs.d_model)
        elif configs.time_series == 'ModernTCN':
            self.time_series = Stage(ffn_ratio=2, num_blocks=1, large_size=51, small_size=5, dmodel=configs.d_model, dw_model=configs.d_model, nvars=1)
        elif configs.time_series == 'TimesNet':
            self.time_series = TimesBlock(seq_len=self.seq_len,pred_len=self.seq_len,top_k=self.k,d_model=configs.d_model,d_ff=configs.d_ff,num_kernels=configs.num_kernels)
        elif configs.time_series == 'ScaleGraph':
            self.time_series = GraphBlock(c_out=configs.d_model, d_model=configs.d_model,  seq_len=self.seq_len)
        elif configs.time_series == 'MSTC':
            self.time_series = MultiScale_TemporalConv(in_channels=configs.d_model,
                                     kernel_size=3,
                                     stride=1,
                                     dilations=[1, 2, 3, 4],
                                     residual=True,
                                     residual_kernel_size=1)
        elif configs.time_series == 'ICBandASB':
            self.ICB = ICB(in_features=configs.d_model, hidden_features=configs.d_ff)
            self.ASB = Adaptive_Spectral_Block(dim=configs.d_model)
            self.layernorm_icb = nn.LayerNorm(configs.d_model)
            self.layernorm_asb = nn.LayerNorm(configs.d_model)
        elif configs.time_series == 'MSGBlock':
            self.time_series = MultiGraphBlock(configs.c_out , configs.d_model , configs.conv_channel, configs.skip_channel,
                        configs.gcn_depth , configs.dropout, configs.propalpha ,configs.seq_len,
                           configs.node_dim)


        self.attention_block = Attention_Block(d_model=configs.d_model)

    def forward(self, x):
        B, T, N = x.size()
        scale_list, scale_weight = FFT_for_Period(x, self.k)

        res = []
        for i in range(self.k):
            if self.configs.time_series == 'ModernTCN':
                x_reshaped = x.reshape(B, 1, N, T)
                x_out = self.time_series(x_reshaped)
                time_series_out = self.time_series(x_out)
                time_series_out = time_series_out.reshape(B, T, N)
            elif self.configs.time_series == 'ScaleGraph':
                x_out = self.time_series(x)
                time_series_out = self.time_series(x_out)
                time_series_out = self.attention_block(time_series_out)
            elif self.configs.time_series == 'MSTC':
                x_reshaped = x.reshape(B, N, T, 1)
                x_out = self.time_series(x_reshaped)
                time_series_out = self.time_series(x_out)
                time_series_out = time_series_out.reshape(B, T, N)
            elif self.configs.time_series == 'ICBandASB':
                x_norm = self.layernorm_icb(x)  # Apply LayerNorm before ICB
                x_icb_out = self.ICB(x_norm)  # Pass through ICB
                x_icb_norm = self.layernorm_asb(x_icb_out)  # Apply LayerNorm before Adaptive_Spectral_Block
                time_series_out = self.ASB(x_icb_norm)
            elif self.configs.time_series == 'MSGBlock':
                time_series_out = self.time_series(x)
            else:
                x_out = self.time_series(x)
                time_series_out = self.time_series(x_out)
            res.append(time_series_out)
        # residual connection
        res = torch.stack(res, dim=-1)
        # adaptive aggregation
        scale_weight = F.softmax(scale_weight, dim=1)
        scale_weight = scale_weight.unsqueeze(1).unsqueeze(1).repeat(1, T, N, 1)
        res = torch.sum(res * scale_weight, -1)
        # residual connection
        res = res + x
        return res

class Model(nn.Module):
    """
    Paper link: https://openreview.net/pdf?id=ju_Uqw384Oq
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.model = nn.ModuleList([ADTimeSeriesBlock(configs)
                                    for _ in range(configs.e_layers)])
        self.enc_embedding = DataEmbedding(configs.enc_in, configs.d_model, configs.embed, configs.freq,
                                           configs.dropout)
        self.layer = configs.e_layers
        self.layer_norm = nn.LayerNorm(configs.d_model)
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.predict_linear = nn.Linear(
                self.seq_len, self.pred_len + self.seq_len)
            self.projection = nn.Linear(
                configs.d_model, configs.c_out, bias=True)
        if self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            self.projection = nn.Linear(
                configs.d_model, configs.c_out, bias=True)
        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.d_model * configs.seq_len, configs.num_class)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)  # [B,T,C]
        enc_out = self.predict_linear(enc_out.permute(0, 2, 1)).permute(
            0, 2, 1)  # align temporal dimension
        # TimesNet
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out))
        # porject back
        dec_out = self.projection(enc_out)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        return dec_out

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        # Normalization from Non-stationary Transformer
        means = torch.sum(x_enc, dim=1) / torch.sum(mask == 1, dim=1)
        means = means.unsqueeze(1).detach()
        x_enc = x_enc - means
        x_enc = x_enc.masked_fill(mask == 0, 0)
        stdev = torch.sqrt(torch.sum(x_enc * x_enc, dim=1) /
                           torch.sum(mask == 1, dim=1) + 1e-5)
        stdev = stdev.unsqueeze(1).detach()
        x_enc /= stdev

        # embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)  # [B,T,C]
        # TimesNet
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out))
        # porject back
        dec_out = self.projection(enc_out)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        return dec_out

    def anomaly_detection(self, x_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # embedding
        enc_out = self.enc_embedding(x_enc, None)  # [B,T,C]
        # TimesNet
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out))
        # porject back
        dec_out = self.projection(enc_out)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(
                      1, self.pred_len + self.seq_len, 1))
        return dec_out

    def classification(self, x_enc, x_mark_enc):
        # embedding
        enc_out = self.enc_embedding(x_enc, None)  # [B,T,C]
        # TimesNet
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out))

        # Output
        # the output transformer encoder/decoder embeddings don't include non-linearity
        output = self.act(enc_out)
        output = self.dropout(output)
        # zero-out padding embeddings
        output = output * x_mark_enc.unsqueeze(-1)
        # (batch_size, seq_length * d_model)
        output = output.reshape(output.shape[0], -1)
        output = self.projection(output)  # (batch_size, num_classes)
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        if self.task_name == 'imputation':
            dec_out = self.imputation(
                x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
            return dec_out  # [B, N]
        return None
