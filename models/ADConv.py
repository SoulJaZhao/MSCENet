import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from layers.Embed import DataEmbedding
from layers.Conv_Blocks import Inception_Block_V1
from layers.conv.DOConv import DOConv2d
from layers.conv.dynamic_conv import Dynamic_conv2d
from layers.conv.GhostModule import GhostModule
from layers.conv.LDConv import LDConv
from layers.conv.PConv import EnhancedPartialConv2d
from layers.conv.PyConv import PyConv2d
from layers.conv.RFA import RFAConv, RFCAConv, RFCBAMConv
from layers.conv.SPConv import SPConv_3x3
from layers.conv.wtconv1d import DepthwiseSeparableConvWithWTConv1d
from layers.conv.wtconv2d import DepthwiseSeparableConvWithWTConv2d
from layers.conv.PKINet import InceptionBottleneck
from layers.conv.EMCAD import SAB, CAB, MSCB
from layers.conv.IDC import InceptionDWConv2d
from layers.conv.MogaBlock import MultiOrderGatedAggregation
from layers.conv.DEConv import DEConv
from layers.time_series.ScaleGraphBlock import GraphBlock
from layers.time_series.MSGBlock import MultiGraphBlock, Attention_Block
from layers.fusion.CPAM import CPAM
from layers.fusion.DFF2d import DFF
from layers.fusion.MDFM import MDFM
from layers.fusion.MSAF2d import MSAF
from layers.fusion.SDM2d import SDM
from layers.fusion.SFFusion2d import SqueezeAndExciteFusionAdd
from layers.fusion.TIF import TIF
from layers.fusion.MSTC import MultiScale_TemporalConv
from layers.fusion.MSTF import MSTF
from layers.fusion.MFEblock import MFEblock
from layers.fusion.OSRAttention import OSRAttention
from layers.fusion.MSAA import MSAA
from layers.fusion.TFF import TFF
from layers.fusion.CAFM_Detail import CAFM
from layers.time_series.DAB import DeformAtten1D
from layers.time_series.FECAttention import dct_channel_block
from layers.time_series.GatedSlotAttention import GatedSlotAttention
from layers.time_series.ICBandASB import ICB, Adaptive_Spectral_Block
from layers.time_series.PAM import Conv_Construct, MultiHeadAttention, get_mask
from layers.time_series.CT_MSA import CT_MSA
from layers.time_series.Trend_aware_self_attention import Trend_aware_attention
from layers.time_series.M_GTU import Multi_GTU
from layers.attention.CPCA2d import CPCABlock
from layers.time_series.STAR import STAR
from layers.time_series.ModernTCN import Stage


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


class TimesBlock(nn.Module):
    def __init__(self, configs):
        super(TimesBlock, self).__init__()
        self.configs = configs
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.k = configs.top_k
        self.att0 = Attention_Block(configs.d_model, configs.d_ff,
                                    n_heads=configs.n_heads, dropout=configs.dropout, activation="gelu")
        self.norm = nn.LayerNorm(configs.d_model)
        self.gelu = nn.GELU()

        # parameter-efficient design
        if configs.conv == 'Inception':
            self.conv = nn.Sequential(
                Inception_Block_V1(configs.d_model, configs.d_ff,
                                   num_kernels=configs.num_kernels),
                nn.GELU(),
                Inception_Block_V1(configs.d_ff, configs.d_model,
                                   num_kernels=configs.num_kernels)
            )
        elif configs.conv == 'DOConv':
            self.conv = nn.Sequential(
                DOConv2d(in_channels=configs.d_model, out_channels=configs.d_ff, kernel_size=1),
            )
        elif configs.conv == 'dynamic_conv':
            self.conv = nn.Sequential(
                Dynamic_conv2d(in_planes=configs.d_model, out_planes=configs.d_ff, kernel_size=1),
            )
        elif configs.conv == 'GhostModule':
            self.conv = nn.Sequential(
                GhostModule(configs.d_model, configs.d_ff),
                nn.GELU(),
                GhostModule(configs.d_ff, configs.d_model),
            )
        elif configs.conv == 'LDConv':
            self.conv = nn.Sequential(
                LDConv(inc=configs.d_model, outc=configs.d_ff, num_param=5),
                nn.GELU(),
                LDConv(inc=configs.d_ff, outc=configs.d_model, num_param=5),
            )
        elif configs.conv == 'PConv':
            self.conv = nn.Sequential(
                EnhancedPartialConv2d(in_channels=configs.d_model, out_channels=configs.d_ff, kernel_size=3, stride=1,
                                      padding=1, n_div=4,
                                      bias=True,
                                      method='split_cat'),
                nn.GELU(),
                EnhancedPartialConv2d(in_channels=configs.d_ff, out_channels=configs.d_model, kernel_size=3, stride=1,
                                      padding=1, n_div=4,
                                      bias=True,
                                      method='split_cat')
            )
        elif configs.conv == 'PyConv':
            self.conv = nn.Sequential(
                PyConv2d(in_channels=configs.d_model, out_channels=[32, 32], pyconv_kernels=[3, 5],
                         pyconv_groups=[1, 4]),
                nn.GELU(),
                PyConv2d(in_channels=configs.d_model, out_channels=[32, 32], pyconv_kernels=[3, 5],
                         pyconv_groups=[1, 4])
            )
        elif configs.conv == 'RFAConv':
            self.conv = nn.Sequential(
                RFAConv(in_channel=configs.d_model, out_channel=configs.d_ff, kernel_size=3, stride=1),
            )
        elif configs.conv == 'RFCAConv':
            self.conv = nn.Sequential(
                RFCAConv(inp=configs.d_model, oup=configs.d_ff, kernel_size=3, stride=1),
            )
        elif configs.conv == 'RFCBAMConv':
            self.conv = nn.Sequential(
                RFCBAMConv(in_channel=configs.d_model, out_channel=configs.d_ff, kernel_size=3, stride=1),
                nn.GELU(),
                RFCBAMConv(in_channel=configs.d_ff, out_channel=configs.d_model, kernel_size=3, stride=1)
            )
        elif configs.conv == 'SPConv':
            self.conv = nn.Sequential(
                SPConv_3x3(configs.d_model, configs.d_ff),
                nn.GELU(),
                SPConv_3x3(configs.d_ff, configs.d_model)
            )
        elif configs.conv == 'wtconv2d':
            self.conv = nn.Sequential(
                DepthwiseSeparableConvWithWTConv2d(in_channels=configs.d_model, out_channels=configs.d_ff),
            )
        elif configs.conv == 'PKINet':
            self.conv = nn.Sequential(
                InceptionBottleneck(in_channels=configs.d_model, out_channels=configs.d_ff,
                                    kernel_sizes=(3, 5, 7, 9, 11)),
                nn.GELU(),
                InceptionBottleneck(in_channels=configs.d_ff, out_channels=configs.d_model,
                                    kernel_sizes=(3, 5, 7, 9, 11)),
            )
        elif configs.conv == 'EMCAD':
            self.Spatial_attention = SAB()
            self.Channel_attention = CAB(in_channels=configs.d_model)
            self.conv = nn.Sequential(
                MSCB(in_channels=configs.d_model, out_channels=configs.d_model, stride=1,
                     kernel_sizes=[1, 3, 5], expansion_factor=2,
                     dw_parallel=True, add=True, activation='relu6'),
                nn.GELU(),
                MSCB(in_channels=configs.d_model, out_channels=configs.d_model, stride=1,
                     kernel_sizes=[1, 3, 5], expansion_factor=2,
                     dw_parallel=True, add=True, activation='relu6')
            )
        elif configs.conv == 'MogaBlock':
            self.conv = MultiOrderGatedAggregation(embed_dims=configs.d_model)
        elif configs.conv == 'IDC':
            self.conv = nn.Sequential(
                InceptionDWConv2d(configs.d_model),
                nn.GELU(),
                InceptionDWConv2d(configs.d_model),
            )
        elif configs.conv == 'DEConv':
            self.conv = nn.Sequential(
                DEConv(dim=configs.d_model),
                nn.GELU(),
                DEConv(dim=configs.d_model),
            )

        # time series conv
        self.time_series_conv = nn.ModuleList()
        for i in range(self.k):
            if configs.time_series == 'ScaleGraph':
                self.time_series_conv.append(
                    MultiGraphBlock(configs.c_out, configs.d_model, configs.conv_channel, configs.skip_channel,
                                    configs.gcn_depth, configs.dropout, configs.propalpha, configs.seq_len,
                                    configs.node_dim)
                )
            elif configs.time_series == 'MSTC':
                self.time_series_conv.append(
                    MultiScale_TemporalConv(in_channels=configs.d_model,
                                            kernel_size=3,
                                            stride=1,
                                            dilations=[1, 2, 3, 4],
                                            residual=True,
                                            residual_kernel_size=1)
                )

        # fusion
        if configs.fusion == 'CPAM':
            self.fusion = CPAM(ch=configs.d_model)
        elif configs.fusion == 'DFF':
            self.fusion = DFF(dim=configs.d_model)
        elif configs.fusion == 'MDFM':
            self.fusion = MDFM(in_d=configs.d_model, out_d=configs.d_ff)
        elif configs.fusion == 'MSAF':
            self.fusion = MSAF(channels=configs.d_model)
        elif configs.fusion == 'SDM':
            self.fusion = SDM(in_channel=configs.d_model, guidance_channels=configs.d_ff)
        elif configs.fusion == 'SFFusion':
            self.fusion = SqueezeAndExciteFusionAdd(channels_in=configs.d_model)
        elif configs.fusion == 'TIF':
            self.fusion = TIF(dim_s=configs.d_model, dim_l=configs.d_ff)
        elif configs.fusion == 'MSTF':
            self.fusion = MSTF(in_channels=configs.d_model)
        elif configs.fusion == 'MFEBlock':
            self.fusion = MFEblock(in_channels=configs.d_model, atrous_rates=[2, 4, 8])
        elif configs.fusion == 'OSRAttention':
            self.fusion = OSRAttention(dim=configs.d_model)
        elif configs.fusion == 'MSAA':
            self.fusion = MSAA(in_channels=3 * configs.d_model, out_channels=configs.d_model)
        elif configs.fusion == 'TFF':
            self.fusion = TFF(in_channel=configs.d_model, out_channel=configs.d_model)
        elif configs.fusion == 'MSTC':
            self.fusion = MultiScale_TemporalConv(in_channels=configs.d_model,
                                                  kernel_size=3,
                                                  stride=1,
                                                  dilations=[1, 2, 3, 4],
                                                  residual=True,
                                                  residual_kernel_size=1)
        elif configs.fusion == 'CAFM':
            self.fusion = CAFM()


        if configs.time_attention == 'CT_MSA':
            self.time_attention = nn.ModuleList()
            for i in range(self.k):
                # 计算不同的block中的窗口尺寸, 以seq_len=24, blocks=4为例: --> 1th: b=0, w_s=24/8=3;   2th:  b=1, w_s=24/4=6;   3th:  b=2, w_s=24/2=12;   4th:  b=3, w_s=24/1=24
                # 计算不同的block中的窗口尺寸, 以seq_len=8, blocks=3为例: --> 1th: b=0, w_s=8/4=2;   2th:  b=1, w_s=8/2=4;   3th:  b=2, w_s=8/1=8;
                window_size = configs.seq_len // 2 ** (self.k - i - 1)
                self.time_attention.append(CT_MSA(dim=configs.d_model,
                                            depth=1,
                                            heads=8,
                                            window_size=window_size,
                                            mlp_dim=configs.d_model * 2,
                                            num_time=configs.seq_len, device=None))
        elif configs.time_attention == 'TASA':
            self.time_attention = Trend_aware_attention(K=8, d=8, kernel_size=3)
        elif configs.time_attention == 'M_GTU':
            self.time_attention = Multi_GTU(num_of_timesteps=configs.seq_len, in_channels=configs.d_model, time_strides=1, kernel_size=[3,5,7], pool=True)
        elif configs.time_attention == 'CPCA':
            self.time_attention = CPCABlock(in_channels=configs.d_model, out_channels=configs.d_model, channelAttention_reduce=4)
        elif configs.time_attention == 'OSRAttention':
            self.time_attention = OSRAttention(dim=configs.d_model)
        elif configs.time_attention == 'STAR':
            self.time_attention = STAR(d_series=configs.seq_len, d_core=configs.d_model)
        elif configs.time_attention == 'ModernTCN':
            self.time_attention = Stage(ffn_ratio=2, num_blocks=1, large_size=51, small_size=5, dmodel=configs.d_model, dw_model=configs.d_model, nvars=configs.top_k)
            self.GTU = Multi_GTU(num_of_timesteps=configs.seq_len, in_channels=configs.d_model,
                                            time_strides=1, kernel_size=[3, 5, 7], pool=True)

    def forward(self, x):
        x_origin = x
        B, T, N = x.size()

        scale_list, scale_weight = FFT_for_Period(x, self.k)
        res = []
        for i in range(self.k):
            scale = scale_list[i]

            # conv
            # padding
            if (self.seq_len + self.pred_len) % scale != 0:
                length = (
                                 ((self.seq_len + self.pred_len) // scale) + 1) * scale
                padding = torch.zeros([x.shape[0], (length - (self.seq_len + self.pred_len)), x.shape[2]]).to(x.device)
                out = torch.cat([x, padding], dim=1)
            else:
                length = (self.seq_len + self.pred_len)
                out = x
            # reshape
            conv_out = out.reshape(B, length // scale, scale,
                                   N).permute(0, 3, 1, 2).contiguous()

            # 2D conv: from 1d Variation to 2d Variation
            if self.configs.conv == 'EMCAD':
                # Multi-scale convolutional attention module (MSCAM)
                channel_out = self.Channel_attention(conv_out) * conv_out  # 首先执行通道注意力
                spatial_out = self.Spatial_attention(channel_out) * channel_out  # 其次执行空间注意力
                conv_out = self.conv(spatial_out)  # 最后执行多尺度卷积块
            else:
                conv_out = self.conv(conv_out)

            # time series conv
            if self.configs.time_series == 'ScaleGraph':
                x = self.time_series_conv[i](x)
            elif self.configs.time_series == 'MSTC':
                x_reshaped = x.reshape(B, N, T, 1)
                x_out = self.time_series_conv[i](x_reshaped)
                x = x_out.reshape(B, T, N)

            # paddng
            if (self.seq_len) % scale != 0:
                length = (((self.seq_len) // scale) + 1) * scale
                padding = torch.zeros([x.shape[0], (length - (self.seq_len)), x.shape[2]]).to(x.device)
                out = torch.cat([x, padding], dim=1)
            else:
                length = self.seq_len
                out = x
            time_series_out = out.reshape(B, length // scale, scale, N).permute(0, 3, 1, 2).contiguous()

            # fusion
            if self.configs.fusion == 'CPAM':
                inputs = [conv_out, time_series_out]
                out = self.fusion(inputs)
            elif self.configs.fusion == 'DFF':
                out = self.fusion(conv_out, time_series_out)
            elif self.configs.fusion == 'MDFM':
                out = self.fusion(conv_out, time_series_out)
            elif self.configs.fusion == 'MSAF':
                out = self.fusion(conv_out, time_series_out)
            elif self.configs.fusion == 'SDM':
                out = self.fusion(conv_out, time_series_out)
            elif self.configs.fusion == 'SFFusion':
                out = self.fusion(conv_out, time_series_out)
            elif self.configs.fusion == 'TIF':
                out = self.fusion(conv_out, time_series_out)
            elif self.configs.fusion == 'MSTF':
                channel_out = channel_out.permute(0, 3, 2, 1)
                spatial_out = spatial_out.permute(0, 3, 2, 1)
                conv_out = conv_out.permute(0, 3, 2, 1)
                time_series_out = time_series_out.permute(0, 3, 2, 1)
                out = self.fusion(channel_out, spatial_out, conv_out, time_series_out)
                out = out.permute(0, 3, 2, 1)
            elif self.configs.fusion == 'MFEblock':
                out = conv_out + time_series_out
                out = self.fusion(out)
            elif self.configs.fusion == 'OSRAttention':
                out = conv_out + time_series_out
                out = self.fusion(out)
            elif self.configs.fusion == 'MSAA':
                combined_out = channel_out + spatial_out
                out = self.fusion(combined_out, conv_out, time_series_out)
            elif self.configs.fusion == 'TFF':
                out = self.fusion(conv_out, time_series_out)
            elif self.configs.fusion == 'MSTC':
                out = conv_out + time_series_out
                out_reshaped = out.permute(0, 1, 3, 2)
                out = self.fusion(out_reshaped)
                out = out.permute(0, 1, 3, 2)
            elif self.configs.fusion == 'CAFM':
                result1, result2 = self.fusion(conv_out, time_series_out)
                result = result1 + result2
                batch_size, channel, height, width = conv_out.shape
                out = result.permute(0, 2, 1).reshape(batch_size, channel, height, width)
            else:
                out = conv_out + time_series_out

            # time attention
            if self.configs.time_attention == 'CT_MSA':
                out = self.time_attention[i](out)
            elif self.configs.time_attention == 'TASA':
                out = out.permute(0, 3, 2, 1)
                out = self.time_attention(out)
                out = out.permute(0, 3, 2, 1)
            elif self.configs.time_attention == 'CPCA':
                out = self.time_attention(out)
            elif self.configs.time_attention == 'OSRAttention':
                out = self.time_attention(out)


            # reshape back
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            out = out[:, :self.seq_len, :]
            if self.configs.time_attention == 'STAR':
                out_reshaped = out.permute(0, 2, 1)
                out = self.time_attention(out_reshaped)
                out = out.permute(0, 2, 1)

            res.append(out)

        res = torch.stack(res, dim=-1) # (128, 100, 64, 5)
        if self.configs.time_attention == 'ModernTCN':
            res_reshaped = res.permute(0, 3, 2, 1)
            res = self.time_attention(res_reshaped)
            res = res.permute(0, 3, 2, 1)

            res_reshaped = res.permute(0, 2, 3, 1)
            res = self.GTU(res_reshaped)
            res = res.permute(0, 3, 1, 2)
        elif self.configs.time_attention == 'M_GTU':
            res_reshaped = res.permute(0, 2, 3, 1)
            res = self.time_attention(res_reshaped)
            res = res.permute(0, 3, 1, 2)

        # adaptive aggregation
        scale_weight = F.softmax(scale_weight, dim=1)
        scale_weight = scale_weight.unsqueeze(1).unsqueeze(1).repeat(1, T, N, 1)
        res = torch.sum(res * scale_weight, -1)

        # residual connection
        res = res + x_origin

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
        self.model = nn.ModuleList([TimesBlock(configs)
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
