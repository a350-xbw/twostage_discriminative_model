# Copyright 2024 LY Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The UNIVERSE score module

Author: Robin Scheibler (@fakufaku)
"""
import ast
import torch
from hydra.utils import instantiate

from .blocks_customizedlookahead import ConvBlock, PReLU_Conv, cond_weight_norm, CplxLinear, CplxConv2d, ChannelMixingModule
from .sigma_block import SigmaBlock, SimpleTimeEmbedding

EPSILON = torch.finfo(torch.float32).eps

class SC_Proj_PReLU(torch.nn.Module):
    def __init__(self, sc_proj):
        super().__init__()
        self.sc_proj = sc_proj
        self.prelu = torch.nn.PReLU()

    def forward(self, input1, input2):
        x = self.sc_proj(input1, input2)
        return self.prelu(x)

class ScoreEncoder(torch.nn.Module):
    def __init__(
        self,
        convblock_channel,
        convblock_kernel,
        convblock_stride,
        convblock_timepadding,
        noise_cond_dim,
        with_gru_residual=False,
        act_type="prelu",
        use_weight_norm=False,
        seq_model="gru",
        use_antialiasing=False,
        apply_cplx_kernel=False,
        with_extra_conv_block=False,
        gru_freq_bins=9,
    ):
        super().__init__()

        self.extra_conv_block = with_extra_conv_block
        self.apply_cplx_kernel = apply_cplx_kernel
        self.convblock_channel = convblock_channel
        self.gru_freq_bins = gru_freq_bins

        self.ds_modules = torch.nn.ModuleList(
            [
                ConvBlock(
                    convblock_channel[i],
                    convblock_channel[i+1],
                    convblock_kernel,
                    convblock_stride,
                    convblock_timepadding[i],
                    rate_change_dir="down",
                    act_type=act_type,
                    use_weight_norm=use_weight_norm,
                    antialiasing=use_antialiasing,
                    apply_cplx_kernel=apply_cplx_kernel,
                )
                for i, r in enumerate(convblock_channel[:-1])
            ]
        )

        self.cond_proj = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                cond_weight_norm(
                    torch.nn.Linear(noise_cond_dim, convblock_channel[i]*4 if apply_cplx_kernel else convblock_channel[i]*2),
                    use=use_weight_norm,
                ),
                torch.nn.PReLU()
                )
                for i in range(len(convblock_channel))
            ]
        )

        if self.extra_conv_block:
            self.ds_modules.append(
                ConvBlock(
                    convblock_channel[-1],
                    convblock_channel[-1],
                    act_type=act_type,
                    use_weight_norm=use_weight_norm,
                    antialiasing=use_antialiasing,
                    apply_cplx_kernel=apply_cplx_kernel
                )
            )
            self.cond_proj.append(
                torch.nn.Sequential(
                cond_weight_norm(
                    torch.nn.Linear(noise_cond_dim, convblock_channel[-1]*4 if apply_cplx_kernel else convblock_channel[-1]*2),
                    use=use_weight_norm,
                ),
                torch.nn.PReLU()
                )
            )

        oc = convblock_channel[-1] * self.gru_freq_bins
        self.seq_model = seq_model
        if seq_model == "gru":
            if apply_cplx_kernel:
                self.gru_r = torch.nn.GRU(
                    oc,
                    oc // 2,
                    num_layers=2,
                    bidirectional=True if not causal else False,
                    batch_first=True,
                )
                self.gru_i = torch.nn.GRU(
                    oc,
                    oc // 2,
                    num_layers=2,
                    bidirectional=True if not causal else False,
                    batch_first=True,
                )
                self.linear = CplxLinear(oc if not causal else oc//2, oc)
            else:
                # self.gru = torch.nn.GRU(
                #     oc,
                #     500,
                #     num_layers=2,
                #     bidirectional=False,
                #     batch_first=True,
                # )
                # self.linear = torch.nn.Linear(500, oc)
                self.gru = torch.nn.GRU(
                    oc,
                    oc//2,
                    num_layers=2,
                    bidirectional=True,
                    batch_first=True,
                )
                self.linear = torch.nn.Linear(oc, oc)
                # ###dp-rnn
                # self.cmm = ChannelMixingModule(convblock_channel[-1])
                # self.gru_f = torch.nn.GRU(
                #     convblock_channel[-1],
                #     convblock_channel[-1]//2,
                #     num_layers=2,
                #     bidirectional=True,
                #     batch_first=True,
                # )
                # self.prelu3 = torch.nn.PReLU()
                # ###
                # ###dp-rnn in the middle of the encoder, with higher dimension
                # self.gru_f = torch.nn.GRU(
                #     convblock_channel[1],
                #     convblock_channel[1]//2,
                #     num_layers=2,
                #     bidirectional=True,
                #     batch_first=True,
                # )
                # self.prelu3 = torch.nn.PReLU()
                # ###
            self.prelu1 = torch.nn.PReLU()
            self.prelu2 = torch.nn.PReLU()
        elif seq_model == "none":
            pass
        else:
            raise ValueError("Values for 'seq_model' can be gru|attention|none")

    def forward(self, x, noise_cond, apply_cplx_multiply=False):
        residuals = []
        lengths = []
        for idx, (ds, lin) in enumerate(zip(self.ds_modules, self.cond_proj)):
            if noise_cond is not None:
                nc = lin(noise_cond)
                if self.apply_cplx_kernel:
                    nc = nc.chunk(2, -1)
                    nc = torch.stack(nc, 1)
            # if noise_cond is not None:
            #     nc = noise_cond[idx]
            else:
                nc = None
            lengths.append([x.shape[-2], x.shape[-1]])
            x, res, _ = ds(x, noise_cond=nc, apply_cplx_multiply=apply_cplx_multiply)
            if x.shape[-2] % 2 != 0 and idx < len(self.convblock_channel) - 2:
                x = torch.nn.functional.pad(x, (0, 0, 0, 1))
            ###dp-rnn in the middle of the encoder, with higher dimension
            # if idx == 1:
            #     res_B, res_C, res_F, res_T = res.shape
            #     res = res.permute(0,3,2,1).contiguous().view(res_B*res_T,res_F,res_C)
            #     res = self.gru_f(res)[0]
            #     res = res.view(res_B,res_T,res_F,res_C).permute(0,3,2,1)
            ###
            residuals.append(res)

        if self.seq_model == "gru":
            if self.apply_cplx_kernel:
                B, ri, C, F, T = x.shape
                out = x.contiguous().view([B,ri,C*F,T])
                out = out.transpose(2, 3)
                if apply_cplx_multiply:
                    out_r = self.gru_r(out[:,0])[0]-self.gru_i(out[:,1])[0]
                    out_i = self.gru_r(out[:,1])[0]+self.gru_i(out[:,0])[0]
                    out = torch.stack([out_r, out_i], 1)
                else:
                    out_r = self.gru_r(out[:,0])[0]
                    out_i = self.gru_i(out[:,1])[0]
                    out = torch.stack([out_r, out_i], 1)
                out = self.prelu1(out)
                out = self.linear(out)
                out = self.prelu2(out)
                out = out.transpose(2,3)
                out = out.contiguous().view([B,ri,C,F,T])
            else:
                # B, C, F, T = x.shape
                # gru_input = x.clone()
                # out = x.contiguous().view([B,C*F,T])
                B, C, Freq_in, T = x.shape
                x_gru = torch.nn.functional.interpolate(
                    x,
                    size=(self.gru_freq_bins, T),
                    mode="bilinear",
                    align_corners=False,
                )
                out = x_gru.contiguous().view([B, C * self.gru_freq_bins, T])

                out = out.transpose(1,2)
                out = self.gru(out)[0]
                out = self.prelu1(out)
                out = self.linear(out)
                out = self.prelu2(out)
                out = out.transpose(1,2)
                out = out.contiguous().view([B, C, self.gru_freq_bins, T])
                if out.shape[2] != Freq_in:
                    out = torch.nn.functional.interpolate(
                        out,
                        size=(Freq_in, T),
                        mode="bilinear",
                        align_corners=False,
                    )
                # ###dp-rnn
                # out = out + gru_input
                # out = self.cmm(out) + out
                # cmmout = out.clone()
                # out = out.permute(0,3,2,1).contiguous().view([B*T,F,C])
                # out = self.gru_f(out)[0]
                # out = out.contiguous().view([B,T,F,C]).permute(0,3,2,1)
                # out = self.prelu3(out) + cmmout
                # ###
        else:
            raise ValueError("Values for 'seq_model' can be gru|attention")

        # return the residuals in reverse order to make it easy to use them in
        # the decoder
        # return x, residuals[::-1], lengths[::-1]
        return out, residuals[::-1], lengths[::-1]

    def forward_stream(self, x, noise_cond, apply_cplx_multiply=False, h_gru=None):
        residuals = []
        lengths = []
        for idx, (ds, lin) in enumerate(zip(self.ds_modules, self.cond_proj)):
            if noise_cond is not None:
                nc = lin(noise_cond)
                if self.apply_cplx_kernel:
                    nc = nc.chunk(2, -1)
                    nc = torch.stack(nc, 1)
            # if noise_cond is not None:
            #     nc = noise_cond[idx]
            else:
                nc = None
            lengths.append([x.shape[-2], x.shape[-1]])
            x, res, _ = ds.forward_stream(x, noise_cond=nc, apply_cplx_multiply=apply_cplx_multiply)
            if x.shape[-2] % 2 != 0 and idx < len(self.convblock_channel) - 2:
                x = torch.nn.functional.pad(x, (0, 0, 0, 1))
            residuals.append(res)

        if self.seq_model == "gru":
            if self.apply_cplx_kernel:
                B, ri, C, F, T = x.shape
                out = x.contiguous().view([B,ri,C*F,T])
                out = out.transpose(2, 3)
                if apply_cplx_multiply:
                    out_r = self.gru_r(out[:,0])[0]-self.gru_i(out[:,1])[0]
                    out_i = self.gru_r(out[:,1])[0]+self.gru_i(out[:,0])[0]
                    out = torch.stack([out_r, out_i], 1)
                else:
                    out_r = self.gru_r(out[:,0])[0]
                    out_i = self.gru_i(out[:,1])[0]
                    out = torch.stack([out_r, out_i], 1)
                out = self.prelu1(out)
                out = self.linear(out)
                out = self.prelu2(out)
                out = out.transpose(2,3)
                out = out.contiguous().view([B,ri,C,F,T])
            else:
                # B, C, F, T = x.shape
                # out = x.contiguous().view([B,C*F,T])
                B, C, Freq_in, T = x.shape
                x_gru = torch.nn.functional.interpolate(
                    x,
                    size=(self.gru_freq_bins, T),
                    mode="bilinear",
                    align_corners=False,
                )
                out = x_gru.contiguous().view([B, C * self.gru_freq_bins, T])
                out = out.transpose(1,2)
                out, h_gru = self.gru(out, h_gru)
                # out = self.layernorm(out)
                out = self.prelu1(out)
                out = self.linear(out)
                out = self.prelu2(out)
                out = out.transpose(1,2)
                out = out.contiguous().view([B, C, self.gru_freq_bins, T])
                if out.shape[2] != Freq_in:
                    out = torch.nn.functional.interpolate(
                        out,
                        size=(Freq_in, T),
                        mode="bilinear",
                        align_corners=False,
                    )
        else:
            raise ValueError("Values for 'seq_model' can be gru|attention")

        # return the residuals in reverse order to make it easy to use them in
        # the decoder
        # return x, residuals[::-1], lengths[::-1]
        return out, residuals[::-1], lengths[::-1], h_gru

class ScoreDecoder(torch.nn.Module):
    def __init__(
        self,
        convblock_channel,
        convblock_kernel,
        convblock_stride,
        convblock_timepadding,
        noise_cond_dim,
        act_type="prelu",
        use_weight_norm=False,
        use_antialiasing=False,
        apply_cplx_kernel=False,
        with_extra_conv_block=False
    ):
        super().__init__()
        self.extra_conv_block = with_extra_conv_block
        self.apply_cplx_kernel = apply_cplx_kernel
        self.up_modules = torch.nn.ModuleList()
        self.noise_cond_proj = torch.nn.ModuleList()
        self.signal_cond_proj = torch.nn.ModuleList()
        self.convblock_channel = convblock_channel

        if self.extra_conv_block:
            # adds extra input block with constant channels
            self.up_modules.append(
                ConvBlock(
                    convblock_channel[0],
                    convblock_channel[0],
                    act_type=act_type,
                    use_weight_norm=use_weight_norm,
                    antialiasing=use_antialiasing,
                    apply_cplx_kernel=apply_cplx_kernel
                )
            )
            self.noise_cond_proj.append(
                torch.nn.Sequential(
                    cond_weight_norm(
                        torch.nn.Linear(noise_cond_dim, convblock_channel[0] * 4 if apply_cplx_kernel else convblock_channel[0] * 2),
                        use=use_weight_norm,
                    ),
                    torch.nn.PReLU()
                    )
                )

            if apply_cplx_kernel:
                sc_proj = CplxConv2d(convblock_channel[0], convblock_channel[0], kernel_size=(1,1))
                sc_proj.conv2d_real = cond_weight_norm(sc_proj.conv2d_real, use=use_weight_norm)
                sc_proj.conv2d_imag = cond_weight_norm(sc_proj.conv2d_imag, use=use_weight_norm)
                self.signal_cond_proj.append(
                    SC_Proj_PReLU(sc_proj)
                )
            else:
                self.signal_cond_proj.append(
                    torch.nn.Sequential(
                    cond_weight_norm(
                        torch.nn.Conv2d(convblock_channel[0], convblock_channel[0], kernel_size=(1,1)),
                        use=use_weight_norm,
                    ),
                    torch.nn.PReLU()
                    )
                )

        for i in range(len(convblock_channel)-1):
            self.up_modules.append(
                ConvBlock(
                    convblock_channel[i],
                    convblock_channel[i+1],
                    convblock_kernel,
                    convblock_stride,
                    convblock_timepadding[i],
                    rate_change_dir="up",
                    act_type=act_type,
                    use_weight_norm=use_weight_norm,
                    antialiasing=use_antialiasing,
                    apply_cplx_kernel=apply_cplx_kernel
                )
            )
            self.noise_cond_proj.append(
                    torch.nn.Sequential(
                    cond_weight_norm(
                        torch.nn.Linear(noise_cond_dim, convblock_channel[i+1] * 4 if apply_cplx_kernel else convblock_channel[i+1] * 2),
                        use=use_weight_norm,
                    ),
                    torch.nn.PReLU()
                    )
                )
            if apply_cplx_kernel:
                sc_proj = CplxConv2d(convblock_channel[i+1], convblock_channel[i+1], kernel_size=(1,1))
                sc_proj.conv2d_real = cond_weight_norm(sc_proj.conv2d_real, use=use_weight_norm)
                sc_proj.conv2d_imag = cond_weight_norm(sc_proj.conv2d_imag, use=use_weight_norm)
                self.signal_cond_proj.append(
                    SC_Proj_PReLU(sc_proj)
                )

            else:
                self.signal_cond_proj.append(
                    torch.nn.Sequential(
                    cond_weight_norm(
                        torch.nn.Conv2d(convblock_channel[i+1], convblock_channel[i+1], kernel_size=(1,1)),
                        use=use_weight_norm,
                    ),
                    torch.nn.PReLU()
                    )
                )
    
    def forward(self, x, noise_cond, input_cond, residuals, lengths, apply_cplx_multiply):
        for idx, (up, n_lin, s_lin, cond, res, length) in enumerate(
            zip(
                self.up_modules,
                self.noise_cond_proj,
                self.signal_cond_proj,
                input_cond,
                residuals,
                lengths,
            )
        ):
            if noise_cond is not None:
                nc = n_lin(noise_cond)
                if self.apply_cplx_kernel:
                    nc = nc.chunk(2, -1)
                    nc = torch.stack(nc, 1)
            # if noise_cond is not None:
                # nc = noise_cond[idx]
            else:
                nc = None
            if self.apply_cplx_kernel and len(cond.shape) != 5:
                cond = torch.stack([cond, cond], 1)
            if cond is not None:
                sc = s_lin(cond, apply_cplx_multiply) if self.apply_cplx_kernel else s_lin(cond)
            else:
                sc = None
            if sc is not None and sc.shape[-2] != x.shape[-2]:
                sc = torch.nn.functional.interpolate(
                    sc,
                    size=(x.shape[-2], sc.shape[-1]),
                    mode="bilinear",
                    align_corners=False,
                )
            x, *_ = up(x, noise_cond=nc, input_cond=sc, res=res, apply_cplx_multiply=apply_cplx_multiply)
            if idx > 0 and idx < 4:
                x = x[:, :, :x.shape[2]-1]
        return x

    def forward_stream(self, x, noise_cond, input_cond, residuals, lengths, apply_cplx_multiply):
        for idx, (up, n_lin, s_lin, cond, res, length) in enumerate(
            zip(
                self.up_modules,
                self.noise_cond_proj,
                self.signal_cond_proj,
                input_cond,
                residuals,
                lengths,
            )
        ):
            if noise_cond is not None:
                nc = n_lin(noise_cond)
                if self.apply_cplx_kernel:
                    nc = nc.chunk(2, -1)
                    nc = torch.stack(nc, 1)
            # if noise_cond is not None:
                # nc = noise_cond[idx]
            else:
                nc = None
            if self.apply_cplx_kernel and len(cond.shape) != 5:
                cond = torch.stack([cond, cond], 1)
            if cond is not None:
                sc = s_lin(cond, apply_cplx_multiply) if self.apply_cplx_kernel else s_lin(cond)
            else:
                sc = None
            if sc is not None and sc.shape[-2] != x.shape[-2]:
                sc = torch.nn.functional.interpolate(
                    sc,
                    size=(x.shape[-2], sc.shape[-1]),
                    mode="bilinear",
                    align_corners=False,
                )
            x, *_ = up.forward_stream(x, noise_cond=nc, input_cond=sc, res=res, apply_cplx_multiply=apply_cplx_multiply)
            if idx > 0 and idx < 4:
                x = x[:, :, :x.shape[2]-1]
        return x


class ScoreNetwork(torch.nn.Module):
    def __init__(
        self,
        input_conv_channel=8,
        input_conv_kernel_size=(4,5), # (F,T)
        input_conv_stride=(2,1),
        input_conv_timepadding=(1,2),
        output_conv_timepadding=(1,2),
        convblock_kernel_size=(4,3),
        convblock_stride=(2,1),
        convblock_channel=[16,32,64,64],
        encoder_convblock_timepadding=(1,1),
        decoder_convblock_timepadding=(1,1),
        with_extra_conv_block=True,
        encoder_gru_residual=True,
        encoder_act_type="prelu",
        decoder_act_type="prelu",
        use_weight_norm=True,
        seq_model="gru",
        use_antialiasing=False,
        encoder_apply_cplx_kernel=False,
        encoder_apply_cplx_multiply=False,
        decoder_apply_cplx_kernel=False,
        decoder_apply_cplx_multiply=False,
        time_embedding=None,
        noise_cond_dim=512,
        bottleneck_freq_bins=25,
    ):
        super().__init__()
        input_conv_kernel_size = ast.literal_eval(input_conv_kernel_size)
        input_conv_stride = ast.literal_eval(input_conv_stride)
        input_conv_timepadding = ast.literal_eval(input_conv_timepadding)
        output_conv_timepadding = ast.literal_eval(output_conv_timepadding)
        convblock_kernel_size = ast.literal_eval(convblock_kernel_size)
        convblock_stride = ast.literal_eval(convblock_stride)
        encoder_convblock_timepadding = ast.literal_eval(encoder_convblock_timepadding)
        decoder_convblock_timepadding = ast.literal_eval(decoder_convblock_timepadding)

        if time_embedding == "simple":
            self.sigma_block = SimpleTimeEmbedding(n_dim=noise_cond_dim)
        elif time_embedding == "sigmablock":
            self.sigma_block = SigmaBlock(n_dim=noise_cond_dim)

        self.input_conv = PReLU_Conv(
                                    1 if encoder_apply_cplx_kernel else 2, 
                                    input_conv_channel, 
                                    kernel_size=input_conv_kernel_size, 
                                    stride=input_conv_stride, 
                                    timepadding=input_conv_timepadding,
                                    use_transpose=False,
                                    act_type=encoder_act_type,
                                    use_weight_norm=use_weight_norm,
                                    apply_cplx_kernel=encoder_apply_cplx_kernel
                                    )

        self.output_conv = PReLU_Conv(
                                    input_conv_channel, 
                                    1 if encoder_apply_cplx_kernel else 2, 
                                    kernel_size=input_conv_kernel_size, 
                                    stride=input_conv_stride, 
                                    timepadding=output_conv_timepadding,
                                    use_transpose=True,
                                    act_type=decoder_act_type,
                                    use_weight_norm=use_weight_norm,
                                    apply_cplx_kernel=decoder_apply_cplx_kernel,
                                    apply_layer_norm=False,
                                    apply_act=False
                                    ) 
        
        convblock_channel = [input_conv_channel] + convblock_channel
        self.encoder = ScoreEncoder(
            convblock_channel,
            convblock_kernel_size,
            convblock_stride,
            encoder_convblock_timepadding,
            with_gru_residual=encoder_gru_residual,
            with_extra_conv_block=with_extra_conv_block,
            act_type=encoder_act_type,
            use_weight_norm=use_weight_norm,
            seq_model=seq_model,
            use_antialiasing=False,
            apply_cplx_kernel=encoder_apply_cplx_kernel,
            noise_cond_dim=noise_cond_dim,
            gru_freq_bins=bottleneck_freq_bins,
        )
        self.decoder = ScoreDecoder(
            convblock_channel[::-1],
            convblock_kernel_size,
            convblock_stride,
            decoder_convblock_timepadding,
            with_extra_conv_block=with_extra_conv_block,
            act_type=decoder_act_type,
            use_weight_norm=use_weight_norm,
            use_antialiasing=use_antialiasing,
            apply_cplx_kernel=decoder_apply_cplx_kernel,
            noise_cond_dim=noise_cond_dim,
        )
        self.encoder_apply_cplx_kernel = encoder_apply_cplx_kernel
        self.encoder_apply_cplx_multiply = encoder_apply_cplx_multiply
        self.decoder_apply_cplx_kernel = decoder_apply_cplx_kernel
        self.decoder_apply_cplx_multiply = decoder_apply_cplx_multiply

        # self.sigmalinear = torch.nn.Linear(257 ,512)

    def forward(self, x, sigma, cond):
        origin_input = x
        B, F, T = x.shape[0], x.shape[3], x.shape[4]

        input_mag = (x[:,0]**2 + x[:,1]**2) ** 0.5
        input_phase = torch.atan2(x[:,1], x[:,0])

        if not self.encoder_apply_cplx_kernel:
            x = x.squeeze(2) # [B, 2, F, T]

        x = torch.nn.functional.pad(x, (0, 0, 3, 0))
        # g = self.sigma_block(torch.log10(sigma))
        g = self.sigma_block(torch.log10(sigma.clamp(min=1e-5))) # Schroedinge Bridge 

        # g = self.sigma_block(sigma.clamp(min=1e-5)) # 针对fm的时间嵌入
        
        ################ original SB
        # sigma = sigma[:, 1:].transpose(1,2)
        # g = self.sigma_block(sigma)
        ################
        # g = None
        ################
        # g = sigma
        ################ 1dim or 257dim learnable wx,wy and sigma
        # sigma = sigma.unsqueeze(0).expand(B, sigma.shape[-1]) # for only learnable parameter sigma
        # g = torch.nn.functional.sigmoid(self.sigmalinear(sigma))
        ################
        ################ learn wx,wy and sigma from noisy and condout 1dim
        # sigma = torch.mean(sigma, -1, keepdim=True) # for sigma estimated from noisy and enh speech
        # g = torch.nn.functional.sigmoid(self.sigmalinear(sigma)) # B,2F
        ################
        ################ learn wx,wy and sigma from noisy and condout 257dim
        # sigma = torch.mean(sigma, -1, keepdim=False) # for sigma estimated from noisy and enh speech
        # g = torch.nn.functional.sigmoid(self.sigmalinear(sigma)) # B,2F
        ################
        x = self.input_conv(x, apply_cplx_multiply=self.encoder_apply_cplx_multiply)
        h, residuals, lengths = self.encoder(x, noise_cond=g, apply_cplx_multiply=self.encoder_apply_cplx_multiply) # g[:5]
        s = self.decoder(h, noise_cond=g, input_cond=cond, residuals=residuals, lengths=lengths, apply_cplx_multiply=self.decoder_apply_cplx_multiply) #g[5:]  
        s = self.output_conv(s, apply_cplx_multiply=self.decoder_apply_cplx_multiply)
        if not self.encoder_apply_cplx_kernel:
            s = s.unsqueeze(2) # [B, 2, 1, F, T]

        # Remove the +3 frequency padding and force output back to input STFT size.
        # For 48 kHz with n_fft=1536, input_mag should be [B, 1, 769, T].
        # s = s[:, :, :, 3:]
        # s = s[:, :, :, :input_mag.shape[-2], :input_mag.shape[-1]]
        s = s[:, :, :, 3:]

        target_f = input_mag.shape[-2]
        target_t = input_mag.shape[-1]

        pad_f = max(0, target_f - s.shape[-2])
        pad_t = max(0, target_t - s.shape[-1])

        if pad_f > 0 or pad_t > 0:
            s = torch.nn.functional.pad(s, (0, pad_t, 0, pad_f))

        s = s[:, :, :, :target_f, :target_t]

        return s

    def forward_stream(self, x, sigma, cond, h_gru):
        origin_input = x
        B, F, T = x.shape[0], x.shape[3], x.shape[4]

        input_mag = (x[:,0]**2 + x[:,1]**2) ** 0.5
        input_phase = torch.atan2(x[:,1], x[:,0])

        if not self.encoder_apply_cplx_kernel:
            x = x.squeeze(2) # [B, 2, F, T]

        x = torch.nn.functional.pad(x, (0, 0, 3, 0))
        # g = self.sigma_block(torch.log10(sigma))
        ################ original SB
        # sigma = sigma[:, 1:].transpose(1,2)
        # g = self.sigma_block(sigma)
        ################
        # g = None
        ################
        # g = sigma
        ################ 1dim or 257dim learnable wx,wy and sigma
        # sigma = sigma.unsqueeze(0).expand(B, sigma.shape[-1]) # for only learnable parameter sigma
        # g = torch.nn.functional.sigmoid(self.sigmalinear(sigma))
        ################
        ################ learn wx,wy and sigma from noisy and condout 1dim
        # sigma = torch.mean(sigma, -1, keepdim=True) # for sigma estimated from noisy and enh speech
        # g = torch.nn.functional.sigmoid(self.sigmalinear(sigma)) # B,2F
        ################
        ################ learn wx,wy and sigma from noisy and condout 257dim
        # sigma = torch.mean(sigma, -1, keepdim=False) # for sigma estimated from noisy and enh speech
        # g = torch.nn.functional.sigmoid(self.sigmalinear(sigma)) # B,2F
        ################
        x = self.input_conv.forward_stream(x, apply_cplx_multiply=self.encoder_apply_cplx_multiply)
        h, residuals, lengths, h_gru = self.encoder.forward_stream(x, noise_cond=g, apply_cplx_multiply=self.encoder_apply_cplx_multiply, h_gru=h_gru) # g[:5]=
        s = self.decoder.forward_stream(h, noise_cond=g, input_cond=cond, residuals=residuals, lengths=lengths, apply_cplx_multiply=self.decoder_apply_cplx_multiply) #g[5:]
        s = self.output_conv.forward_stream(s, apply_cplx_multiply=self.decoder_apply_cplx_multiply)
        if not self.encoder_apply_cplx_kernel:
            s = s.unsqueeze(2) # [B, 2, 1, F, T]
        s = s[:,:,:,3:]
        return s, h_gru

if __name__ == "__main__":
    model = ScoreNetwork(input_conv_channel=8,
                            input_conv_kernel_size='(4,5)', # (F,T)
                            input_conv_stride='(2,1)',
                            input_conv_timepadding='(2,2)',
                            output_conv_timepadding='(2,2)',
                            convblock_kernel_size='(4,3)',
                            convblock_stride='(2,1)',
                            convblock_channel=[16,32,64,64],
                            encoder_convblock_timepadding='((1,1),(1,1),(1,1),(1,1))',
                            decoder_convblock_timepadding='((1,1),(1,1),(1,1),(1,1))',
                            with_extra_conv_block=True,
                            encoder_gru_residual=True,
                            encoder_act_type="prelu",
                            decoder_act_type="prelu",
                            use_weight_norm=True,
                            seq_model="gru",
                            use_antialiasing=False,
                            encoder_apply_cplx_kernel=False,
                            encoder_apply_cplx_multiply=False,
                            decoder_apply_cplx_kernel=False,
                            decoder_apply_cplx_multiply=False,
                            time_embedding="simple",
                        )
    # model = ScoreNetwork(input_conv_channel=16,
    #                         input_conv_kernel_size='(4,5)', # (F,T)
    #                         input_conv_stride='(2,1)',
    #                         input_conv_padding='(1,2)',
    #                         output_conv_padding='(1,2)',
    #                         convblock_kernel_size='(4,3)',
    #                         convblock_stride='(2,1)',
    #                         convblock_channel=[32,64,128,128],
    #                         encoder_convblock_padding='(1,1)',
    #                         decoder_convblock_padding='(1,1)',
    #                         with_extra_conv_block=True,
    #                         encoder_gru_residual=True,
    #                         encoder_act_type="prelu",
    #                         decoder_act_type="prelu",
    #                         use_weight_norm=False,
    #                         seq_model="gru",
    #                         use_antialiasing=False,
    #                         encoder_apply_cplx_kernel=False,
    #                         encoder_apply_cplx_multiply=False,
    #                         decoder_apply_cplx_kernel=False,
    #                         decoder_apply_cplx_multiply=False,
    #                         time_embedding="simple",
    #                         causal=False
    #                     )
    # model = ScoreNetwork(input_conv_channel=8,
    #                         input_conv_kernel_size='(4,5)', # (F,T)
    #                         input_conv_stride='(2,1)',
    #                         input_conv_padding='(1,0)',
    #                         output_conv_padding='(1,0)',
    #                         convblock_kernel_size='(4,3)',
    #                         convblock_stride='(2,1)',
    #                         convblock_channel=[16,32,64,64],
    #                         encoder_convblock_padding='(1,0)',
    #                         decoder_convblock_padding='(1,0)',
    #                         with_extra_conv_block=True,
    #                         encoder_gru_residual=True,
    #                         encoder_act_type="prelu",
    #                         decoder_act_type="prelu",
    #                         use_weight_norm=False,
    #                         seq_model="gru",
    #                         use_antialiasing=False,
    #                         encoder_apply_cplx_kernel=False,
    #                         encoder_apply_cplx_multiply=False,
    #                         decoder_apply_cplx_kernel=False,
    #                         decoder_apply_cplx_multiply=False,
    #                         time_embedding="sigmablock",
    #                         causal=True
    #                     )
    # model = ScoreNetwork(input_conv_channel=8,
    #                         input_conv_kernel_size='(4,1)', # (F,T)
    #                         input_conv_stride='(2,1)',
    #                         input_conv_padding='(1,0)',
    #                         output_conv_padding='(1,0)',
    #                         convblock_kernel_size='(4,1)',
    #                         convblock_stride='(2,1)',
    #                         convblock_channel=[16,32,64,64],
    #                         encoder_convblock_padding='(1,0)',
    #                         decoder_convblock_padding='(1,0)',
    #                         with_extra_conv_block=True,
    #                         encoder_gru_residual=True,
    #                         encoder_act_type="prelu",
    #                         decoder_act_type="prelu",
    #                         use_weight_norm=False,
    #                         seq_model="gru",
    #                         use_antialiasing=False,
    #                         encoder_apply_cplx_kernel=False,
    #                         encoder_apply_cplx_multiply=False,
    #                         decoder_apply_cplx_kernel=False,
    #                         decoder_apply_cplx_multiply=False,
    #                         time_embedding="simple",
    #                         causal=True
    #                     )
    total_params = sum(p.numel() for p in model.parameters())
    gru_params = sum(
        p.numel() for name, p in model.named_parameters() if "gru" in name.lower()
    )
    print(total_params, gru_params)
    
    x = torch.randn(1, 2, 1, 257, 122)
    sigma = torch.randn(1,257,122)
    cond = [torch.randn([1, 64, 9, 122]), torch.randn([1, 64, 18, 122]), torch.randn([1, 32, 34, 122]), torch.randn([1, 16, 66, 122]), torch.randn([1, 8, 130, 122])]
    score = model(x, sigma=sigma, cond=cond)
    # score = model(x)
    print(score.shape)
    # total_params = sum(p.numel() for p in model.parameters())
    # gru_params = sum(
    #     p.numel() for name, p in model.named_parameters() if "gru" not in name.lower()
    # )
    # from fvcore.nn import FlopCountAnalysis, parameter_count
    # flop_analysis = FlopCountAnalysis(model, inputs=(x, sigma, cond))
    # flops_per_module = flop_analysis.by_module()
    # for name, flops in flops_per_module.items():
    #     print(f"{name}: {flops} FLOPS")
    from torchinfo import summary
    summary(model, input_data=(x, sigma, cond), col_names=("output_size", "num_params", "mult_adds", "params_percent"))