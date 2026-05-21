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
Conditioner network for the UNIVERSE model.

Author: Robin Scheibler (@fakufaku)
"""
import math
import ast

import torch
import torchaudio
from hydra.utils import instantiate
EPSILON = torch.finfo(torch.float32).eps

from .blocks_customizedlookahead import (
    BinomialAntiAlias,
    ConvBlock,
    PReLU_Conv,
    cond_weight_norm,
    ChannelMixingModule
)

class ConditionerEncoder(torch.nn.Module):
    def __init__(
        self,
        convblock_channel,
        convblock_kernel,
        convblock_stride,
        convblock_timepadding,
        with_gru_residual=False,
        with_extra_conv_block=False,
        act_type="prelu",
        use_weight_norm=False,
        seq_model="gru",
        use_antialiasing=False,
        apply_cplx_kernel=False,
        bottleneck_freq_bins=25,
    ):
        super().__init__()

        self.with_gru_residual = with_gru_residual
        self.apply_cplx_kernel = apply_cplx_kernel
        self.encoder_convblock_channel = convblock_channel

        self.ds_modules = torch.nn.ModuleList(
            [
                ConvBlock(
                    convblock_channel[i],
                    convblock_channel[i+1],
                    kernel_size=convblock_kernel,
                    stride=convblock_stride,
                    timepadding=convblock_timepadding[i],
                    rate_change_dir="down",
                    act_type=act_type,
                    use_weight_norm=use_weight_norm,
                    antialiasing=use_antialiasing,
                    apply_cplx_kernel=apply_cplx_kernel
                )
                for i, r in enumerate(convblock_channel[:-1])
            ]
        )

        if with_extra_conv_block:
            self.ds_modules.append(
                ConvBlock(
                    convblock_channel[-1],
                    convblock_channel[-1],
                    act_type=act_type,
                    use_weight_norm=use_weight_norm,
                    apply_cplx_kernel=apply_cplx_kernel
                )
            )

        oc = convblock_channel[-1] * bottleneck_freq_bins


        self.seq_model = seq_model
        if seq_model == "gru":
            if apply_cplx_kernel:
                self.gru_r = torch.nn.GRU(
                    oc,
                    oc // 2,
                    num_layers=2,
                    bidirectional=False,
                    batch_first=True,
                )
                self.gru_i = torch.nn.GRU(
                    oc,
                    oc // 2,
                    num_layers=2,
                    bidirectional=False,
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
                ###dp-rnn in the middle of the encoder, with higher dimension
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
            # self.conv_block1 = ConvBlock(
            #     convblock_channel[-1], convblock_channel[-1], act_type=act_type, use_weight_norm=use_weight_norm, apply_cplx_kernel=apply_cplx_kernel, causal=causal
            # )
            # self.conv_block2 = ConvBlock(
            #     convblock_channel[-1], convblock_channel[-1], act_type=act_type, use_weight_norm=use_weight_norm, apply_cplx_kernel=apply_cplx_kernel, causal=causal
            # )
        else:
            raise ValueError("Values for 'seq_model' can be gru|attention")

    def forward(self, x, apply_cplx_multiply=False, debug_print=False):
        residual = []
        lengths = []

        if debug_print:
            print("\n[COND ENCODER SHAPE]")
            print(f"[ENC input] x={tuple(x.shape)}  # [B, C, F, T]")

        for idx, ds in enumerate(self.ds_modules):
            # print("enc", idx)
            lengths.append([x.shape[-2], x.shape[-1]])
            x, res, _ = ds(x, apply_cplx_multiply=apply_cplx_multiply)

            if debug_print:
                print(
                    f"[ENC {idx+1}] after ConvBlock: "
                    f"x={tuple(x.shape)} | C={x.shape[1]}, F={x.shape[2]}, T={x.shape[3]} | "
                    f"res={tuple(res.shape)}"
                )

            if x.shape[-2] % 2 != 0 and idx < len(self.encoder_convblock_channel) - 2:
                x = torch.nn.functional.pad(x, (0, 0, 0, 1))

                if debug_print:
                    print(
                        f"[ENC {idx+1}] after even freq pad: "
                        f"x={tuple(x.shape)} | C={x.shape[1]}, F={x.shape[2]}, T={x.shape[3]}"
                    )
            # ###dp-rnn in the middle of the encoder, with higher dimension
            # if idx == 1:
            #     res_B, res_C, res_F, res_T = res.shape
            #     res = res.permute(0,3,2,1).contiguous().view(res_B*res_T,res_F,res_C)
            #     res = self.gru_f(res)[0]
            #     res = res.view(res_B,res_T,res_F,res_C).permute(0,3,2,1)
            # ###
            residual.append(res)

        if self.seq_model == "gru":
            # out, *_ = self.conv_block1(x, apply_cplx_multiply=apply_cplx_multiply)
            # if self.with_gru_residual:
            #     grures = out
            out = x
            if self.apply_cplx_kernel:
                B, ri, C, F, T = out.shape
                out = out.contiguous().view([B,ri,C*F,T])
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
                B, C, F, T = out.shape
                if debug_print:
                    print(f"[GRU input] x={tuple(out.shape)}")
                    print(f"[GRU dim] input_size={C*F}, hidden_size={(C*F)//2}, num_layers=2, bidirectional=True")

                gru_input = out.clone()
                out = out.contiguous().view([B,C*F,T])
                if debug_print:
                    print(f"[GRU view] {tuple(out.shape)}  # [B, C*F, T]")

                out = out.transpose(1,2)
                if debug_print:
                    print(f"[GRU transpose] {tuple(out.shape)}  # [B, T, C*F]")

                out = self.gru(out)[0]
                if debug_print:
                    print(f"[GRU output] {tuple(out.shape)}  # [B, T, 2*hidden]")

                out = self.prelu1(out)
                out = self.linear(out)
                out = self.prelu2(out)
                if debug_print:
                    print(f"[GRU after linear] {tuple(out.shape)}")

                out = out.transpose(1,2)
                out = out.contiguous().view([B,C,F,T])
                if debug_print:
                    print(f"[GRU view back] {tuple(out.shape)}  # [B, C, F, T]")
                    print("[COND ENCODER SHAPE END]\n")
                ###dp-rnn
                # out = out + gru_input
                # out = self.cmm(out) + out
                # cmmout = out.clone()
                # out = out.permute(0,3,2,1).contiguous().view([B*T,F,C])
                # out = self.gru_f(out)[0]
                # out = out.contiguous().view([B,T,F,C]).permute(0,3,2,1)
                # out = self.prelu3(out) + cmmout
                ###
            # if self.with_gru_residual:
            #     out = (out + grures) / math.sqrt(2)
            # out, *_ = self.conv_block2(out, apply_cplx_multiply=apply_cplx_multiply)
        elif self.seq_model == "attention":
            out = self.att(out)

        return out, residual[::-1], lengths[::-1]

    def forward_stream(self, x, apply_cplx_multiply=False, h_gru=None):
        residual = []
        lengths = []
        
        for idx, ds in enumerate(self.ds_modules):
            # print("enc", idx)
            lengths.append([x.shape[-2], x.shape[-1]])
            x, res, _ = ds.forward_stream(x, apply_cplx_multiply=apply_cplx_multiply)
            if x.shape[-2] % 2 != 0 and idx < len(self.encoder_convblock_channel) - 2:
                x = torch.nn.functional.pad(x, (0, 0, 0, 1))
            residual.append(res)

        if self.seq_model == "gru":
            # out, *_ = self.conv_block1(x, apply_cplx_multiply=apply_cplx_multiply)
            # if self.with_gru_residual:
            #     grures = out
            out = x
            if self.apply_cplx_kernel:
                B, ri, C, F, T = out.shape
                out = out.contiguous().view([B,ri,C*F,T])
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
                B, C, F, T = out.shape
                out = out.contiguous().view([B,C*F,T])
                out = out.transpose(1,2)
                out, h_gru = self.gru(out, h_gru)
                # out = self.layernorm(out)
                out = self.prelu1(out)
                out = self.linear(out)
                out = self.prelu2(out)
                out = out.transpose(1,2)
                out = out.contiguous().view([B,C,F,T])
            # if self.with_gru_residual:
            #     out = (out + grures) / math.sqrt(2)
            # out, *_ = self.conv_block2(out, apply_cplx_multiply=apply_cplx_multiply)
        elif self.seq_model == "attention":
            out = self.att(out)

        return out, residual[::-1], lengths[::-1], h_gru


class ConditionerDecoder(torch.nn.Module):
    def __init__(
        self,
        convblock_channel,
        convblock_kernel,
        convblock_stride,
        convblock_timepadding,
        act_type="prelu",
        with_extra_conv_block=False,
        use_weight_norm=False,
        use_antialiasing=False,
        apply_cplx_kernel=False
    ):
        super().__init__()
        self.decoder_convblock_channel = convblock_channel


        self.up_modules = [
                ConvBlock(
                    convblock_channel[i],
                    convblock_channel[i+1],
                    kernel_size=convblock_kernel,
                    stride=convblock_stride,
                    timepadding=convblock_timepadding[i],
                    rate_change_dir="up",
                    act_type=act_type,
                    use_weight_norm=use_weight_norm,
                    antialiasing=use_antialiasing,
                    apply_cplx_kernel=apply_cplx_kernel
                )
                for i, r in enumerate(convblock_channel[:-1])
            ]
        
        if with_extra_conv_block:
            self.up_modules = [
                ConvBlock(
                    convblock_channel[0],
                    convblock_channel[0],
                    act_type=act_type,
                    use_weight_norm=use_weight_norm,
                    apply_cplx_kernel=apply_cplx_kernel
                )
            ] + self.up_modules
            
        self.up_modules = torch.nn.ModuleList(self.up_modules)


    def forward(self, x, residuals, apply_cplx_multiply, length):
        conditions = []
        for idx, (up, res, encoderoutlen) in enumerate(zip(self.up_modules, residuals, length)):
            # print("dec", idx)
            x, _, cond = up(x, res=res, apply_cplx_multiply=apply_cplx_multiply)

            # dynamic crop for next decoder skip
            if idx + 1 < len(residuals):
                next_f = residuals[idx + 1].shape[-2]
                next_t = residuals[idx + 1].shape[-1]
                x = x[..., :next_f, :next_t]

            conditions.append(cond)
        return x, conditions

    def forward_stream(self, x, residuals, apply_cplx_multiply, length):
        conditions = []
        for idx, (up, res, encoderoutlen) in enumerate(zip(self.up_modules, residuals, length)):
            # print("dec", idx)
            x, _, cond = up.forward_stream(x, res=res, apply_cplx_multiply=apply_cplx_multiply)
            if idx > 0 and idx < 4:
                x = x[:, :, :x.shape[2]-1]
            conditions.append(cond)
        return x, conditions

class ConditionerNetwork(torch.nn.Module):
    def __init__(
        self,
        input_conv_channel=8,
        input_conv_kernel_size=(5,5), # (F,T)
        input_conv_stride=(2,1),
        input_conv_timepadding=(1,2),
        output_conv_timepadding=(1,2),
        convblock_kernel_size=(3,3),
        convblock_stride=(2,1),
        convblock_channel=[16,32,64,64],
        encoder_convblock_timepadding=[(1,1)],
        decoder_convblock_timepadding=[(0,1)],
        encoder_gru_residual=True,
        extra_conv_block=True,
        encoder_act_type="prelu",
        decoder_act_type="prelu",
        use_weight_norm=True,
        seq_model="gru",
        use_antialiasing=False,
        encoder_apply_cplx_kernel=False,
        encoder_apply_cplx_multiply=False,
        decoder_apply_cplx_kernel=False,
        decoder_apply_cplx_multiply=False,
        bottleneck_freq_bins=25,
        debug_print_shapes=False,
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
        self.encoder = ConditionerEncoder(
            convblock_channel,
            convblock_kernel_size,
            convblock_stride,
            encoder_convblock_timepadding,
            with_gru_residual=encoder_gru_residual,
            with_extra_conv_block=extra_conv_block,
            act_type=encoder_act_type,
            use_weight_norm=use_weight_norm,
            seq_model=seq_model,
            use_antialiasing=False,
            apply_cplx_kernel=encoder_apply_cplx_kernel,
            bottleneck_freq_bins=bottleneck_freq_bins,
        )
        self.decoder = ConditionerDecoder(
            convblock_channel[::-1],
            convblock_kernel_size,
            convblock_stride,
            decoder_convblock_timepadding,
            with_extra_conv_block=extra_conv_block,
            act_type=decoder_act_type,
            use_weight_norm=use_weight_norm,
            use_antialiasing=use_antialiasing,
            apply_cplx_kernel=decoder_apply_cplx_kernel
        )
        self.encoder_apply_cplx_kernel = encoder_apply_cplx_kernel
        self.encoder_apply_cplx_multiply = encoder_apply_cplx_multiply
        self.decoder_apply_cplx_kernel = decoder_apply_cplx_kernel
        self.decoder_apply_cplx_multiply = decoder_apply_cplx_multiply
        self.debug_print_shapes = debug_print_shapes
        self._debug_printed_shapes = False

    def forward(self, x):
        '''
        x: [B, 2, 1, F, T]
        '''
        debug_print = self.debug_print_shapes and (not self._debug_printed_shapes)
        if debug_print:
            self._debug_printed_shapes = True
            print("\n[COND FRONT SHAPE]")
            print(f"[00] raw input x={tuple(x.shape)}  # [B, 2, 1, F, T]")

        origin_input = x
        B, F, T = x.shape[0], x.shape[3], x.shape[4]
        input_mag = (x[:,0]**2 + x[:,1]**2) ** 0.5
        input_phase = torch.atan2(x[:,1], x[:,0])

        if not self.encoder_apply_cplx_kernel:
            x = x.squeeze(2) # [B, 2, F, T]
        
        x = torch.nn.functional.pad(x, (0, 0, 3, 0))
        out = self.input_conv(x, apply_cplx_multiply=self.encoder_apply_cplx_multiply)
        
        h, residuals, lengths = self.encoder(out, apply_cplx_multiply=self.encoder_apply_cplx_multiply, debug_print=debug_print)  # latent representation
        y_hat, conditions = self.decoder(h, residuals=residuals, apply_cplx_multiply=self.decoder_apply_cplx_multiply, length=lengths)
        cplx_mask = self.output_conv(y_hat, apply_cplx_multiply=self.decoder_apply_cplx_multiply)
        if not self.encoder_apply_cplx_kernel:
            cplx_mask = cplx_mask.unsqueeze(2) # [B, 2, 1, F, T]

        # Remove the +3 frequency padding and force output back to input STFT size.
        # For 48 kHz with n_fft=1536, input_mag should be [B, 1, 769, T].
        # cplx_mask = cplx_mask[:, :, :, 3:]
        # cplx_mask = cplx_mask[:, :, :, :input_mag.shape[-2], :input_mag.shape[-1]]
        cplx_mask = cplx_mask[:, :, :, 3:]

        target_f = input_mag.shape[-2]
        target_t = input_mag.shape[-1]

        pad_f = max(0, target_f - cplx_mask.shape[-2])
        pad_t = max(0, target_t - cplx_mask.shape[-1])

        if pad_f > 0 or pad_t > 0:
            cplx_mask = torch.nn.functional.pad(cplx_mask, (0, pad_t, 0, pad_f))

        cplx_mask = cplx_mask[:, :, :, :target_f, :target_t]

        y_hat = cplx_mask
        mask_mag = cplx_mask

        mask_real, mask_imag = cplx_mask[:,0], cplx_mask[:,1]
        mask_mag = (mask_real**2 + mask_imag**2) ** 0.5
        real_phase = mask_real / (mask_mag + EPSILON)
        imag_phase = mask_imag / (mask_mag + EPSILON)
        mask_phase = torch.atan2(imag_phase, real_phase)
        mask_mag = torch.tanh(mask_mag)
        est_mag = mask_mag * input_mag
        est_phase = mask_phase + input_phase
        est_real = est_mag * torch.cos(est_phase)
        est_imag = est_mag * torch.sin(est_phase)
        y_hat = torch.stack([est_real, est_imag], 1)

        # cplx_mask = 10*(1-torch.exp(-0.1*cplx_mask))/(1+torch.exp(-0.1*cplx_mask))
        # y_hat_r = origin_input[:,0]*cplx_mask[:,0] - origin_input[:,1]*cplx_mask[:,1]
        # y_hat_i = origin_input[:,0]*cplx_mask[:,1] + origin_input[:,1]*cplx_mask[:,0]
        # y_hat = torch.stack([y_hat_r, y_hat_i], 1)
        # mask_mag = (cplx_mask[:,0]**2 + cplx_mask[:,1]**2)**0.5
        return conditions, y_hat, h, mask_mag

    def forward_stream(self, x, h_gru):
        '''
        x: [B, 2, 1, F, T]
        '''
        origin_input = x
        B, F, T = x.shape[0], x.shape[3], x.shape[4]
        input_mag = (x[:,0]**2 + x[:,1]**2) ** 0.5
        input_phase = torch.atan2(x[:,1], x[:,0])

        if not self.encoder_apply_cplx_kernel:
            x = x.squeeze(2) # [B, 2, F, T]
        
        x = torch.nn.functional.pad(x, (0, 0, 3, 0))
        out = self.input_conv.forward_stream(x, apply_cplx_multiply=self.encoder_apply_cplx_multiply)
        
        h, residuals, lengths, h_gru = self.encoder.forward_stream(out, apply_cplx_multiply=self.encoder_apply_cplx_multiply, h_gru=h_gru)  # latent representation
        y_hat, conditions = self.decoder.forward_stream(h, residuals=residuals, apply_cplx_multiply=self.decoder_apply_cplx_multiply, length=lengths)
        cplx_mask = self.output_conv.forward_stream(y_hat, apply_cplx_multiply=self.decoder_apply_cplx_multiply)
        if not self.encoder_apply_cplx_kernel:
            cplx_mask = cplx_mask.unsqueeze(2) # [B, 2, 1, F, T]
        cplx_mask = cplx_mask[:,:,:,3:]
        # y_hat = cplx_mask

        mask_real, mask_imag = cplx_mask[:,0], cplx_mask[:,1]
        mask_mag = (mask_real**2 + mask_imag**2) ** 0.5
        real_phase = mask_real / (mask_mag + EPSILON)
        imag_phase = mask_imag / (mask_mag + EPSILON)
        mask_phase = torch.atan2(imag_phase, real_phase)
        mask_mag = torch.tanh(mask_mag)
        est_mag = mask_mag * input_mag
        est_phase = mask_phase + input_phase
        est_real = est_mag * torch.cos(est_phase)
        est_imag = est_mag * torch.sin(est_phase)
        y_hat = torch.stack([est_real, est_imag], 1)

        # cplx_mask = 10*(1-torch.exp(-0.1*cplx_mask))/(1+torch.exp(-0.1*cplx_mask))
        # y_hat_r = origin_input[:,0]*cplx_mask[:,0] - origin_input[:,1]*cplx_mask[:,1]
        # y_hat_i = origin_input[:,0]*cplx_mask[:,1] + origin_input[:,1]*cplx_mask[:,0]
        # y_hat = torch.stack([y_hat_r, y_hat_i], 1)
        # mask_mag = (cplx_mask[:,0]**2 + cplx_mask[:,1]**2)**0.5
        return conditions, y_hat, h, mask_mag, h_gru

if __name__ == "__main__":
    model = ConditionerNetwork(input_conv_channel=8,
                                input_conv_kernel_size='(4,5)', # (F,T)
                                input_conv_stride='(2,1)',
                                input_conv_timepadding='(2,2)',
                                output_conv_timepadding='(2,2)',
                                convblock_kernel_size='(4,3)',
                                convblock_stride='(2,1)',
                                convblock_channel=[16,32,64,64],
                                encoder_convblock_timepadding='((1,1),(1,1),(1,1),(1,1))',
                                decoder_convblock_timepadding='((1,1),(1,1),(1,1),(1,1))',
                                encoder_gru_residual=True,
                                extra_conv_block=True,
                                encoder_act_type="prelu",
                                decoder_act_type="prelu",
                                use_weight_norm=True,
                                seq_model="gru",
                                use_antialiasing=False,
                                encoder_apply_cplx_kernel=False,
                                encoder_apply_cplx_multiply=False,
                                decoder_apply_cplx_kernel=False,
                                decoder_apply_cplx_multiply=False)

    x = torch.randn(1, 2, 1, 257, 122)
    conditions, latent_hat, _, mask_mag = model(x)
    total_params = sum(p.numel() for p in model.parameters())
    gru_params = sum(
        p.numel() for name, p in model.named_parameters() if "gru" not in name.lower()
    )

    print(total_params, gru_params)

    from torchinfo import summary
    summary(model, input_data=torch.randn(1, 2, 1, 257, 122), col_names=("input_size", "output_size", "num_params", "mult_adds"))#, "params_percent"))