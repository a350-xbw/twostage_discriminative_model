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
Building blocks for the UNIVERSE network

Author: Robin Scheibler (@fakufaku)
"""
import math
from typing import Optional

import numpy as np
import scipy
import torch
import torch.nn.functional as F

from .. import bigvgan


def init_weights(m, mean=0.0, std=0.01):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)
        if m.bias is not None:  # Check and initialize bias, if present
            m.bias.data.zero_()

def cond_weight_norm(x, use=False):
    if use:
        x = torch.nn.utils.weight_norm(x)
        x.apply(init_weights)
        return x
    else:
        return x


def remove_weight_norm(model):
    for name, child in model.named_children():
        try:
            torch.nn.utils.remove_weight_norm(child)
        except ValueError:
            remove_weight_norm(child)


def film(x, y): 
    '''
    x: input [B, 2, C, F, T] or [B, C, F, T]
    y: noise cond [B, 2, 2C] or [B, 2C]
    '''
    y = y[...,None,None]
    if y.shape[-3] != 2 * x.shape[-3]:
        raise ValueError("g should have 2 times more channels than y")
    gamma, beta = y.chunk(2, -3)
    if len(x.shape) == 4:
        return gamma * x + beta
    else:
        return torch.stack([gamma[:,0] * x[:,0] + beta[:,0], gamma[:,1] * x[:,1] + beta[:,1]], 1)

def film_noisecondtf(x, y): 
    '''
    x: input[B, C, F, T]
    y: noise cond [B, 1, T, C]
    '''
    gamma, beta = y.chunk(2, -1)
    gamma = gamma.permute(0, 3, 1, 2)
    beta = beta.permute(0, 3, 1, 2)
    return gamma * x + beta

def get_binomial_filter(kernel_size):
    binomial = scipy.linalg.pascal(kernel_size, kind="lower", exact=True)
    norm = np.sqrt(np.mean(binomial**2))
    binomial = (binomial[kernel_size - 1, :] / norm).astype("float32")
    weights = torch.tensor(binomial, dtype=torch.float32)
    weights = weights / weights.square().mean().sqrt()
    return weights

def get_binomial_filter_2d(kernel_size):
    binomial = scipy.linalg.pascal(kernel_size, kind="lower", exact=True)
    norm = np.sqrt(np.mean(binomial**2))
    binomial = (binomial[kernel_size - 1, :] / norm).astype("float32")
    # 将一维权重扩展为二维核
    binomial_2d = np.outer(binomial, binomial)  # 外积生成二维核
    weights = torch.tensor(binomial_2d, dtype=torch.float32)
    weights = weights / weights.square().mean().sqrt()
    return weights

def low_pass_filter(x, kernel_size, filter_type="binomial"):
    if filter_type == "binomial":
        weights = get_binomial_filter(kernel_size)
    else:
        raise NotImplementedError(f"Unknown filter type: {filter_type}")
    weights = weights.to(x.device)
    inch = x.shape[1]
    weights = torch.broadcast_to(weights[None, None, :], (inch, 1, weights.shape[0]))
    x = F.conv1d(x, weights, padding="same", groups=inch)
    return x

class CplxConv2d(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.conv2d_real = torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.conv2d_imag = torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x, apply_cplx_multiply=True): # (B, 2, C, F, T)
        x_real, x_imag = x[:,0], x[:,1]
        if apply_cplx_multiply:
            x_out_real = self.conv2d_real(x_real) - self.conv2d_imag(x_imag)
            x_out_imag = self.conv2d_real(x_imag) + self.conv2d_imag(x_real)
            x_out = torch.stack([x_out_real, x_out_imag], 1)
        else:
            x_out_real = self.conv2d_real(x_real)
            x_out_imag = self.conv2d_imag(x_imag)
            x_out = torch.stack([x_out_real, x_out_imag], 1)
        return x_out

class CplxConvTranspose2d(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.conv2d_real = torch.nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        self.conv2d_imag = torch.nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)

    def forward(self, x, apply_cplx_multiply=True): # (B, 2, C, F, T)
        x_real, x_imag = x[:,0], x[:,1]
        if apply_cplx_multiply:
            x_out_real = self.conv2d_real(x_real) - self.conv2d_imag(x_imag)
            x_out_imag = self.conv2d_real(x_imag) + self.conv2d_imag(x_real)
            x_out = torch.stack([x_out_real, x_out_imag], 1)
        else:
            x_out_real = self.conv2d_real(x_real)
            x_out_imag = self.conv2d_imag(x_imag)
            x_out = torch.stack([x_out_real, x_out_imag], 1)
        return x_out

class CplxLinear(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear_real = torch.nn.Linear(in_dim, out_dim)
        self.linear_imag = torch.nn.Linear(in_dim, out_dim)
        # self.linear_real = cond_weight_norm(self.linear_real, use=use_weight_norm)
        # self.linear_imag = cond_weight_norm(self.linear_imag, use=use_weight_norm)

    def forward(self, x, apply_cplx_multiply=True): # (B, 2, C, F, T)
        x_real, x_imag = x[:,0], x[:,1]
        if apply_cplx_multiply:
            x_out_real = self.linear_real(x_real) - self.linear_imag(x_imag)
            x_out_imag = self.linear_real(x_imag) + self.linear_imag(x_real)
            x_out = torch.stack([x_out_real, x_out_imag], 1)
        else:
            x_out_real = self.linear_real(x_real)
            x_out_imag = self.linear_imag(x_imag)
            x_out = torch.stack([x_out_real, x_out_imag], 1)
        return x_out

class IdentityProj:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, x):
        return x


class LinearProj(torch.nn.Module):
    def __init__(self, in_dim, out_dim=None, use_weight_norm=False):
        super().__init__()
        if out_dim is None:
            out_dim = in_dim
        self.proj = cond_weight_norm(
            torch.nn.Conv1d(in_dim, out_dim, 1), use=use_weight_norm
        )

    def forward(self, x, c):
        return (self.proj(c) + x) / math.sqrt(2.0)


class GRUSeqModel(torch.nn.GRU):
    def __init__(self, oc):
        super().__init__(
            oc,  # number of channels after downsampling
            oc // 2,  # bi-directional double # of output channels
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )

    def forward(self, x):
        x, _ = super().forward(x.transpose(-2, -1).contiguous())
        return x.transpose(-2, -1).contiguous()


class BinomialAntiAlias(torch.nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.register_buffer("weights", get_binomial_filter_2d(kernel_size))

    def forward(self, x):
        inch = x.shape[-3]
        weights = torch.broadcast_to(
            self.weights[None, None, :], (inch, 1, self.weights.shape[0], self.weights.shape[1])
        )
        if len(x.shape) == 5:
            x = torch.stack([F.conv2d(x[:,0], weights, padding="same", groups=inch), F.conv2d(x[:,1], weights, padding="same", groups=inch)], 1)
        elif len(x.shape) == 4:
            x = F.conv2d(x, weights, padding="same", groups=inch)
        else:
            raise ValueError("low-pass filter's input size should be 4 or 5 dimensions")

        return x


class PReLU_Conv(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        timepadding=0,
        bias=True,
        use_transpose=False,
        act_type="prelu",
        use_weight_norm=False,
        use_antialiasing=False,
        apply_cplx_kernel=False,
        apply_layer_norm=True,
        apply_act=True,
    ):
        super().__init__()
        self.apply_cplx_kernel = apply_cplx_kernel
        self.apply_layer_norm = apply_layer_norm
        self.apply_act = apply_act
        self.kernel_size = kernel_size
        self.timepadding = timepadding
        if apply_cplx_kernel:
            if use_transpose:
                ConvClass = CplxConvTranspose2d
            else:
                ConvClass = CplxConv2d
        else:
            if use_transpose:
                ConvClass = torch.nn.ConvTranspose2d
            else:
                ConvClass = torch.nn.Conv2d

        self.stride = stride
        self.use_transpose = use_transpose

        self.antialiasing = use_antialiasing
        self.bias = None
        if self.antialiasing:
            if bias:
                self.bias = torch.nn.Parameter(torch.zeros(out_channels))
            else:
                self.bias = None
            self.low_pass_filter = BinomialAntiAlias(kernel_size=2 * kernel_size[0] + 1)
            bias = False  # do not use bias in the convolution
        if apply_act:
            if act_type == "snake":
                self.prelu = bigvgan.AliasFreeSnake(out_channels, alpha_logscale=True)
            elif act_type == "snakebeta":
                self.prelu = bigvgan.AliasFreeSnake(
                    out_channels, alpha_logscale=True, beta=True
                )
            elif act_type == "prelu":
                self.prelu = torch.nn.PReLU()
            elif act_type == "none":
                self.prelu = lambda x: x  # identity
            else:
                raise ValueError("'act_type' should be one of [prelu | snake]")

        self.conv = ConvClass(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            bias=bias,
            padding=(1,0) # 1 on freq, 0 on time
        ) 
        if apply_cplx_kernel: #算gmac要注释掉！！！
            self.conv.conv2d_real = cond_weight_norm(self.conv.conv2d_real, use=use_weight_norm)
            self.conv.conv2d_imag = cond_weight_norm(self.conv.conv2d_imag, use=use_weight_norm)
        else:
            self.conv = cond_weight_norm(self.conv, use=use_weight_norm)
        if apply_layer_norm:
            self.layernorm = torch.nn.LayerNorm(out_channels)

        self.cache = None

    def forward(self, x, apply_cplx_multiply, length=None):
        if self.antialiasing and not self.use_transpose:
            x = self.low_pass_filter(x)
        if not self.use_transpose:
            x = torch.nn.functional.pad(x, (self.timepadding[0], self.timepadding[1]))
            # print("convafterpad", x.shape)
        x = self.conv(x, apply_cplx_multiply) if self.apply_cplx_kernel else self.conv(x)
        # print("afterconv", x.shape)
        if length is not None:
            x = x[..., :length[0], :length[1]]
        if self.use_transpose:
            x = x[...,self.timepadding[0]:-self.timepadding[1]]
            # print("deconvafterpad", x.shape)
        if self.antialiasing and self.use_transpose:
            # for transposed convolution (upsampling), low-pass after
            x = self.low_pass_filter(x)
        if self.bias is not None:
            # manual bias are only added with antialiasing on
            x = x + self.bias.reshape((1, -1, 1, 1))
        if self.apply_layer_norm:
            x = self.layernorm(x.transpose(-1,-3)).transpose(-1,-3)
        if self.apply_act:
            x = self.prelu(x)
        return x

    def forward_stream(self, x, apply_cplx_multiply, length=None):
        if not self.use_transpose:
            if self.cache is None:
                self.cache = torch.nn.functional.pad(x, (self.kernel_size[1]-1, 0))[...,:-1]
            x = torch.cat([self.cache, x], -1)
            self.cache = x[...,1:]
            x = self.conv(x)
            if self.apply_layer_norm:
                x = self.layernorm(x.transpose(-1,-3)).transpose(-1,-3)
            if self.apply_act:
                x = self.prelu(x)
            return x
        elif self.use_transpose:
            x = self.conv(x) - self.conv.bias[None, :, None, None]
            B_out, C_out, F_out, T_out = x.shape
            if self.cache is None:
                self.cache = x[...,1:]
                out = x[...,0].unsqueeze(-1)
            else:
                out = (self.cache + x[...,:self.kernel_size[1] - 1])
                frameout = out[...,0].unsqueeze(-1)
                self.cache = out[...,1:] if len(out[...,1:].shape) == 4 else out[...,1:].unsqueeze(-1)
                self.cache = torch.cat([self.cache, x[...,-1].unsqueeze(-1)], -1) 
                out = frameout
            out = out + self.conv.bias[None, :, None, None]
            if self.apply_layer_norm:
                out = self.layernorm(out.transpose(-1,-3)).transpose(-1,-3)
            if self.apply_act:
                out = self.prelu(out)
            return out

class ConvBlock(torch.nn.Module):
    """
    Convolution block of UNVIVERSE speech enhancement network
    as described in the original paper Appendix D
    """

    def __init__(
        self,
        channel_in,
        channel_out,
        kernel_size=1,
        stride=1,
        timepadding=0,
        bias=True,
        rate_change_dir="none",  # up/down
        act_type="prelu",
        antialiasing=False,
        use_weight_norm=False,
        apply_cplx_kernel=False
    ):
        super().__init__()

        if rate_change_dir not in ["up", "down", "none"]:
            raise ValueError(
                "The rate_change_dir value should be one of 'up' or 'down'"
            )

        self.rate_change_dir = rate_change_dir

        if self.rate_change_dir == "down":
            self.rate_change_conv = PReLU_Conv(
                channel_in,
                channel_out,
                kernel_size=kernel_size,
                stride=stride,
                timepadding=timepadding,
                use_weight_norm=use_weight_norm,
                use_antialiasing=antialiasing,
                use_transpose=False,
                apply_cplx_kernel=apply_cplx_kernel,
            )
        elif self.rate_change_dir == "up":
            self.rate_change_conv = PReLU_Conv(
                channel_in,
                channel_out,
                kernel_size=kernel_size,
                stride=stride,
                timepadding=timepadding,
                use_weight_norm=use_weight_norm,
                use_antialiasing=antialiasing,
                use_transpose=True,
                apply_cplx_kernel=apply_cplx_kernel,
            )
        else:
            self.rate_change_conv = None
        self.conv1 = PReLU_Conv(
            channel_in if self.rate_change_dir == "down" else channel_out,
            channel_in if self.rate_change_dir == "down" else channel_out,
            kernel_size=(3,3),
            timepadding=(2,0),
            act_type=act_type,
            use_weight_norm=use_weight_norm,
            apply_cplx_kernel=apply_cplx_kernel,
        )
        self.conv2 = PReLU_Conv(
            channel_in if self.rate_change_dir == "down" else channel_out,
            channel_in if self.rate_change_dir == "down" else channel_out,
            kernel_size=(3,3),
            timepadding=(2,0),
            act_type=act_type,
            use_weight_norm=use_weight_norm,
            apply_cplx_kernel=apply_cplx_kernel,
        )
        self.conv3 = PReLU_Conv(
            channel_in if self.rate_change_dir == "down" else channel_out,
            channel_in if self.rate_change_dir == "down" else channel_out,
            kernel_size=(3,3),
            timepadding=(2,0),
            act_type=act_type,
            use_weight_norm=use_weight_norm,
            apply_cplx_kernel=apply_cplx_kernel,
        )

    def forward(
        self,
        h: torch.Tensor,
        noise_cond: Optional[torch.Tensor] = None,
        input_cond: Optional[torch.Tensor] = None,
        res: Optional[torch.Tensor] = None,
        length: Optional[int] = None,
        apply_cplx_multiply: Optional[bool] = True,
    ):
        """
        Parameters
        ----------
        h: torch.Tensor
            input from previous stage
        noise_cond: torch.Tensor
            noise variance embedding vector
        input_cond: torch.Tensor
            optional conditioning input to use a condition
        res: torch.Tensor
            optional residual input from a skip connection, only for up-sampling block
        length: int
            optional target length for the upsampled signal, ignored for
            downsample blocks

        Returns
        -------
        h: torch.Tensor
            output to go to next stage
        res:
            output for the skip connection
        cond:
            signal conditioning output
        """

        norm_factor = 1.0 / math.sqrt(2)

        if self.rate_change_dir == "up":
            h = self.rate_change_conv(h, apply_cplx_multiply=apply_cplx_multiply, length=length)
        # if res is not None:
        #     if self.rate_change_dir != "down":
        #         h = (h + res) * norm_factor
        #     else:
        #         raise ValueError(
        #             "The residual input is not allowed for downsampling blocks"
        #         )
        if res is not None:
            if self.rate_change_dir != "down":
                if h.shape[-2] != res.shape[-2] or h.shape[-1] != res.shape[-1]:
                    min_f = min(h.shape[-2], res.shape[-2])
                    min_t = min(h.shape[-1], res.shape[-1])
                    h = h[..., :min_f, :min_t]
                    res = res[..., :min_f, :min_t]

                h = (h + res) * norm_factor
            else:
                raise ValueError(
                    "The residual input is not allowed for downsampling blocks"
                )
        # input conditioning stage
        cond_out = self.conv1(h, apply_cplx_multiply=apply_cplx_multiply, length=length)
        # if input_cond is not None:
        #     # if len(cond_out) == 5 and len(input_cond) == 4:
        #     #     input_cond = input_cond.unsqueeze(1)
        #     c = (cond_out + input_cond) * norm_factor
        # else:
        #     c = cond_out

        if input_cond is not None:
            if input_cond.shape[-2] != cond_out.shape[-2] or input_cond.shape[-1] != cond_out.shape[-1]:
                input_cond = F.interpolate(
                    input_cond,
                    size=(cond_out.shape[-2], cond_out.shape[-1]),
                    mode="bilinear",
                    align_corners=False,
                )
            c = (cond_out + input_cond) * norm_factor
        else:
            c = cond_out

        # main stage
        if noise_cond is not None:
            c = film(c, noise_cond)
        c = self.conv2(c, apply_cplx_multiply=apply_cplx_multiply, length=length)
        c = self.conv3(c, apply_cplx_multiply=apply_cplx_multiply, length=length)

        # breakpoint()
        # res_out = (h + c) * norm_factor  # residual
        if h.shape[-2] != c.shape[-2] or h.shape[-1] != c.shape[-1]:
            min_f = min(h.shape[-2], c.shape[-2])
            min_t = min(h.shape[-1], c.shape[-1])
            h = h[..., :min_f, :min_t]
            c = c[..., :min_f, :min_t]

        res_out = (h + c) * norm_factor

        if self.rate_change_dir == "down":
            v_out = self.rate_change_conv(res_out, apply_cplx_multiply=apply_cplx_multiply, length=length)
            return v_out, res_out, cond_out
        else:
            return res_out, res_out, cond_out

    def forward_stream(
        self,
        h: torch.Tensor,
        noise_cond: Optional[torch.Tensor] = None,
        input_cond: Optional[torch.Tensor] = None,
        res: Optional[torch.Tensor] = None,
        length: Optional[int] = None,
        apply_cplx_multiply: Optional[bool] = True,
    ):
        """
        Parameters
        ----------
        h: torch.Tensor
            input from previous stage
        noise_cond: torch.Tensor
            noise variance embedding vector
        input_cond: torch.Tensor
            optional conditioning input to use a condition
        res: torch.Tensor
            optional residual input from a skip connection, only for up-sampling block
        length: int
            optional target length for the upsampled signal, ignored for
            downsample blocks

        Returns
        -------
        h: torch.Tensor
            output to go to next stage
        res:
            output for the skip connection
        cond:
            signal conditioning output
        """

        norm_factor = 1.0 / math.sqrt(2)

        if self.rate_change_dir == "up":
            h = self.rate_change_conv.forward_stream(h, apply_cplx_multiply=apply_cplx_multiply, length=length)
        if res is not None:
            if self.rate_change_dir != "down":
                h = (h + res) * norm_factor
            else:
                raise ValueError(
                    "The residual input is not allowed for downsampling blocks"
                )
        # input conditioning stage
        cond_out = self.conv1.forward_stream(h, apply_cplx_multiply=apply_cplx_multiply, length=length)
        # if input_cond is not None:
        #     # if len(cond_out) == 5 and len(input_cond) == 4:
        #     #     input_cond = input_cond.unsqueeze(1)
        #     c = (cond_out + input_cond) * norm_factor
        # else:
        #     c = cond_out

        if input_cond is not None:
            if input_cond.shape[-2] != cond_out.shape[-2] or input_cond.shape[-1] != cond_out.shape[-1]:
                input_cond = F.interpolate(
                    input_cond,
                    size=(cond_out.shape[-2], cond_out.shape[-1]),
                    mode="bilinear",
                    align_corners=False,
                )
            c = (cond_out + input_cond) * norm_factor
        else:
            c = cond_out

        # main stage
        if noise_cond is not None:
            c = film(c, noise_cond)
        c = self.conv2.forward_stream(c, apply_cplx_multiply=apply_cplx_multiply, length=length)
        c = self.conv3.forward_stream(c, apply_cplx_multiply=apply_cplx_multiply, length=length)

        # breakpoint()
        res_out = (h + c) * norm_factor  # residual

        if self.rate_change_dir == "down":
            v_out = self.rate_change_conv.forward_stream(res_out, apply_cplx_multiply=apply_cplx_multiply, length=length)
            return v_out, res_out, cond_out
        else:
            return res_out, res_out, cond_out

class ChannelMixingModule(torch.nn.Module):
    def __init__(
        self,
        input_channel
    ):
        super().__init__()

        self.inputnorm = torch.nn.LayerNorm(input_channel)
        self.linear1 = torch.nn.Linear(input_channel, input_channel)
        self.linear2 = torch.nn.Linear(input_channel, input_channel//2)
        self.gelu = torch.nn.GELU()
        self.linear = torch.nn.Linear(input_channel*2, input_channel)

    def forward(self, input):
        output = self.inputnorm(input.transpose(-1, -3))
        output1= self.gelu(self.linear1(output))
        output2 = self.linear2(output)
        output2_1, output2_2 = torch.cos(output2), torch.sin(output2)
        output = torch.cat([output1, output2_1, output2_2], -1)
        output = self.linear(output)
        return output.transpose(1,3)
    

if __name__ == "__main__":
    # model = PReLU_Conv(in_channels=8,
    #                     out_channels=16,
    #                     kernel_size=(3,3),
    #                     stride=(2,1),
    #                     padding=(0,1),
    #                     bias=True,
    #                     use_transpose=True,
    #                     act_type="prelu",
    #                     use_weight_norm=True,
    #                     use_antialiasing=True,
    #                     apply_cplx_kernel=False)
    # print(model)
    # latent = torch.randn(3, 8, 64, 16) # B, C, F, T
    latent = torch.randn(3, 8, 64, 16) # B, C, F, T
    input_cond = torch.randn(3, 16, 128, 16) # B, C, F, T
    noise_cond = torch.randn(3, 32, 1, 1) # B, C, F, T
    resin = torch.randn(3, 16, 128, 16) # B, C, F, T
    model = ConvBlock(channel_in=8,
                        channel_out=16,
                        kernel_size=(3,3),
                        stride=(2,1),
                        padding=(0,1),
                        bias=True,
                        rate_change_dir="up",  # up/down
                        act_type="prelu",
                        antialiasing=True,
                        use_weight_norm=True,
                        apply_cplx_kernel=False)

    out, res, cond = model(latent, input_cond=input_cond, noise_cond = noise_cond, res=resin, apply_cplx_multiply=False, length=(128,16))

    print(out.shape, res.shape, cond.shape)