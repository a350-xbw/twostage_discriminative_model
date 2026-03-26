"""
USES - 精简版
只打印内部关键步骤的 shape 和 scale

这个文件实现的是 USES 主体网络。
在你的 wrapper 里，它接收的是复频谱 RI 表示：
    input: [B, C, N, F, T]
通常：
    B = batch size
    C = 通道数（wrapper 里一般是 1）
    N = feature dim（这里通常是 2，对应 real / imag）
    F = 频率 bin 数
    T = 时间帧数

整体结构大致是：

输入 RI
-> LayerNorm + 1x1 bottleneck
-> 按时间切 segment
-> 每个 segment 前面拼 memory token
-> 多个 ATFBlock（频率建模 + 时间建模 + 可选通道建模）
-> 去掉 memory 部分，只保留当前 segment 输出
-> 所有 segment 拼回完整时间轴
-> 对通道维做平均
-> 输出层映射到最终 output_size（通常还是 2，对应 real / imag）
"""

import os
import warnings
import torch
import torch.nn as nn

# 单个 Transformer 层，用于频率路径和时间路径建模
from ..espnet_minimal.dptnet import ImprovedTransformerLayer as SingleTransformer

# channel-wise layer norm，通常作用在 [B, N, T] 的 N 维
from ..espnet_minimal.tcn import ChannelwiseLayerNorm

# 根据字符串返回激活函数类，例如 "relu" -> nn.ReLU
from ..espnet_minimal.get_layer_from_string import get_layer


def _is_rank0() -> bool:
    """
    判断当前是否是 rank0 进程。
    多卡训练时常用来控制只在主进程打印日志，防止重复刷屏。
    """
    return int(os.environ.get("RANK", "0")) == 0


class USES(nn.Module):
    def __init__(
        self,
        input_size,
        output_size,
        bottleneck_size=64,
        num_blocks=6,
        num_spatial_blocks=3,
        segment_size=64,
        memory_size=20,
        memory_types=1,
        rnn_type="lstm",
        hidden_size=128,
        att_heads=4,
        dropout=0.0,
        activation="relu",
        bidirectional=True,
        norm_type="cLN",
        ch_mode="att",
        ch_att_dim=256,
        eps=1e-5,
    ):
        """
        USES 主体网络初始化。

        参数说明：
        ----------
        input_size:
            输入特征维度 N。
            在你的 wrapper 里通常是 2（real / imag）。

        output_size:
            输出特征维度。
            通常也为 2（输出 real / imag）。

        bottleneck_size:
            进入主干网络后的瓶颈通道数。

        num_blocks:
            ATFBlock 堆叠数量。

        num_spatial_blocks:
            前多少个 block 启用 channel modeling。
            即：
                i < num_spatial_blocks 的 block 才做 channel attention / TAC
            后面的 block 只做 freq + time 建模。

        segment_size:
            每个时间 segment 的长度（以帧为单位）。
            整个 T 维会被切成多个 segment 来顺序处理。

        memory_size:
            每个 segment 前面额外拼接多少 memory token。

        memory_types:
            memory token 的类型数量。
            - 1：所有样本共用一组 memory token
            - >1：可以根据 mem_idx 选择不同 memory token

        rnn_type / hidden_size / att_heads / dropout / activation / bidirectional / norm_type:
            这些是 SingleTransformer / ATFBlock 内部用到的超参数。

        ch_mode:
            通道建模方式：
            - "att"：ChannelAttention
            - "tac"：ChannelTAC

        ch_att_dim:
            ChannelAttention 中 Q/K 投影维度。

        eps:
            数值稳定项。
        """
        super().__init__()

        # -----------------------------------
        # 输入预处理
        # -----------------------------------
        # 对输入特征维 N 做 channel-wise 归一化
        # 输入在 forward 里会先 reshape 成 [B*C, N, F*T]
        self.layer_norm = ChannelwiseLayerNorm(input_size)

        # 1x1 Conv:
        # 把输入特征维 N 投到 bottleneck_size
        # 相当于逐点线性投影，不改变时间长度
        self.bottleneck_conv1x1 = nn.Conv1d(input_size, bottleneck_size, 1, bias=False)

        self.input_size = input_size
        self.bottleneck_size = bottleneck_size
        self.output_size = output_size

        # -----------------------------------
        # 堆叠多个 ATFBlock
        # -----------------------------------
        # 每个 ATFBlock 内部包含：
        # 1) 频率路径建模
        # 2) 时间路径建模
        # 3) 可选通道建模
        self.atf_blocks = nn.ModuleList()
        for i in range(num_blocks):
            self.atf_blocks.append(
                ATFBlock(
                    input_size=bottleneck_size,
                    rnn_type=rnn_type,
                    hidden_size=hidden_size,
                    att_heads=att_heads,
                    dropout=dropout,
                    activation=activation,
                    bidirectional=bidirectional,
                    norm_type=norm_type,
                    ch_mode=ch_mode,
                    ch_att_dim=ch_att_dim,
                    eps=eps,
                    # 只有前 num_spatial_blocks 个 block 做 channel modeling
                    with_channel_modeling=i < num_spatial_blocks,
                )
            )

        # -----------------------------------
        # Segment / Memory 配置
        # -----------------------------------
        self.segment_size = segment_size
        self.memory_size = memory_size
        self.memory_types = memory_types

        # memory token 的 shape:
        # [1, 1, bottleneck_size, 1, memory_size]
        #
        # 维度解释：
        #   1,1  : 之后会 repeat 到 [B,C,...]
        #   bottleneck_size : 特征维
        #   1    : 频率维先占 1，后面 repeat 到 F
        #   memory_size     : 时间 memory token 数量
        #
        # 如果 memory_types==1：
        #   所有输入共享同一组 memory token
        #
        # 如果 memory_types>1：
        #   存多组 memory token，可用 mem_idx 选择
        if memory_types == 1:
            self.memory_tokens = nn.Parameter(
                torch.randn(1, 1, bottleneck_size, 1, memory_size)
            )
        else:
            self.memory_tokens = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(1, 1, bottleneck_size, 1, memory_size))
                    for _ in range(memory_types)
                ]
            )

        # -----------------------------------
        # 输出层
        # -----------------------------------
        # 输入是 [B, bottleneck_size, F, T]
        # 经过 PReLU + 1x1 Conv2d
        # 输出 [B, output_size, F, T]
        #
        # 这里 2D conv 的 spatial 维就是 [F, T]
        self.output = nn.Sequential(
            nn.PReLU(),
            nn.Conv2d(bottleneck_size, output_size, 1),
        )

    def forward(self, input, ref_channel=None, mem_idx=None):
        """
        USES 前向传播。

        参数：
        ------
        input:
            [B, C, N, F, T]
            典型情况下：
                C = 1
                N = 2（real / imag）

        ref_channel:
            如果输入有多通道且某些 block 不做 channel modeling，
            可以指定参考通道。

        mem_idx:
            当 memory_types > 1 时，选择哪一组 memory token。

        返回：
        ------
        output:
            [B, output_size, F, T]
            通常 output_size=2，即输出 real / imag
        """
        # 读取输入 shape
        B, C, N, F, T = input.shape

        # =========================================================
        # 1) LayerNorm + Bottleneck projection
        # =========================================================
        # 先把输入 reshape 成 [B*C, N, F*T]
        # 这样就可以用 ChannelwiseLayerNorm 和 Conv1d 统一处理
        #
        # ChannelwiseLayerNorm(input_size):
        #   对 N 这个特征维做归一化
        output = self.layer_norm(input.reshape(B * C, N, -1))

        # 1x1 Conv1d: N -> bottleneck_size
        # 输出 shape: [B*C, bottleneck_size, F*T]
        output = self.bottleneck_conv1x1(output)

        # reshape 回 5D:
        # [B, C, bottleneck_size, F, T]
        output = output.reshape(B, C, -1, F, T)

        # bn = bottleneck feature dim
        bn = output.size(2)

        # =========================================================
        # 2) Segment processing
        # =========================================================
        # 把时间维 T 按 segment_size 切成若干段
        num_seg, res = divmod(T, self.segment_size)

        # 如果最后一段不满一个完整 segment，就在时间末尾 pad 到整段
        if res > 0:
            output = nn.functional.pad(output, (0, self.segment_size - res))
            num_seg += 1

        # 训练阶段如果 segment 数少于 2，会给 warning
        # 说明输入太短，sequence 建模意义不大
        if self.training and num_seg < 2:
            warnings.warn(f"Input too short for training: {T}")

        # reshape 后：
        # [B, C, bn, F, num_seg, segment_size]
        #
        # 相当于把时间维 T 拆成：
        #   num_seg 段
        #   每段长度 segment_size
        output = output.reshape(B, C, bn, F, num_seg, self.segment_size)

        # 用来存每个 segment 处理完后的结果
        ret = []

        # mem 表示跨 segment 传递的 memory token
        mem = None

        # =========================================================
        # 3) 逐 segment 处理
        # =========================================================
        for n in range(num_seg):
            # 当前 segment:
            # out shape = [B, C, bn, F, segment_size]
            out = output[..., n, :]

            # 第一个 segment：初始化 memory
            if mem is None:
                # 如果给了 mem_idx，则从 memory_tokens[mem_idx] 选
                if mem_idx is not None:
                    mem = self.memory_tokens[mem_idx].repeat(B, C, 1, F, 1)

                # 如果定义了多个 memory type，但没指定 mem_idx
                # 默认取第 0 个
                elif self.memory_types > 1:
                    mem = self.memory_tokens[0].repeat(B, C, 1, F, 1)

                # 只有一种 memory
                else:
                    mem = self.memory_tokens.repeat(B, C, 1, F, 1)

                # 在时间维拼接 memory + 当前 segment
                # mem: [B,C,bn,F,memory_size]
                # out: [B,C,bn,F,segment_size]
                # cat 后:
                #      [B,C,bn,F,memory_size+segment_size]
                out = torch.cat([mem, out], dim=-1)

            # 后续 segment：使用上一段留下来的 mem
            else:
                # 如果当前 C 比 mem 的通道数大，就重复扩展
                # 一般用不到，主要是做鲁棒处理
                if mem.size(1) < C:
                    mem = mem.repeat(1, C // mem.size(1), 1, 1, 1)

                # 同样沿时间维拼接
                out = torch.cat([mem, out], dim=-1)

            # =====================================================
            # 4) 多个 ATFBlock
            # =====================================================
            # 每个 block 会在 [freq, time, (optional channel)] 上建模
            for block in self.atf_blocks:
                out = block(out, ref_channel=ref_channel)

            # =====================================================
            # 5) 拆回 memory / current output
            # =====================================================
            # 前 memory_size 帧作为新的 memory，传给下一个 segment
            mem = out[..., : self.memory_size]

            # 后半部分才是当前 segment 的有效输出
            out = out[..., self.memory_size :]

            # 收集当前 segment 的输出
            ret.append(out)

        # =========================================================
        # 6) 拼回完整时间轴
        # =========================================================
        # ret 里每个元素 shape:
        #   [B, C, bn, F, segment_size]
        #
        # 拼接后：
        #   [B, C, bn, F, num_seg * segment_size]
        output = torch.cat(ret, dim=-1)

        # 去掉之前为了整除 segment_size 补的 pad，只保留原始 T
        output = output[..., :T]

        # =========================================================
        # 7) 输出层
        # =========================================================
        # 先在通道维 C 上求平均：
        # output.mean(1) -> [B, bn, F, T]
        #
        # 然后用 output head 映射到 output_size
        output = self.output(output.mean(1))

        # 最终输出：
        # [B, output_size, F, T]
        return output


# ============================================================
# ATF Block
# ============================================================
# 名字可理解为：
#   A/T/F block 中的时频建模模块
#
# 每个 block 做三件事：
#   1) 频率路径建模
#   2) 时间路径建模
#   3) 可选通道建模
#
# 输入输出 shape 都保持 [B, C, N, F, T]
# ============================================================
class ATFBlock(nn.Module):
    def __init__(
        self,
        input_size,
        rnn_type="lstm",
        hidden_size=128,
        att_heads=4,
        dropout=0.0,
        activation="relu",
        bidirectional=True,
        norm_type="cLN",
        ch_mode="att",
        ch_att_dim=256,
        eps=1e-5,
        with_channel_modeling=True,
    ):
        super().__init__()

        # 这里给频率路径和时间路径共用一套 transformer 配置
        # activation 这里传 "linear"，一般意味着 transformer 内部最后层不额外加激活
        kwargs = dict(
            rnn_type=rnn_type,
            input_size=input_size,
            att_heads=att_heads,
            hidden_size=hidden_size,
            dropout=dropout,
            activation="linear",
            bidirectional=bidirectional,
            norm=norm_type,
        )

        # 频率路径建模
        # 输入序列长度是 freq，特征维是 N
        self.freq_nn = SingleTransformer(**kwargs)

        # 时间路径建模
        # 输入序列长度是 time，特征维是 N
        self.temporal_nn = SingleTransformer(**kwargs)

        self.with_channel_modeling = with_channel_modeling
        self.ch_mode = ch_mode

        # 可选通道建模模块
        if with_channel_modeling:
            if ch_mode == "att":
                self.channel_nn = ChannelAttention(
                    input_dim=input_size,
                    att_heads=att_heads,
                    att_dim=ch_att_dim,
                    activation=activation,
                    eps=eps,
                )
            elif ch_mode == "tac":
                self.channel_nn = ChannelTAC(input_dim=input_size, eps=eps)
            else:
                raise NotImplementedError(ch_mode)

    def forward(self, input, ref_channel=None):
        """
        输入:
            input: [B, C, N, F, T]

        输出:
            output: [B, C, N, F, T]

        流程：
            - 如果不做 channel modeling，则先把多通道压成单通道
            - 频率路径建模
            - 时间路径建模
            - 如果启用 channel modeling，再做跨通道融合
        """
        # 如果不做通道建模：
        # 需要先把 C 维处理掉，否则后面只做 freq/time 路径
        if not self.with_channel_modeling:
            # 多通道且指定了 ref_channel：只取参考通道
            if input.size(1) > 1 and ref_channel is not None:
                input = input[:, ref_channel].unsqueeze(1)

            # 否则直接对通道维求平均
            else:
                input = input.mean(dim=1, keepdim=True)

        B, C, N, F, T = input.shape

        # 把 [B,C,N,F,T] 合并成 [B*C,N,F,T]
        output = input.reshape(B * C, N, F, T).contiguous()

        # 先做频率路径
        output = self.freq_path_process(output)

        # 再做时间路径
        output = self.time_path_process(output)

        # reshape 回 5D
        output = output.contiguous().reshape(B, C, N, F, T)

        # 如果开启 channel modeling，再做通道融合
        if self.with_channel_modeling:
            output = self.channel_nn(output, ref_channel=ref_channel)

        return output

    def freq_path_process(self, x):
        """
        频率路径建模。

        输入:
            x: [batch, N, F, T]

        目标：
            对每个时间帧 t，把频率维 F 当作序列长度，
            特征维为 N，送进 Transformer。

        过程：
            [batch, N, F, T]
            -> [batch, T, F, N]
            -> [batch*T, F, N]
            -> freq_nn
            -> [batch*T, F, N]
            -> [batch, T, F, N]
            -> [batch, N, F, T]
        """
        batch, N, freq, time = x.shape

        # 把每个 time slice 看成一个独立样本，对 freq 维做序列建模
        x = x.permute(0, 3, 2, 1).reshape(batch * time, freq, N)

        # transformer over frequency
        x = self.freq_nn(x)

        # reshape 回原始布局
        x = x.reshape(batch, time, freq, N).permute(0, 3, 2, 1)

        return x.contiguous()

    def time_path_process(self, x):
        """
        时间路径建模。

        输入:
            x: [batch, N, F, T]

        目标：
            对每个频率 bin f，把时间维 T 当作序列长度，
            特征维为 N，送进 Transformer。

        过程：
            [batch, N, F, T]
            -> [batch, F, T, N]
            -> [batch*F, T, N]
            -> temporal_nn
            -> [batch*F, T, N]
            -> [batch, F, T, N]
            -> [batch, N, F, T]
        """
        batch, N, freq, time = x.shape

        # 把每个频率 bin 看成一个独立样本，对时间维做序列建模
        x = x.permute(0, 2, 3, 1).reshape(batch * freq, time, N)

        # transformer over time
        x = self.temporal_nn(x)

        # reshape 回原始布局
        x = x.reshape(batch, freq, time, N).permute(0, 3, 1, 2)

        return x.contiguous()


# ============================================================
# ChannelAttention
# ============================================================
# 在通道维 C 上做 attention。
#
# 输入:
#   x: [B, C, N, F, T]
#
# 核心思想：
#   对每个 time / freq 位置，学习不同通道之间如何相互融合。
#
# 输出:
#   与输入同 shape，并带残差连接： output + x
# ============================================================
class ChannelAttention(nn.Module):
    def __init__(self, input_dim, att_heads=4, att_dim=256, activation="relu", eps=1e-5):
        super().__init__()

        self.att_heads = att_heads
        self.att_dim = att_dim
        self.activation = activation

        # 要保证 input_dim 能整除 att_heads，
        # 因为后面会拆 head
        assert input_dim % att_heads == 0

        # Q 投影：input_dim -> att_dim
        self.attn_conv_Q = nn.Sequential(
            nn.Linear(input_dim, att_dim),
            get_layer(activation)(),
            LayerNormalization(att_dim, dim=-1, total_dim=5, eps=eps),
        )

        # K 投影：input_dim -> att_dim
        self.attn_conv_K = nn.Sequential(
            nn.Linear(input_dim, att_dim),
            get_layer(activation)(),
            LayerNormalization(att_dim, dim=-1, total_dim=5, eps=eps),
        )

        # V 投影：input_dim -> input_dim
        self.attn_conv_V = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            get_layer(activation)(),
            LayerNormalization(input_dim, dim=-1, total_dim=5, eps=eps),
        )

        # 多头拼接后的线性投影
        self.attn_concat_proj = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            get_layer(activation)(),
            LayerNormalization(input_dim, dim=-1, total_dim=5, eps=eps),
        )

    def __getitem__(self, key):
        """
        允许用 self["attn_concat_proj"] 这种写法访问模块。
        本质上等价于 getattr(self, key)。
        """
        return getattr(self, key)

    def forward(self, x, ref_channel=None):
        """
        输入:
            x: [B, C, N, F, T]

        输出:
            [B, C, N, F, T]

        流程概括：
            1) 调整维度到 [B, T, C, F, N]
            2) 对最后一维 N 做线性投影，得到 Q/K/V
            3) 按 head 拆分
            4) 在通道维 C 上做 attention
            5) 聚合 V
            6) 多头拼接并投影
            7) reshape 回原形状并加残差
        """
        B, C, N, F, T = x.shape

        # 调整到 [B, T, C, F, N]
        # 这样最后一维 N 正好适合 Linear
        batch = x.permute(0, 4, 1, 3, 2)

        # -----------------------------------
        # Q: [B, T, C, F, att_dim]
        # 再 reshape / permute 成：
        #    [B, H, T, C, F, att_dim_per_head]
        # -----------------------------------
        Q = (
            self.attn_conv_Q(batch)
            .reshape(B, T, C, F, -1, self.att_heads)
            .permute(0, 5, 1, 2, 3, 4)
            .contiguous()
        )

        # K 同理
        K = (
            self.attn_conv_K(batch)
            .reshape(B, T, C, F, -1, self.att_heads)
            .permute(0, 5, 1, 2, 3, 4)
            .contiguous()
        )

        # V 的总维度保持 input_dim，
        # reshape 后也是按多头拆开：
        # [B, H, T, C, F, dim_per_head]
        V = (
            self.attn_conv_V(batch)
            .reshape(B, T, C, F, -1, self.att_heads)
            .permute(0, 5, 1, 2, 3, 4)
            .contiguous()
        )

        # V 最后两维合起来相当于每个 head 的 embedding 维度
        emb_dim = V.size(-2) * V.size(-1)

        # -----------------------------------
        # 通道注意力矩阵
        # -----------------------------------
        # einsum:
        #   Q: [B,H,T,C,F,n]
        #   K: [B,H,T,E,F,n]
        #
        # 输出 attn_mat: [B,H,C,E]
        #
        # 这里把 T / F / head_dim 等信息汇聚掉，
        # 得到“通道 c 对通道 e 的注意力权重”
        attn_mat = torch.einsum(
            "bhtcfn,bhtefn->bhce",
            Q / T,
            K / emb_dim**0.5,
        )

        # 对最后一个通道维 softmax，得到注意力分布
        attn_mat = nn.functional.softmax(attn_mat, dim=-1)

        # 用注意力矩阵加权 V
        # 结果仍是 [B,H,T,C,F,n]
        V = torch.einsum("bhce,bhtefn->bhtcfn", attn_mat, V)

        # 把多头拼回去：
        # unbind(dim=1) 得到 H 个 [B,T,C,F,n]
        # 在最后一维拼接回 input_dim
        batch = torch.cat(V.unbind(dim=1), dim=-1)

        # 再做一个线性投影融合多头信息
        batch = self["attn_concat_proj"](batch)

        # 回到 [B, C, N, F, T]，并加残差
        return batch.permute(0, 2, 4, 3, 1) + x


# ============================================================
# ChannelTAC
# ============================================================
# 另一种通道建模方式，不用 attention，
# 而是：
#   每个通道先做 transform
#   再求通道均值
#   然后把每个通道特征和全局均值拼起来
#   再映射回 input_dim
#
# 输出同样是残差形式。
# ============================================================
class ChannelTAC(nn.Module):
    def __init__(self, input_dim, eps=1e-5):
        super().__init__()

        # 隐层维度设为 3 倍 input_dim
        hidden_dim = input_dim * 3

        # 对每个通道特征做变换
        self.transform = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.PReLU(),
        )

        # 对通道均值再做一层变换
        self.average = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.PReLU(),
        )

        # 拼接 [单通道特征, 通道均值特征] 后映射回 input_dim
        self.concat = nn.Sequential(
            nn.Linear(hidden_dim * 2, input_dim),
            nn.PReLU(),
            LayerNormalization(input_dim, dim=-1, total_dim=5, eps=eps),
        )

    def forward(self, x, ref_channel=None):
        """
        输入:
            x: [B, C, N, F, T]

        输出:
            [B, C, N, F, T]

        流程：
            1) 调整到 [B, T, C, F, N]
            2) 对每个通道做 transform
            3) 在通道维求平均，得到共享上下文
            4) 把单通道特征和共享上下文拼接
            5) 映射回 input_dim
            6) 回原 shape 并加残差
        """
        # [B, C, N, F, T] -> [B, T, C, F, N]
        batch = x.contiguous().permute(0, 4, 1, 3, 2)

        # 每个通道先做非线性变换
        out = self.transform(batch)

        # 在通道维 C 上求平均，得到全局通道上下文
        # shape: [B,T,1,F,hidden_dim]
        out_mean = self.average(out.mean(dim=2, keepdim=True)).expand_as(out)

        # 拼接单通道特征和全局均值特征
        out = self.concat(torch.cat([out, out_mean], dim=-1))

        # 回到 [B,C,N,F,T]，并加残差
        out = out.permute(0, 2, 4, 3, 1) + x

        return out


# ============================================================
# LayerNormalization
# ============================================================
# 这是一个通用 LayerNorm 实现，
# 可以指定在哪个维度 dim 上做 normalize。
#
# 例如：
#   total_dim=5, dim=-1
# 表示输入是 5 维张量，并在最后一维上做归一化。
#
# gamma / beta 的 shape 会自动构造成只在目标维度上有长度，
# 其他维度都是 1，方便 broadcast。
# ============================================================
class LayerNormalization(nn.Module):
    def __init__(self, input_dim, dim=1, total_dim=4, eps=1e-5):
        super().__init__()

        # 允许 dim 是负数，比如 -1 表示最后一维
        self.dim = dim if dim >= 0 else total_dim + dim

        # 构造 gamma / beta 参数 shape
        # 例如 total_dim=5, dim=-1(即4), input_dim=256
        # -> param_size = [1,1,1,1,256]
        param_size = [1 if ii != self.dim else input_dim for ii in range(total_dim)]

        self.gamma = nn.Parameter(torch.Tensor(*param_size).to(torch.float32))
        self.beta = nn.Parameter(torch.Tensor(*param_size).to(torch.float32))

        nn.init.ones_(self.gamma)
        nn.init.zeros_(self.beta)

        self.eps = eps

    def forward(self, x):
        """
        输入:
            x: 任意 total_dim 维张量，但至少要覆盖 self.dim

        输出:
            在指定维度上做过归一化的张量

        公式：
            mu  = mean(x, dim=self.dim)
            std = sqrt(var(x, dim=self.dim) + eps)
            x_hat = ((x - mu) / std) * gamma + beta
        """
        if x.ndim - 1 < self.dim:
            raise ValueError(
                f"Expect x to have {self.dim + 1} dimensions, but got {x.ndim}"
            )

        # 均值
        mu_ = x.mean(dim=self.dim, keepdim=True)

        # 标准差（这里用 var + sqrt）
        std_ = torch.sqrt(x.var(dim=self.dim, unbiased=False, keepdim=True) + self.eps)

        # normalize + affine
        x_hat = ((x - mu_) / std_) * self.gamma + self.beta

        return x_hat