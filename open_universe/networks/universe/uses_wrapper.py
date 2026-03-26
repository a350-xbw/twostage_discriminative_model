# =========================
# FILE: uses_wrapper.py
# =========================
# Copyright 2024 LY Corporation
# Licensed under the Apache License, Version 2.0
"""
USES Wrapper (multi-fs, minimal config)

整体流程：
- Universe 只对 mix waveform 做 normalize，然后把 normalized-domain 的 x_wav 和 fs 传进来
- Wrapper 内部先做 STFT（按 ms -> 动态换算到不同 fs 的 n_fft / hop）
- 得到 noisy 的复频谱 RI 表示后，送进 USES
- USES 输出增强后的复频谱 RI
- 可选：和 noisy RI 做 residual-like blend（训练前期 warm start，后期 fade out）
- 可选：只用模型输出幅度，phase 直接锁到 noisy phase
- 可选：做 STFT consistency projection（train 可用 STE，eval 可真投影）
- 最后 iSTFT 回 waveform（仍然处于 normalized-domain）

这个 wrapper 不只是输出 y_est，
还会同时输出：
- cond_pyr: 给下游 conditioner / pyramid 用的多尺度特征
- y_cond_cplx: 最终用于 conditioner 的复频谱表示
- h: 调试 / 分析中间量
- mask_mag: 一个简单的 magnitude-like 特征
"""

import os
from typing import Tuple, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

# 优先相对导入 USES
# 如果当前文件不是以 package 方式运行，退回绝对导入
try:
    from .uses import USES
except ImportError:
    from open_universe.networks.universe.uses import USES


def _is_rank0() -> bool:
    """
    只在 DDP / 多卡训练时让 rank0 打印日志，避免多进程刷屏。
    如果没有设置 RANK 环境变量，默认按单卡 rank0 处理。
    """
    return int(os.environ.get("RANK", "0")) == 0


class USESConditionerWrapper(nn.Module):
    def __init__(
        self,
        # -------------------------
        # STFT (ms-based)
        # -------------------------
        # 用毫秒定义窗长和 hop，便于多采样率统一“时间分辨率”
        # 例如：
        #   16k + 32ms -> n_fft ~= 512
        #   48k + 32ms -> n_fft ~= 1536
        stft_win_ms: float = 32.0,
        stft_hop_ms: float = 16.0,

        # -------------------------
        # USES architecture
        # -------------------------
        # 下面这些基本都是 USES 主体网络的结构超参数
        input_size: int = 2,
        output_size: int = 2,
        bottleneck_size: int = 64,
        num_blocks: int = 6,
        num_spatial_blocks: int = 3,
        segment_size: int = 64,
        memory_size: int = 20,
        memory_types: int = 1,
        rnn_type: str = "lstm",
        hidden_size: int = 128,
        att_heads: int = 4,
        dropout: float = 0.0,
        activation: str = "relu",
        bidirectional: bool = True,
        norm_type: str = "cLN",
        ch_mode: str = "att",
        ch_att_dim: int = 256,
        eps: float = 1e-5,

        # -------------------------
        # Mapping / phase
        # -------------------------
        # True:
        #   模型输出复谱后，只取其幅度，phase 直接使用 noisy 的 phase
        # False:
        #   模型直接输出完整 RI 复谱，不锁 noisy phase
        use_noisy_phase: bool = True,

        # -------------------------
        # Residual-like warm start (RI blend)
        # beta = 1 -> use noisy RI; beta = 0 -> use pred RI
        # 训练早期更多依赖 noisy，后面逐步 fade 到模型预测
        # set 0 则关闭
        # -------------------------
        residual_blend_steps: int = 20000,

        # -------------------------
        # STFT consistency
        # mode: "none" | "eval_only" | "always" | "ste_train"
        # -------------------------
        # consistency 的迭代投影步数
        stft_consistency_steps: int = 1,
        # 是否对 consistency 输入 detach，避免该支路影响原始 spec 的梯度
        stft_consistency_detach_input: bool = False,
        # consistency 应用模式
        stft_consistency_mode: str = "ste_train",

        # -------------------------
        # Stability (optional)
        # -------------------------
        # 是否强制 USES 本体在 fp32 下跑，避免 amp/fp16 数值不稳
        force_uses_fp32: bool = True,
        # 是否对 USES 输入做 clamp
        clamp_uses_input: bool = False,
        clamp_value: float = 10.0,
        # 是否对 USES 输入（RI）做 RMS 归一化
        normalize_uses_input: bool = False,
        uses_input_rms_target: float = 1.0,
        # scale 的上下限，防止过度缩放
        uses_input_rms_clamp: Tuple[float, float] = (0.2, 20.0),

        # -------------------------
        # Debug
        # -------------------------
        debug_print: bool = False,
        debug_print_first_n_epochs: int = 5,
        debug_print_one_fs: Optional[int] = None,
        debug_print_train: bool = True,

        # 接住 hydra 里多余但本类不显式使用的参数，避免 instantiate 报错
        **kwargs,
    ):
        super().__init__()

        # 安全忽略额外参数，不保存
        _ = kwargs

        # -------------------------
        # 保存配置
        # -------------------------
        self.stft_win_ms = float(stft_win_ms)
        self.stft_hop_ms = float(stft_hop_ms)

        self._use_noisy_phase = bool(use_noisy_phase)

        self.residual_blend_steps = int(residual_blend_steps)

        self.stft_consistency_steps = int(stft_consistency_steps)
        self.stft_consistency_detach_input = bool(stft_consistency_detach_input)
        self.stft_consistency_mode = str(stft_consistency_mode)

        self.force_uses_fp32 = bool(force_uses_fp32)
        self.clamp_uses_input = bool(clamp_uses_input)
        self.clamp_value = float(clamp_value)

        self.normalize_uses_input = bool(normalize_uses_input)
        self.uses_input_rms_target = float(uses_input_rms_target)
        self.uses_input_rms_clamp = (
            float(uses_input_rms_clamp[0]),
            float(uses_input_rms_clamp[1]),
        )

        self.debug_print = bool(debug_print)
        self.debug_print_first_n_epochs = int(debug_print_first_n_epochs)
        self.debug_print_one_fs = int(debug_print_one_fs) if debug_print_one_fs is not None else None
        self.debug_print_train = bool(debug_print_train)

        # 当前 epoch 的占位 buffer
        # 注意：这里只注册了 _current_epoch，但它要由外部训练逻辑更新才有意义
        self.register_buffer("_current_epoch", torch.tensor(0, dtype=torch.long), persistent=False)

        # -------------------------
        # cache / debug book-keeping
        # -------------------------
        # hann window cache，key=win_length
        self._hann_cache: Dict[int, torch.Tensor] = {}

        # 防止同一个 epoch+fs 重复打印很多次
        self._printed_dbg_epoch_fs_train: Dict[Tuple[int, int], bool] = {}
        self._printed_dbg_epoch_fs_eval: Dict[Tuple[int, int], bool] = {}

        # -------------------------
        # USES 主体网络
        # -------------------------
        self.uses = USES(
            input_size=input_size,
            output_size=output_size,
            bottleneck_size=bottleneck_size,
            num_blocks=num_blocks,
            num_spatial_blocks=num_spatial_blocks,
            segment_size=segment_size,
            memory_size=memory_size,
            memory_types=memory_types,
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
        )

    # -------------------------
    # step hook
    # -------------------------
    def set_step(self, step: int):
        """
        由外部训练循环（例如 Universe）传入当前 global step。
        主要给 residual_blend_steps 用，让 beta 随 step 线性衰减。
        """
        self._current_step = int(step)

    # -------------------------
    # helpers
    # -------------------------
    def _compute_stft_params(self, fs: int) -> Tuple[int, int, int]:
        """
        根据采样率 fs 和 ms-based 参数，计算：
        - n_fft
        - hop_length
        - win_length

        这里用 max 做下限保护：
        - n_fft 至少 16
        - hop 至少 1
        """
        n_fft = max(16, int(round(fs * self.stft_win_ms / 1000.0)))
        hop = max(1, int(round(fs * self.stft_hop_ms / 1000.0)))
        win = n_fft
        return n_fft, hop, win

    def _get_hann(self, win_length: int, device: torch.device) -> torch.Tensor:
        """
        获取 Hann 窗，先缓存在 CPU，再按需搬到 device。
        这样可以避免每次 forward 都重新构造 window。

        返回 dtype 固定为 float32。
        """
        w = self._hann_cache.get(win_length, None)
        if w is None or w.device.type != "cpu":
            w = torch.hann_window(
                win_length,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            self._hann_cache[win_length] = w
        return w.to(device=device, dtype=torch.float32, non_blocking=True)

    def wav_to_spec(self, x_wav: torch.Tensor, fs: Optional[int] = None) -> torch.Tensor:
        """
        把波形转成 wrapper 内部统一使用的复频谱表示。

        输入:
            x_wav: [B,1,T] 或 [B,T]
            fs: int / tensor / None

        输出:
            x_cplx_5d: [B,2,1,F,T]
                其中：
                - dim1=2 表示 real / imag
                - dim2=1 是一个占位 channel 维
        """
        if x_wav.ndim == 3:
            assert x_wav.shape[1] == 1, f"Expected [B,1,T], got {tuple(x_wav.shape)}"
            x_wav = x_wav.squeeze(1)  # -> [B,T]
        elif x_wav.ndim != 2:
            raise ValueError(f"Invalid x_wav shape: {tuple(x_wav.shape)}")

        # 如果没有给 fs，则尝试从 self.fs_default 取，默认退到 16000
        if fs is None:
            fs = int(getattr(self, "fs_default", 16000))

        # 支持 fs 是 tensor
        if isinstance(fs, torch.Tensor):
            fs = int(fs[0].item()) if fs.ndim > 0 else int(fs.item())
        else:
            fs = int(fs)

        device = x_wav.device
        n_fft, hop_length, win_length = self._compute_stft_params(fs)
        window = self._get_hann(win_length, device=device)

        # 禁用 autocast，确保 STFT 用 fp32，避免数值误差放大
        with torch.amp.autocast(device_type="cuda", enabled=False):
            x_spec = torch.stft(
                x_wav.float(),
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=True,
                pad_mode="reflect",
                return_complex=True,
                normalized=False,
                onesided=True,
            )  # [B,F,T]

            # 拆成 real/imag，再插入一个占位维度 -> [B,2,1,F,T]
            x_cplx_5d = torch.stack([x_spec.real, x_spec.imag], dim=1).unsqueeze(2)

        return x_cplx_5d

    def spec_to_wav(
        self,
        x_cplx_5d: torch.Tensor,
        fs: Optional[int] = None,
        length: Optional[int] = None,
    ) -> torch.Tensor:
        """
        把 wrapper 格式的复频谱 [B,2,1,F,T] 转回波形。

        输入:
            x_cplx_5d: [B,2,1,F,T]
            fs: int / tensor / None
            length: 可选的输出长度（通常用原始 waveform 长度）

        输出:
            x_wav: [B,T]
        """
        if x_cplx_5d.ndim != 5 or x_cplx_5d.shape[1] != 2 or x_cplx_5d.shape[2] != 1:
            raise ValueError(f"Invalid x_cplx_5d shape: {tuple(x_cplx_5d.shape)}")

        if fs is None:
            fs = int(getattr(self, "fs_default", 16000))

        if isinstance(fs, torch.Tensor):
            fs = int(fs[0].item()) if fs.ndim > 0 else int(fs.item())
        else:
            fs = int(fs)

        device = x_cplx_5d.device
        n_fft, hop_length, win_length = self._compute_stft_params(fs)
        window = self._get_hann(win_length, device=device)

        # [B,2,1,F,T] -> [B,2,F,T]
        x_ri = x_cplx_5d.squeeze(2).float()

        # real/imag -> complex [B,F,T]
        x_spec = torch.complex(x_ri[:, 0], x_ri[:, 1])

        with torch.amp.autocast(device_type="cuda", enabled=False):
            x_wav = torch.istft(
                x_spec,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=True,
                length=length,
            )
        return x_wav

    def spec_resample_freq(self, x_cplx_5d: torch.Tensor, out_freq_bins: int) -> torch.Tensor:
        """
        在频率维上对复频谱做插值重采样。

        输入:
            x_cplx_5d: [B,2,1,F,T]

        输出:
            [B,2,1,out_F,T]

        注意：
        这里只是对 real/imag 平面做 bilinear interpolate，
        是“数值插值”，不是严格物理意义上的频谱重采样。
        """
        if x_cplx_5d.ndim != 5:
            raise ValueError(f"Invalid shape: {tuple(x_cplx_5d.shape)}")

        B, C, D, Freq, Time = x_cplx_5d.shape

        # 去掉占位维度
        x = x_cplx_5d.squeeze(2)  # [B,2,F,T]

        # 只改 F，不改 T
        x = F.interpolate(
            x,
            size=(out_freq_bins, Time),
            mode="bilinear",
            align_corners=False,
        )

        return x.unsqueeze(2)

    def _normalize_uses_input(self, x_ri_fp32: torch.Tensor):
        """
        对 USES 输入的 RI 谱做全局 RMS 归一化。

        输入:
            x_ri_fp32: [B,2,F,T]

        步骤:
            rms = sqrt(mean(x^2))
            scale = clamp(rms / target)
            x_norm = x / scale_detach

        注意:
        - scale detach 后再除，避免网络通过 scale 分支走奇怪梯度
        - 后面 pred_ri 会再乘回 xscale，恢复原始量纲
        """
        rms = (x_ri_fp32.square().mean(dim=(1, 2, 3), keepdim=True) + 1e-12).sqrt()
        scale = (rms / self.uses_input_rms_target).clamp(
            self.uses_input_rms_clamp[0],
            self.uses_input_rms_clamp[1],
        )
        scale_det = scale.detach()
        x_norm = x_ri_fp32 / scale_det
        return x_norm, scale_det

    def _project_to_consistent_spec(
        self,
        spec: torch.Tensor,
        *,
        n_fft: int,
        hop_length: int,
        win_length: int,
        window: torch.Tensor,
        length: int,
        steps: int,
        detach_input: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        把一个复频谱 spec 投影到更“consistent”的 STFT 空间。

        原理：
            spec -> istft -> y -> stft -> spec'
        如有多步，则反复迭代。

        输入:
            spec: [B,F,T] complex
            steps: consistency 迭代次数
            detach_input:
                True  -> 先把 spec detach，再做投影
                False -> 保留梯度关系

        返回:
            spec_c: 投影后的频谱
            y:      最后一次 istft 得到的波形

        说明：
        - 如果 steps<=0，不做投影，只直接 istft 一次
        """
        if steps <= 0:
            y = torch.istft(
                spec,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=True,
                length=length,
            )
            return spec, y

        spec_c = spec.detach() if detach_input else spec
        y = None

        for _ in range(int(steps)):
            y = torch.istft(
                spec_c,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=True,
                length=length,
            )
            spec_c = torch.stft(
                y,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=True,
                return_complex=True,
            )

        return spec_c, y

    def _want_debug_print(self, fs: int, is_train: bool) -> bool:
        """
        控制当前 forward 是否打印 debug。

        条件包括：
        - debug_print=True
        - 只在 rank0 打
        - 只打前 N 个 epoch
        - 如果设置了 debug_print_one_fs，则只打印那个 fs
        - 如果是 train 且 debug_print_train=False，则不打印 train
        - 同一个 epoch + fs 只打印一次
        """
        if (not self.debug_print) or (not _is_rank0()):
            return False

        ep = int(self._current_epoch.item())

        if self.debug_print_first_n_epochs > 0 and ep >= self.debug_print_first_n_epochs:
            return False

        if self.debug_print_one_fs is not None and int(fs) != int(self.debug_print_one_fs):
            return False

        if is_train and (not self.debug_print_train):
            return False

        gate = (ep, int(fs))
        book = self._printed_dbg_epoch_fs_train if is_train else self._printed_dbg_epoch_fs_eval

        if book.get(gate, False):
            return False

        book[gate] = True
        return True

    # -------------------------
    # forward
    # -------------------------
    def forward(self, x, fs: Optional[int] = None):
        """
        主前向过程。

        输入:
            x:  [B,1,T] 或 [B,T]，normalized-domain waveform
            fs: 当前 batch 的采样率（要求同 batch 内 fs 一致）

        输出:
            cond_pyr:   一个 list，多尺度 conditioner 特征
            y_cond_cplx:[B,2,1,F,T]，最终使用的复谱
            h:          中间信息字典
            mask_mag:   [B,1,F,T]，简单 magnitude-like 特征

        主要流程：
            1) waveform -> STFT -> noisy_ri
            2) noisy_ri -> USES -> pred_ri
            3) 可选输入归一化回乘
            4) 可选 residual warm start: enh_ri = blend(pred_ri, noisy_ri)
            5) RI -> complex
            6) 可选 noisy phase lock
            7) 可选 STFT consistency
            8) iSTFT -> y_est
            9) 构造 cond_pyr / y_cond_cplx / mask_mag
        """
        x_wav = x

        # 接受 [B,1,T] 或 [B,T]
        if x_wav.ndim == 3:
            assert x_wav.shape[1] == 1
            x_wav = x_wav.squeeze(1)  # -> [B,T]
        elif x_wav.ndim != 2:
            raise ValueError(f"Invalid x_wav shape: {tuple(x_wav.shape)}")

        # 处理 fs
        if fs is None:
            fs = int(getattr(self, "fs_default", 16000))
        if isinstance(fs, torch.Tensor):
            fs = int(fs[0].item()) if fs.ndim > 0 else int(fs.item())
        else:
            fs = int(fs)

        # 基本量
        B, T_wav = x_wav.shape
        device = x_wav.device

        # 当前 global step，用于 residual blend
        step = int(getattr(self, "_current_step", 0))

        # 是否需要 debug print
        want_dbg = False
        try:
            want_dbg = bool(self._want_debug_print(fs, is_train=bool(self.training)))
        except Exception:
            want_dbg = False

        # 根据 fs 计算 STFT 参数
        n_fft, hop_length, win_length = self._compute_stft_params(fs)

        # -------------------------
        # 1) STFT -> RI -> USES input
        # -------------------------
        with torch.amp.autocast(device_type="cuda", enabled=False):
            x_fp32 = x_wav.float()
            window = self._get_hann(win_length, device=device)

            # noisy waveform -> complex STFT
            noisy_spec = torch.stft(
                x_fp32,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=True,
                pad_mode="reflect",
                return_complex=True,
                normalized=False,
                onesided=True,
            )  # [B,F,T]

            # complex -> RI
            noisy_ri = torch.stack([noisy_spec.real, noisy_spec.imag], dim=1)  # [B,2,F,T]

            # USES 输入形状做成 [B,1,2,F,T]
            # 这里中间的 1 通常是“通道/参考通道”维度
            x_uses = noisy_ri.unsqueeze(1)

            # 可选：限制输入动态范围，避免极端值
            if self.clamp_uses_input:
                x_uses = x_uses.clamp(-self.clamp_value, self.clamp_value)

            # 可选：对 USES 输入 RI 做 RMS 归一化
            if self.normalize_uses_input:
                x_s = x_uses.squeeze(1)  # [B,2,F,T]
                x_s, xscale = self._normalize_uses_input(x_s)
                x_uses = x_s.unsqueeze(1)  # 回到 [B,1,2,F,T]
            else:
                xscale = None

        # -------------------------
        # 2) USES forward
        # -------------------------
        # 为了数值稳定，通常强制 fp32
        if self.force_uses_fp32:
            with torch.amp.autocast(device_type="cuda", enabled=False):
                pred_ri = self.uses(input=x_uses, ref_channel=0, mem_idx=None).float()  # [B,2,F,T]
        else:
            pred_ri = self.uses(input=x_uses, ref_channel=0, mem_idx=None).float()

        # 检查 USES 输出 shape 是否符合预期
        if pred_ri.ndim != 4 or pred_ri.shape[1] != 2:
            raise RuntimeError(
                f"[USES-WRAP] pred_ri shape unexpected: {tuple(pred_ri.shape)} "
                f"(expect [B,2,F,T])"
            )

        # 如果前面做了 USES 输入归一化，这里把输出量纲乘回去
        # 否则后面回 waveform 的幅度会不对
        if self.normalize_uses_input:
            if xscale is None:
                raise RuntimeError("[USES-WRAP] normalize_uses_input=True but xscale is None")
            pred_ri = pred_ri * xscale.to(device=pred_ri.device, dtype=pred_ri.dtype)

        # -------------------------
        # 3) residual-like warm start
        # -------------------------
        # beta: 1 -> 完全 noisy
        # beta: 0 -> 完全 pred
        # 随 step 线性下降
        S = int(getattr(self, "residual_blend_steps", 0) or 0)
        if S > 0:
            S = max(1, S)
            beta = max(0.0, 1.0 - float(step) / float(S))
            beta = min(1.0, beta)
            enh_ri = (1.0 - beta) * pred_ri + beta * noisy_ri
        else:
            beta = 0.0
            enh_ri = pred_ri

        # -------------------------
        # 4) RI -> complex
        # 5) 可选 noisy phase lock
        # 6) 可选 consistency
        # 7) iSTFT -> waveform
        # -------------------------
        with torch.amp.autocast(device_type="cuda", enabled=False):
            # [B,2,F,T] -> complex [B,F,T]
            enh_c = torch.complex(enh_ri[:, 0].float(), enh_ri[:, 1].float())

            # 如果锁 noisy phase：
            # - 幅度来自 enh_c
            # - phase 来自 noisy_spec
            if self._use_noisy_phase:
                mag = enh_c.abs()
                phase = torch.angle(noisy_spec)
                spec_raw = mag * torch.exp(1j * phase)
            else:
                spec_raw = enh_c

            # consistency mode
            mode = self.stft_consistency_mode.lower()

            # 不做 consistency
            if mode == "none" or self.stft_consistency_steps <= 0:
                spec_cons = spec_raw
                spec_used = spec_raw

                # 只是顺手算一个 y_cons，便于 h 里统一保存
                y_cons = torch.istft(
                    spec_used,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=window,
                    center=True,
                    length=T_wav,
                )
            else:
                # 先得到 consistency projection 后的频谱
                spec_cons, y_cons = self._project_to_consistent_spec(
                    spec_raw,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=window,
                    length=T_wav,
                    steps=self.stft_consistency_steps,
                    detach_input=self.stft_consistency_detach_input,
                )

                # eval_only:
                #   train 用 raw，eval 用 cons
                if mode == "eval_only":
                    spec_used = spec_cons if (not self.training) else spec_raw

                # always:
                #   train / eval 都直接用 cons
                elif mode == "always":
                    spec_used = spec_cons

                # ste_train:
                #   train 时 forward 用 cons，但 backward 让梯度走 raw
                #   eval 时直接用 cons
                elif mode == "ste_train":
                    spec_used = (spec_raw + (spec_cons - spec_raw).detach()) if self.training else spec_cons

                else:
                    raise ValueError(f"Unknown stft_consistency_mode={self.stft_consistency_mode}")

            # 最终用于回 waveform 的频谱
            y_est = torch.istft(
                spec_used,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=True,
                length=T_wav,
            )  # [B,T]

            # 构造 y_cond_cplx，格式与 wav_to_spec 一致：
            # [B,2,1,F,T]
            y_cond_cplx = torch.stack([spec_used.real, spec_used.imag], dim=1).unsqueeze(2)

            # -------------------------
            # 8) cond_pyr
            # -------------------------
            # 这里先取 pred_ri 的模长作为基础特征
            # feat: [B,1,F,T]
            feat = (
                pred_ri[:, 0].float().square() +
                pred_ri[:, 1].float().square() +
                1e-12
            ).sqrt().unsqueeze(1)

            # 预定义 5 个不同频率尺度
            # 每个尺度把 feat 插值到指定 Ft，然后 repeat 到指定通道数 Ct
            f_targets = [9, 18, 34, 66, 130]
            c_targets = [64, 64, 32, 16, 8]

            cond_pyr = []
            for Ft, Ct in zip(f_targets, c_targets):
                feat_i = F.interpolate(
                    feat,
                    size=(Ft, feat.shape[-1]),
                    mode="bilinear",
                    align_corners=False,
                )  # [B,1,Ft,T]

                cond_i = feat_i.repeat(1, Ct, 1, 1)  # [B,Ct,Ft,T]
                cond_pyr.append(cond_i)

            # 一个最简单的 magnitude-like mask 特征
            # 这里只是 clamp_min，不是真正意义上的 ratio mask
            mask_mag = feat.clamp_min(0.0)  # [B,1,F,T]

        # -------------------------
        # debug print
        # -------------------------
        if want_dbg:
            with torch.no_grad():
                print(f"[MULTI-FS DETECTED] step={step} fs={fs} train={int(self.training)}", flush=True)

                eps = 1e-8

                # 输入/输出 waveform RMS
                x_rms = float(x_wav.float().square().mean().sqrt().cpu().item())
                y_rms = float(y_est.float().square().mean().sqrt().cpu().item())

                # 输出相对输入的 RMS 比
                rms_ratio = y_rms / (x_rms + eps)
                rms_ratio_db = 20.0 * torch.log10(torch.tensor(rms_ratio + eps)).item()

                # phase-lock / raw spec 的平均幅度，相对 noisy 的比例
                mag_raw = spec_raw.abs().mean()
                mag_noisy = noisy_spec.abs().mean()
                mag_ratio = float((mag_raw / (mag_noisy + eps)).cpu().item())

                # 模型输出相对于 noisy RI 改了多少
                pred_delta = (pred_ri - noisy_ri).abs().mean()
                pred_base = noisy_ri.abs().mean()
                pred_delta_rel = float((pred_delta / (pred_base + eps)).cpu().item())

                # consistency 投影对 spec 改了多少
                cons_diff = (spec_cons - spec_raw).abs().mean()
                cons_rel = float((cons_diff / (mag_raw + eps)).cpu().item())

                # 输出峰值
                peak_y = float(y_est.abs().max().cpu().item())

                print(
                    f"[USES-WRAP][dbg] "
                    f"step={step} fs={fs} train={int(self.training)} "
                    f"beta={beta:.3f} mode={self.stft_consistency_mode} "
                    f"RMS x/y={x_rms:.3e}/{y_rms:.3e} "
                    f"ΔdB={rms_ratio_db:+.2f}dB "
                    f"mag_ratio={mag_ratio:.3f} "
                    f"predΔrel={pred_delta_rel:.3f} "
                    f"cons_rel={cons_rel:.3e} "
                    f"peak_y={peak_y:.3f}",
                    flush=True,
                )

        # 如果输入不是 float32，则尽量转回原 dtype
        if x_wav.dtype != torch.float32:
            y_est = y_est.to(x_wav.dtype)

        # 安全检查：确保长度对齐
        assert y_est.shape[-1] == T_wav, f"ISTFT length mismatch: {y_est.shape[-1]} vs {T_wav}"

        # -------------------------
        # 收集中间信息，便于上层训练 / debug
        # -------------------------
        h = {
            # USES 原始预测 RI
            "pred_ri": pred_ri,

            # noisy RI（即 STFT(x_wav) 的 RI）
            "noisy_ri": noisy_ri,

            # 当前 residual blend 的 beta
            "beta": pred_ri.new_tensor(beta),

            # phase lock / consistency 前的原始频谱
            "spec_raw": spec_raw,

            # consistency 投影后的频谱
            "spec_cons": spec_cons,

            # consistency 对应的 waveform
            "y_cons": y_cons,

            # 最终输出 waveform
            "y_est": y_est,

            # 是否使用 noisy phase
            "use_noisy_phase": pred_ri.new_tensor(1.0 if self._use_noisy_phase else 0.0),
        }

        return cond_pyr, y_cond_cplx, h, mask_mag