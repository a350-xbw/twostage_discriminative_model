# =========================
# FILE: uses_wrapper.py
# =========================
# Copyright 2024 LY Corporation
# Licensed under the Apache License, Version 2.0
"""
USES Wrapper (multi-fs, minimal config)

Pipeline (matches your Universe training):
- Universe normalizes ONLY mix waveform -> passes x_wav (normalized-domain) + fs
- Wrapper: STFT (ms-based) -> feed noisy RI to USES
- USES predicts enhanced complex spectrum (RI)
- Optional: blend with noisy RI (residual-like warm-start) and linearly fade out
- Optional: lock phase to noisy (use_noisy_phase)
- STFT-consistency projection (STE in train / real projection in eval)
- iSTFT back to waveform (still normalized-domain)
"""

import os
from typing import Tuple, Optional, Dict

import torch
import torch.nn as nn

try:
    from .uses import USES
except ImportError:
    from open_universe.networks.universe.uses import USES


def _is_rank0() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


class USESConditionerWrapper(nn.Module):
    def __init__(
        self,
        # -------------------------
        # STFT (ms-based)
        # -------------------------
        stft_win_ms: float = 32.0,
        stft_hop_ms: float = 16.0,

        # -------------------------
        # USES architecture
        # -------------------------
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
        use_noisy_phase: bool = True,

        # -------------------------
        # Residual-like warm start (RI blend)
        # beta = 1 -> use noisy RI; beta = 0 -> use pred RI
        # linear fade over residual_blend_epochs; set 0 to disable
        # -------------------------
        residual_blend_steps: int = 20000,

        # -------------------------
        # STFT consistency
        # mode: "none" | "eval_only" | "always" | "ste_train"
        # -------------------------
        stft_consistency_steps: int = 1,
        stft_consistency_detach_input: bool = False,
        stft_consistency_mode: str = "ste_train",

        # -------------------------
        # Stability (optional)
        # -------------------------
        force_uses_fp32: bool = True,
        clamp_uses_input: bool = False,
        clamp_value: float = 10.0,
        normalize_uses_input: bool = False,
        uses_input_rms_target: float = 1.0,
        uses_input_rms_clamp: Tuple[float, float] = (0.2, 20.0),

        # -------------------------
        # Debug
        # -------------------------
        debug_print: bool = False,
        debug_print_first_n_epochs: int = 5,
        debug_print_one_fs: Optional[int] = None,
        debug_print_train: bool = True,

        **kwargs,
    ):
        super().__init__()

        # ignore any extra hydra keys safely (but don't store them)
        _ = kwargs

        # cfg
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
        self.uses_input_rms_clamp = (float(uses_input_rms_clamp[0]), float(uses_input_rms_clamp[1]))

        self.debug_print = bool(debug_print)
        self.debug_print_first_n_epochs = int(debug_print_first_n_epochs)
        self.debug_print_one_fs = int(debug_print_one_fs) if debug_print_one_fs is not None else None
        self.debug_print_train = bool(debug_print_train)

        self.register_buffer("_current_epoch", torch.tensor(0, dtype=torch.long), persistent=False)

        # caches
        self._hann_cache: Dict[int, torch.Tensor] = {}
        self._printed_dbg_epoch_fs_train: Dict[Tuple[int, int], bool] = {}
        self._printed_dbg_epoch_fs_eval: Dict[Tuple[int, int], bool] = {}

        self.cond_proj = nn.Conv2d(2, 64, kernel_size=1, bias=True)

        # model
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
    # steps hook (Universe calls this)
    # -------------------------
    def set_step(self, step: int):
        self._current_step = int(step)
    # -------------------------
    # helpers
    # -------------------------
    def _compute_stft_params(self, fs: int) -> Tuple[int, int, int]:
        n_fft = max(16, int(round(fs * self.stft_win_ms / 1000.0)))
        hop = max(1, int(round(fs * self.stft_hop_ms / 1000.0)))
        win = n_fft
        return n_fft, hop, win

    def _get_hann(self, win_length: int, device: torch.device) -> torch.Tensor:
        w = self._hann_cache.get(win_length, None)
        if w is None or w.device.type != "cpu":
            w = torch.hann_window(win_length, device=torch.device("cpu"), dtype=torch.float32)
            self._hann_cache[win_length] = w
        return w.to(device=device, dtype=torch.float32, non_blocking=True)

    def _normalize_uses_input(self, x_ri_fp32: torch.Tensor):
        # x_ri_fp32: [B,2,F,T]
        rms = (x_ri_fp32.square().mean(dim=(1, 2, 3), keepdim=True) + 1e-12).sqrt()
        scale = (rms / self.uses_input_rms_target).clamp(self.uses_input_rms_clamp[0], self.uses_input_rms_clamp[1])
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
        if steps <= 0:
            y = torch.istft(
                spec, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                window=window, center=True, length=length
            )
            return spec, y

        spec_c = spec.detach() if detach_input else spec
        y = None
        for _ in range(int(steps)):
            y = torch.istft(
                spec_c, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                window=window, center=True, length=length
            )
            spec_c = torch.stft(
                y, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                window=window, center=True, return_complex=True
            )
        return spec_c, y

    def _want_debug_print(self, fs: int, is_train: bool) -> bool:
        if (not self.debug_print) or (not _is_rank0()):
            return False

        ep = int(self._current_epoch.item())  # FIX: 原来 ep 未定义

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
        Compatible with UniverseGAN_sb which calls: condition_model(mix_cplx)

        Accepts:
        - x as complex STFT: [B,2,1,F,T] (Universe mix_cplx style)  OR
        - x as waveform: [B,1,T] or [B,T] (+ fs)

        Returns (match Universe expectation):
        cond_pyr: list of 5 tensors for ScoreDecoder
        y_cond_cplx: complex STFT [B,2,1,F,T]
        h: dict
        mask_mag: [B,1,F,T]  (dummy but valid)
        """
        step = int(getattr(self, "_current_step", 0))

        # ------------------------------------------------------------
        # Case A: Universe passes complex STFT (most likely)
        #   mix_cplx shape in your score code: [B,2,1,F,T]
        # ------------------------------------------------------------
        if torch.is_tensor(x) and x.ndim == 5 and x.shape[1] == 2 and x.shape[2] == 1:
            mix_ri_5d = x
            B, _, _, F, T = mix_ri_5d.shape
            device = mix_ri_5d.device

            noisy_ri = mix_ri_5d.squeeze(2).float()              # [B,2,F,T]
            noisy_spec = torch.complex(noisy_ri[:, 0], noisy_ri[:, 1])  # [B,F,T]

            # build USES input: [B,1,2,F,T]
            x_uses = noisy_ri.unsqueeze(1)  # [B,1,2,F,T]

            if self.clamp_uses_input:
                x_uses = x_uses.clamp(-self.clamp_value, self.clamp_value)

            if self.normalize_uses_input:
                x_s = x_uses.squeeze(1)  # [B,2,F,T]
                x_s, xscale = self._normalize_uses_input(x_s)
                x_uses = x_s.unsqueeze(1)
            else:
                xscale = None

            # USES forward
            if self.force_uses_fp32:
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    pred_ri = self.uses(input=x_uses, ref_channel=0, mem_idx=None).float()  # [B,2,F,T]
            else:
                pred_ri = self.uses(input=x_uses, ref_channel=0, mem_idx=None).float()

            if self.normalize_uses_input:
                pred_ri = pred_ri * xscale.to(device=pred_ri.device, dtype=pred_ri.dtype)

            # residual blend (step-based)
            S = int(getattr(self, "residual_blend_steps", 0) or 0)
            if S > 0:
                S = max(1, S)
                beta = max(0.0, 1.0 - float(step) / float(S))
                beta = min(1.0, beta)
                enh_ri = (1.0 - beta) * pred_ri + beta * noisy_ri
            else:
                beta = 0.0
                enh_ri = pred_ri

            # RI -> complex
            enh_c = torch.complex(enh_ri[:, 0].float(), enh_ri[:, 1].float())  # [B,F,T]

            # optional noisy phase lock
            if self._use_noisy_phase:
                mag = enh_c.abs()
                phase = torch.angle(noisy_spec)
                spec_used = mag * torch.exp(1j * phase)
            else:
                spec_used = enh_c

            # y_cond_cplx back to Universe format [B,2,1,F,T]
            y_cond_cplx = torch.stack([spec_used.real, spec_used.imag], dim=1).unsqueeze(2)  # [B,2,1,F,T]

            # ------------------------------------------------------------
            # Build cond pyramid expected by ScoreDecoder:
            # channels: [64,64,32,16,8], freq bins: [9,18,34,66,130]
            # ------------------------------------------------------------
            feat = (pred_ri[:, 0].float().square() + pred_ri[:, 1].float().square() + 1e-12).sqrt().unsqueeze(1)  # [B,1,F,T]

            f_targets = [9, 18, 34, 66, 130]
            c_targets = [64, 64, 32, 16, 8]

            cond_pyr = []
            for Ft, Ct in zip(f_targets, c_targets):
                feat_i = torch.nn.functional.interpolate(
                    feat, size=(Ft, feat.shape[-1]), mode="bilinear", align_corners=False
                )  # [B,1,Ft,T]
                cond_i = feat_i.repeat(1, Ct, 1, 1)  # [B,Ct,Ft,T]
                cond_pyr.append(cond_i)

            # dummy mask_mag (valid shape)
            mask_mag = feat.clamp_min(0.0)  # [B,1,F,T]

            h = {
                "pred_ri": pred_ri,
                "noisy_ri": noisy_ri,
                "beta": pred_ri.new_tensor(beta),
                "use_noisy_phase": pred_ri.new_tensor(1.0 if self._use_noisy_phase else 0.0),
            }

            return cond_pyr, y_cond_cplx, h, mask_mag

        # ------------------------------------------------------------
        # Case B: waveform input (your old path)
        # ------------------------------------------------------------
        x_wav = x
        if x_wav.ndim == 3:
            assert x_wav.shape[1] == 1
            x_wav = x_wav.squeeze(1)
        elif x_wav.ndim != 2:
            raise ValueError(f"Invalid x shape: {tuple(x.shape)}")

        if fs is None:
            # minimal default (so it doesn't crash)
            fs = int(getattr(self, "fs_default", 16000))
        if isinstance(fs, torch.Tensor):
            fs = int(fs[0].item()) if fs.ndim > 0 else int(fs.item())
        else:
            fs = int(fs)

        B, T_wav = x_wav.shape
        device = x_wav.device

        n_fft, hop_length, win_length = self._compute_stft_params(fs)

        with torch.amp.autocast(device_type="cuda", enabled=False):
            x_fp32 = x_wav.float()
            window = self._get_hann(win_length, device=device)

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

            noisy_ri = torch.stack([noisy_spec.real, noisy_spec.imag], dim=1)  # [B,2,F,T]
            x_uses = noisy_ri.unsqueeze(1)  # [B,1,2,F,T]

            if self.clamp_uses_input:
                x_uses = x_uses.clamp(-self.clamp_value, self.clamp_value)

            if self.normalize_uses_input:
                x_s = x_uses.squeeze(1)
                x_s, xscale = self._normalize_uses_input(x_s)
                x_uses = x_s.unsqueeze(1)
            else:
                xscale = None

        if self.force_uses_fp32:
            with torch.amp.autocast(device_type="cuda", enabled=False):
                pred_ri = self.uses(input=x_uses, ref_channel=0, mem_idx=None).float()
        else:
            pred_ri = self.uses(input=x_uses, ref_channel=0, mem_idx=None).float()

        if self.normalize_uses_input:
            pred_ri = pred_ri * xscale.to(device=pred_ri.device, dtype=pred_ri.dtype)

        # residual blend
        S = int(getattr(self, "residual_blend_steps", 0) or 0)
        if S > 0:
            S = max(1, S)
            beta = max(0.0, 1.0 - float(step) / float(S))
            beta = min(1.0, beta)
            enh_ri = (1.0 - beta) * pred_ri + beta * noisy_ri
        else:
            beta = 0.0
            enh_ri = pred_ri

        with torch.amp.autocast(device_type="cuda", enabled=False):
            enh_c = torch.complex(enh_ri[:, 0].float(), enh_ri[:, 1].float())

            if self._use_noisy_phase:
                mag = enh_c.abs()
                phase = torch.angle(noisy_spec)
                spec_used = mag * torch.exp(1j * phase)
            else:
                spec_used = enh_c

            y_est = torch.istft(
                spec_used,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=True,
                length=T_wav,
            )

            y_cond_cplx = torch.stack([spec_used.real, spec_used.imag], dim=1).unsqueeze(2)  # [B,2,1,F,T]

            feat = (pred_ri[:, 0].float().square() + pred_ri[:, 1].float().square() + 1e-12).sqrt().unsqueeze(1)
            f_targets = [9, 18, 34, 66, 130]
            c_targets = [64, 64, 32, 16, 8]
            cond_pyr = []
            for Ft, Ct in zip(f_targets, c_targets):
                feat_i = torch.nn.functional.interpolate(
                    feat, size=(Ft, feat.shape[-1]), mode="bilinear", align_corners=False
                )
                cond_pyr.append(feat_i.repeat(1, Ct, 1, 1))

            mask_mag = feat.clamp_min(0.0)

        h = {
            "pred_ri": pred_ri,
            "noisy_ri": noisy_ri,
            "beta": pred_ri.new_tensor(beta),
            "use_noisy_phase": pred_ri.new_tensor(1.0 if self._use_noisy_phase else 0.0),
            "y_est": y_est,
        }

        return cond_pyr, y_cond_cplx, h, mask_mag