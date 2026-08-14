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
The UNIVERSE(++) model with Flow Matching (FlowSE formulation)

Replaces the Schrödinger Bridge (SB) with Conditional Flow Matching (CFM)
following the FlowSE official code (github.com/seongq/flowmse).

Key math (aligned with official FLOWMATCHING class in odes.py):
  Path:
    mu_t    = (1 - t) * x0 + t * y          t=0: clean端, t=1: noisy端
    sigma_t = (1 - t) * sigma_min + t * sigma_max
    x_t     = mu_t + sigma_t * z,  z ~ N(0, I)

  Target vector field:
    u_t = der_mean + der_std * z
        = (y - x0) + (sigma_max - sigma_min) * z   (官方 der_mean/der_std)

  Inference (Euler ODE, backward: t=T_rev → t=t_eps):
    x_{t-dt} = x_t + v_theta(x_t, t, cond) * (-dt)   (dt > 0, 所以是减)
    starting from x_T ~ N(y, sigma_max^2 * I)

Author: adapted from Robin Scheibler (@fakufaku) original SB code
"""
import itertools
import logging
import math
from typing import Optional
import time as timecount
import random
import matplotlib.pyplot as plt
from tqdm import tqdm

import pytorch_lightning as pl
import torch
import torchaudio
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_ema import ExponentialMovingAverage
EPSILON = torch.finfo(torch.float32).eps

from ... import utils
from ...layers.dyn_range_comp import IdentityTransform
from .blocks_customizedlookahead import remove_weight_norm
from .snrnet import SBNet_Interleaving, SNRNet_Naive
from .blocks_customizedlookahead import PReLU_Conv

log = logging.getLogger(__name__)


class Universe(pl.LightningModule):
    def __init__(
        self,
        fs,
        normalization_norm,
        score_model,
        condition_model,
        diffusion,
        losses,
        training,
        validation,
        optimizer,
        scheduler,
        grad_clipper,
        transform=None,
        normalization_kwargs={},
        stft_kwargs={},
        with_noise_target=False,
        detach_cond=False,
        edm=None,                       # kept for config compatibility, ignored in FM
        guided_anisotropic=False,
        inputoutput_magcompression=False,
        # ── Flow Matching specific ───────────────────────────────────────────
        fm_sigma_min: float = 0.00,     # sigma at t=0 (clean端), 官方默认0.0
        fm_sigma_max: float = 0.487,    # sigma at t=1 (noisy端), 官方默认0.487
        fm_T_rev: float = 1.0,          # 推理起点 t_N, 官方默认1.0
        fm_t_eps: float = 0.03,         # 推理终点 t_delta, 官方默认0.03
    ):
        super().__init__()
        self.save_hyperparameters()

        self.fs = fs
        self.normalization_norm = normalization_norm
        self.normalization_kwargs = normalization_kwargs
        self.with_noise_target = with_noise_target
        self.detach_cond = detach_cond

        self.opt_kwargs = optimizer
        self.schedule_kwargs = scheduler
        self.grad_clip_kwargs = grad_clipper

        self.diff_kwargs = diffusion
        self.losses_kwargs = losses
        self.val_kwargs = validation
        self.train_kwargs = training
        self.stft_kwargs = stft_kwargs
        self.guided_anisotropic = guided_anisotropic
        self.inputoutput_magcompression = inputoutput_magcompression

        # ── Flow Matching hyperparameters (aligned with official odes.py) ────
        # sigma_min: noise std at t=0 (clean端), 默认0.0 (clean时无噪声)
        # sigma_max: noise std at t=1 (noisy端), 论文取0.487
        # T_rev:     推理起点, 默认1.0 (从noisy端出发)
        # t_eps:     推理终点 (不取到t=0), 默认0.03
        self.fm_sigma_min = fm_sigma_min
        self.fm_sigma_max = fm_sigma_max
        self.fm_T_rev     = fm_T_rev
        self.fm_t_eps     = fm_t_eps

        # ── EDM block is ignored in FM mode; keep edm=None path ─────────────
        # ScoreNetwork is now a *vector-field* network v_theta(x_t, t, cond)
        # but its interface (forward(x, sigma, cond)) is unchanged;
        # we pass t in place of sigma so that sigma_block(log10(t)) gives
        # the time embedding.
        if edm is not None:
            log.warning(
                "edm config block is present but is IGNORED in Flow Matching mode. "
                "The score_model is used directly as the vector-field network."
            )
        self.score_model = instantiate(score_model, _recursive_=False)
        self.with_edm = False

        self.condition_model = instantiate(condition_model, _recursive_=False)
        self.n_channels = score_model.get("n_channels", 32)
        rate_factors = score_model.get("rate_factors", [2, 4, 4, 5])
        self.n_stages = len(rate_factors)
        self.latent_n_channels = 2**self.n_stages * self.n_channels
        self.tot_ds = math.prod(rate_factors)

        self.init_losses(condition_model=condition_model, losses=losses, training=training)

        self.enh_losses = torch.nn.ModuleDict()
        for name, loss_args in self.val_kwargs.enh_losses.items():
            self.enh_losses[name] = instantiate(loss_args)

        self.denormalize_batch = utils.denormalize_batch

        if transform is None:
            self.transform = IdentityTransform()
        else:
            self.transform = instantiate(transform, _recursive_=False)

        # EMA
        self.ema_decay = getattr(self.train_kwargs, "ema_decay", 0.0)
        log.info(f"Use EMA with decay {self.ema_decay}")
        if self.ema_decay > 0.0:
            self.ema = ExponentialMovingAverage(
                self.model_parameters(), decay=self.ema_decay
            )
            self._error_loading_ema = False
        else:
            self.ema = None
            self._error_loading_ema = False

        from ...losses import BraunLoss
        self.loss_braun = BraunLoss()

        from torchmetrics.audio import ScaleInvariantSignalNoiseRatio
        self.loss_sisnr = ScaleInvariantSignalNoiseRatio()

        self.c = 0.3    # kept for any legacy code that might reference them
        self.k = 2.6

    # ── STFT helpers (unchanged) ─────────────────────────────────────────────

    def padinput(self, x):
        pad_tot = self.stft_kwargs.win_length - self.stft_kwargs.hop_length
        pad_left, pad_right = pad_tot // 2, pad_tot - pad_tot // 2
        r = x.shape[-1] % self.stft_kwargs.hop_length
        pad = (self.stft_kwargs.hop_length - r) if r != 0 else 0
        x = torch.nn.functional.pad(x, (pad_left, pad + pad_right))
        return x, pad_left, pad + pad_right

    def clampoutput(self, x, pad_left, pad_right):
        return x[..., pad_left:-pad_right]

    def deliver_stft(self, x):
        x_out = torch.stft(
            x[:, 0],
            n_fft=self.stft_kwargs.n_fft,
            hop_length=self.stft_kwargs.hop_length,
            win_length=self.stft_kwargs.win_length,
            window=torch.hann_window(
                self.stft_kwargs.win_length, dtype=torch.float32, device=x.device
            ),
            center=True,
            onesided=True,
            return_complex=True,
        )
        x_out = torch.stack([x_out.real, x_out.imag], -1)
        x_out = x_out.permute(0, 3, 1, 2).unsqueeze(2)
        return x_out

    def deliver_istft(self, x):
        x = x.squeeze(2)
        x = torch.complex(x[:, 0], x[:, 1]).to(x.device)
        return torch.istft(
            x,
            n_fft=self.stft_kwargs.n_fft,
            hop_length=self.stft_kwargs.hop_length,
            win_length=self.stft_kwargs.win_length,
            window=torch.hann_window(
                self.stft_kwargs.win_length, dtype=torch.float32, device=x.device
            ),
            center=True,
            onesided=True,
        )

    def model_parameters(self):
        return itertools.chain(
            self.get_score_model().parameters(),
            self.condition_model.parameters(),
        )

    def remove_weight_norm(self):
        remove_weight_norm(self)

    def get_score_model(self):
        return self.score_model

    def init_losses(self, condition_model, losses, training):
        """Initialize losses. In FM mode we only need the CFM (MSE) loss."""
        self.loss_score = instantiate(losses.score_loss, _recursive_=False)
        # Signal / latent MDN losses are disabled in FM mode
        self.loss_signal = None
        self.loss_latent = None

    def normalize_batch(self, batch, norm=None):
        if norm is None:
            norm = self.normalization_norm
        return utils.normalize_batch(batch, norm=norm, **self.normalization_kwargs)

    # ── Flow Matching core math ──────────────────────────────────────────────

    def _fm_forward_sample(self, x0, y, t):
        """
        Sample x_t from the conditional probability path.

        官方 FLOWMATCHING._mean / _std (odes.py):
            mu_t    = (1 - t) * x0 + t * y
            sigma_t = (1 - t) * sigma_min + t * sigma_max
            x_t     = mu_t + sigma_t * z,  z ~ N(0, I)

        t=0: clean端 (mu=x0, sigma=sigma_min≈0)
        t=1: noisy端 (mu=y,  sigma=sigma_max=0.487)

        Args:
            x0 : [B, 2, 1, F, T]  clean STFT
            y  : [B, 2, 1, F, T]  noisy STFT
            t  : [B]              time in [t_eps, T_rev]

        Returns:
            x_t  : [B, 2, 1, F, T]
            z    : [B, 2, 1, F, T]  noise sample (needed for target)
        """
        t5      = t[:, None, None, None, None]
        mu_t    = (1.0 - t5) * x0 + t5 * y
        sigma_t = (1.0 - t5) * self.fm_sigma_min + t5 * self.fm_sigma_max
        # condition SB 方式加高斯噪声 std≈0.707

        z_cplx = torch.randn_like(torch.complex(x0[:, 0], x0[:, 1]), device=x0.device)
        z = torch.stack([z_cplx.real, z_cplx.imag], dim=1)

        x_t     = mu_t + sigma_t * z
        return x_t, z

        # x_t     = mu_t # 不加高斯噪声。同时注释掉sigma_t, z, 和旧x_t
        # return x_t

    def _fm_vector_field_target(self, x0, y, z):
    # def _fm_vector_field_target(self, x0, y, z=None):# 不加高斯噪声

        """
        Closed-form target vector field.

        官方 FLOWMATCHING.der_mean / der_std (odes.py):
            der_mean = y - x0                         (常数, 与t无关)
            der_std  = sigma_max - sigma_min           (常数, 与t无关)
            u_t      = der_mean + der_std * z

        Args:
            x0 : [B, 2, 1, F, T]  clean STFT
            y  : [B, 2, 1, F, T]  noisy STFT
            z  : [B, 2, 1, F, T]  same noise used in _fm_forward_sample

        Returns:
            u_t : [B, 2, 1, F, T]
        """
        der_mean = y - x0
        der_std  = self.fm_sigma_max - self.fm_sigma_min
        # return der_mean # 不加高斯噪声
        return der_mean + der_std * z

    def _fm_t_embedding(self, t):
        """
        Pass t into ScoreNetwork's sigma interface.
        ScoreNetwork: g = sigma_block(log10(sigma.clamp(min=1e-5)))
        We pass t directly; log10(t) gives time embedding.
        t is always >= t_eps > 0, so clamp is just safety.
        """
        return t.clamp(min=1e-5)

    def sample_t(self, batch_size, device, dtype):
        """
        Sample t ~ U[t_eps, T_rev] for training.

        官方 model.py _step():
            rdm = (1 - rand) * (T_rev - t_eps) + t_eps
            t   = min(rdm, T_rev)
        等价于 U[t_eps, T_rev].
        """
        u = torch.rand(batch_size, device=device, dtype=dtype)
        t = (1.0 - u) * (self.fm_T_rev - self.fm_t_eps) + self.fm_t_eps
        t = torch.clamp(t, max=self.fm_T_rev)
        return t

    def sample_sigma(self, x, time_sampling="time_uniform",
                     t_min=0.0, t_max=1.0, rng=None):
        """Legacy wrapper: FM mode just samples t."""
        t = self.sample_t(x.shape[0], x.device, x.dtype)
        return t, t

    # ── Inference (FM ODE, backward) ────────────────────────────────────────

    @torch.no_grad()
    def enhance(
        self,
        mix,
        n_steps: Optional[int] = None,
        target: Optional[torch.Tensor] = None,
        rng: Optional[torch.Generator] = None,
        use_aux_signal: Optional[bool] = False,
        keep_rms: Optional[bool] = False,
        ensemble: Optional[int] = None,
        ensemble_stat: Optional[str] = "median",
        inference: Optional[bool] = False,
        postprocessing: Optional[bool] = False,
        n_breaksteps=None, T=None, warm_start=None,  # legacy compat
    ) -> torch.Tensor:
        """
        FM inference: Euler ODE backward from t=T_rev → t=t_eps.

        官方 EulerODEsolver.update_fn():
            dt = -stepsize   (负数, backward)
            x  = x + v * dt

        初始化: x_T ~ N(y, sigma_max^2 * I)   (t=T_rev=1, noisy端)
        时间网格: T_rev > t_{N-1} > ... > t_eps  (单调递减)
        """
        if n_steps is None:
            n_steps = self.diff_kwargs.n_steps

        # ── Shape normalisation ──────────────────────────────────────────────
        x_ndim = mix.ndim
        if x_ndim == 1:
            mix = mix[None, None, :]
        elif x_ndim == 2:
            mix = mix[:, None, :]
        elif x_ndim > 3:
            raise ValueError("Input must have at most 3 dimensions")

        mix_rms = mix.square().mean(dim=(-2, -1), keepdim=True).sqrt()

        if ensemble is not None:
            mix_shape = mix.shape
            mix = torch.stack([mix] * ensemble, dim=0).view((-1,) + mix_shape[1:])

        # ── Padding + normalisation ──────────────────────────────────────────
        mix, pad_left, pad_right = self.padinput(mix)
        if target is not None:
            target, *_ = self.padinput(target)

        (mix, target), *denorm_args = self.normalize_batch((mix, target))
        mix = self.transform(mix)

        # ── STFT ─────────────────────────────────────────────────────────────
        mix_cplx = self.deliver_stft(mix)          # y: noisy STFT
        if self.inputoutput_magcompression:
            mix_cplx = self.spec_fwd(mix_cplx)

        # ── Conditioning ─────────────────────────────────────────────────────
        cond, aux_signal_cplx, h, mask_mag = self.condition_model(mix_cplx)

        if use_aux_signal:
            x_cplx = aux_signal_cplx
        else:
            y = mix_cplx
            # y_cond = aux_signal_cplx # ！！！！！！！！！！！！！！！！！！！！！！！！！！！condition FM

            # ── 初始化: x_T ~ N(y, sigma_max^2 * I) ─────────────────────────         
            # 改成复高斯，和训练一致
            z_init_cplx = torch.randn_like(torch.complex(y[:, 0], y[:, 1]))
            # z_init_cplx = torch.randn_like(torch.complex(y_cond[:, 0], y_cond[:, 1])) # ！！！！！！！！！！！！！！！！！！！！！！！！！condition FM

            z_init = torch.stack([z_init_cplx.real, z_init_cplx.imag], dim=1)

            # x_t    = y + self.fm_sigma_max * z_init
            x_t    = y # 不加高斯噪声情况
            
            # x_t    = y_cond + self.fm_sigma_max * z_init # condition FM with gaussian
            # x_t = y_cond # ！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！condition without gaussian
            
            # ── 时间网格: T_rev → t_eps, 单调递减 ───────────────────────────
            # n_steps 个区间, n_steps+1 个端点
            # time_grid[0] = T_rev, time_grid[-1] = t_eps

            time_grid = torch.linspace(
                self.fm_T_rev, self.fm_t_eps, n_steps + 1,
                dtype=mix_cplx.real.dtype, device=mix_cplx.device,
            )

            for i in range(n_steps):
                t_now = time_grid[i]                          # 当前时间 (较大)
                t_next = time_grid[i + 1]                     # 下一时间 (较小)
                dt = t_next - t_now                           # dt < 0 (backward)

                t_batch = t_now.expand(mix_cplx.shape[0])
                t_emb   = self._fm_t_embedding(t_batch)

                # v_theta 预测向量场
                v = self.score_model(x_t, t_emb, cond)

                # Euler backward step: x = x + v * dt  (dt<0, 所以是减)
                x_t = x_t + v * dt

            x_cplx = x_t   # 最终估计, t=t_eps ≈ clean端

            if postprocessing:
                _, x_cplx, _, _ = self.condition_model(x_cplx)

            if hasattr(self, "signal_decoupling_layer") and self.signal_decoupling_layer:
                x_cplx = self.signal_decoupling_layer(aux_signal_cplx, x_cplx)

        # ── iSTFT + post-process ─────────────────────────────────────────────
        if self.inputoutput_magcompression:
            x_cplx = self.spec_back(x_cplx)
        x_cplx = self.transform(x_cplx, inv=True)
        x = self.deliver_istft(x_cplx)

        x   = self.clampoutput(x,   pad_left, pad_right)
        mix = self.clampoutput(mix, pad_left, pad_right)

        if keep_rms:
            x_rms = x.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp(min=1e-5)
            x = x * (mix_rms / x_rms)

        scale = abs(x).max(dim=-1, keepdim=True).values
        x = torch.where(scale > 1.0, x / scale, x)

        if ensemble is not None:
            x = x.view((-1,) + mix_shape)
            if ensemble_stat == "mean":
                x = x.mean(dim=0)
            elif ensemble_stat == "median":
                x = x.median(dim=0).values
            elif ensemble_stat == "signal_median":
                x = utils.signal_median(x)
            else:
                raise NotImplementedError(f"Unknown ensemble_stat={ensemble_stat}")

        return x

    def forward(self, xt, t, cond):
        """Direct forward pass through vector-field network."""
        return self.score_model(xt, t, cond)

    def compute_losses(self, mix, target, train=True,
                       time_sampling="time_uniform",
                       t_min=0.0, t_max=1.0, rng=None):
        """
        CFM training loss (官方 model.py _step()):

            t    ~ U[t_eps, T_rev]
            z    ~ N(0, I)
            x_t   = (1-t)*x0 + t*y  +  sigma_t * z
            u_t   = (y - x0) + (sigma_max - sigma_min) * z
            loss  = MSE(v_theta(x_t, t, cond), u_t)

        + Braun loss on conditioner output (unchanged).
        """
        mix_trans = self.transform(mix)
        tgt_trans = self.transform(target)
        mix_trans, pad_left, pad_right = self.padinput(mix_trans)
        tgt_trans, *_ = self.padinput(tgt_trans)

        mix_cplx    = self.deliver_stft(mix_trans)    # y (noisy)
        target_cplx = self.deliver_stft(tgt_trans)    # x0 (clean)

        if self.inputoutput_magcompression:
            mix_cplx = self.spec_fwd(mix_cplx)

        # ── Sample t ~ U[t_eps, T_rev] ───────────────────────────────────────
        t = self.sample_t(mix_trans.shape[0], mix_trans.device, mix_trans.dtype)

        # ── Conditioner forward ───────────────────────────────────────────────
        cond, y_cond_cplx, _, mask_mag = self.condition_model(mix_cplx)

        if self.detach_cond:
            cond = [c.detach() for c in cond]

        # ── FM forward sample & target ────────────────────────────────────────
        x_t, z = self._fm_forward_sample(target_cplx, mix_cplx, t)
        u_t    = self._fm_vector_field_target(target_cplx, mix_cplx, z)

        # x_t = self._fm_forward_sample(target_cplx, mix_cplx, t) # 不加高斯噪声
        # u_t = self._fm_vector_field_target(target_cplx, mix_cplx) # 不加高斯噪声

        # ── Vector-field network prediction ──────────────────────────────────
        t_emb  = self._fm_t_embedding(t)
        v_pred = self.score_model(x_t, t_emb, cond)

        # ── CFM loss ──────────────────────────────────────────────────────────
        l_cfm = self.loss_score(v_pred, u_t)

        # ── Braun loss on conditioner output ──────────────────────────────────
        loss_braun_condout = self.loss_braun(
            torch.complex(y_cond_cplx[:, 0].squeeze(1),
                          y_cond_cplx[:, 1].squeeze(1)).to(mix.device),
            torch.complex(target_cplx[:, 0].squeeze(1),
                          target_cplx[:, 1].squeeze(1)).to(mix.device),
        )

        if train:
            return l_cfm, loss_braun_condout
        else:
            return loss_braun_condout

    # ── Lightning hooks ──────────────────────────────────────────────────────

    def training_step(self, batch, batch_idx):
        batch = batch[:2]
        mix, target = batch

        if getattr(self.train_kwargs, "dynamic_mixing", False):
            noise = mix - target
            perm = torch.randperm(noise.shape[0])
            mix = target + noise[perm, ...]

        (mix, target), *stats = self.normalize_batch(
            (mix, target), norm=self.normalization_norm
        )

        l_cfm, loss_braun_condout = self.compute_losses(
            mix, target, train=True,
            time_sampling=self.train_kwargs.time_sampling,
        )

        loss = l_cfm + loss_braun_condout

        self.log("train/loss", loss, on_step=True, on_epoch=False,
                 prog_bar=True, logger=True, sync_dist=False,
                 batch_size=mix.shape[0])
        self.log("train/l_cfm", l_cfm, on_step=True, on_epoch=False,
                 prog_bar=False, logger=True, sync_dist=False,
                 batch_size=mix.shape[0])
        self.log("train/loss_braun_condout", loss_braun_condout,
                 on_step=True, on_epoch=False, prog_bar=False, logger=True,
                 sync_dist=False, batch_size=mix.shape[0])

        self.do_lr_warmup()
        return loss

    def on_train_epoch_start(self):
        pass

    def on_train_epoch_end(self):
        pass

    def on_validation_epoch_start(self):
        self.n_batches_est_done = 0
        self.n_tb_samples_saved = 0
        self.num_tb_samples = self.val_kwargs.get("num_tb_samples", 0)
        if not hasattr(self, "first_val_done"):
            self.first_val_done = False
        else:
            self.first_val_done = True
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(682479040)

    def validation_step(self, batch, batch_idx, dataset_i=0):
        batch = batch[:2]
        batch_scaled, *stats = self.normalize_batch(batch, norm=self.normalization_norm)
        mix, target = batch_scaled
        batch_size = mix.shape[0]

        # Validation: conditioner Braun loss (same as SB version)
        loss_braun_condout = self.compute_losses(mix, target, train=False)
        self.log("val/loss_braun_condout", loss_braun_condout,
                 on_epoch=True, sync_dist=True, batch_size=batch_size)

        # Enhancement metrics
        if (self.trainer.testing
                or self.n_batches_est_done < self.val_kwargs.max_enh_batches):
            mix_raw, target_raw = batch
            self.n_batches_est_done += 1
            est = self.enhance(mix_raw, rng=self.rng)
            est = est.unsqueeze(1)

            if self.n_tb_samples_saved < self.num_tb_samples:
                num_save = min(self.num_tb_samples - self.n_tb_samples_saved, batch_size)
                for idx in range(num_save):
                    sample_id = f"{self.global_rank}_{self.n_tb_samples_saved}"
                    mix_ = mix_raw[idx] * 0.95 / torch.max(torch.abs(mix_raw[idx]))
                    mix_loud = torchaudio.functional.loudness(mix_raw[idx], self.fs)

                    if not self.first_val_done:
                        self.logger.experiment.add_audio(
                            f"mix/{sample_id}", mix_.cpu(),
                            global_step=self.global_step, sample_rate=self.fs)
                        tgt_loud = torchaudio.functional.loudness(target_raw[idx], self.fs)
                        tgt_gain = 10 ** ((mix_loud - tgt_loud) / 20)
                        self.logger.experiment.add_audio(
                            f"target/{sample_id}", (target_raw[idx] * tgt_gain).cpu(),
                            global_step=self.global_step, sample_rate=self.fs)

                    est_loud = torchaudio.functional.loudness(est[idx], self.fs)
                    est_gain = 10 ** ((mix_loud - est_loud) / 20)
                    self.logger.experiment.add_audio(
                        f"enh/{sample_id}", (est[idx] * est_gain).cpu(),
                        global_step=self.global_step, sample_rate=self.fs)
                    self.n_tb_samples_saved += 1
                    if self.n_tb_samples_saved >= self.num_tb_samples:
                        break

            for name, loss_fn in self.enh_losses.items():
                val_metric = loss_fn(est, target_raw)
                if not isinstance(val_metric, dict):
                    val_metric = {"": val_metric}
                for sub_name, loss_val in val_metric.items():
                    self.log(name + sub_name, loss_val.to(mix_raw.device),
                             on_epoch=True, sync_dist=True, batch_size=batch_size)

    def on_validation_epoch_end(self):
        pass

    def on_test_epoch_start(self):
        self.on_validation_epoch_start()

    def test_step(self, batch, batch_idx, dataset_i=None):
        return self.validation_step(batch, batch_idx, dataset_i=dataset_i)

    def test_epoch_end(self, outputs):
        self.validation_epoch_end(outputs)

    def configure_optimizers(self):
        opt_kwargs = OmegaConf.to_container(self.opt_kwargs, resolve=True)
        self.lr_warmup = opt_kwargs.pop("lr_warmup", None)
        self.lr_original = self.opt_kwargs.lr
        weight_decay = opt_kwargs.pop("weight_decay", 0.0)
        wd_exclude_list = opt_kwargs.pop("weight_decay_exclude", [])

        def pick_excluded(name):
            return any([kw in name for kw in wd_exclude_list])

        excluded = [p for (name, p) in self.named_parameters()
                    if pick_excluded(name) and p.requires_grad]
        others   = [p for (name, p) in self.named_parameters()
                    if not pick_excluded(name) and p.requires_grad]

        opt_kwargs = {
            **{"params": [{"params": excluded},
                           {"params": others, "weight_decay": weight_decay}]},
            **opt_kwargs,
        }
        optimizer = instantiate(config=opt_kwargs, _recursive_=False, _convert_="all")

        if self.schedule_kwargs is not None:
            if "scheduler" not in self.schedule_kwargs:
                scheduler = instantiate(
                    {**self.schedule_kwargs, **{"optimizer": optimizer}}
                )
            else:
                scheduler = OmegaConf.to_container(self.schedule_kwargs, resolve=True)
                lr_sch_kwargs = scheduler.pop("scheduler")
                scheduler["scheduler"] = instantiate(
                    {**lr_sch_kwargs, **{"optimizer": optimizer}}, _recursive_=False
                )
        else:
            scheduler = None

        self.grad_clipper = instantiate(self.grad_clip_kwargs)

        if scheduler is None:
            return [optimizer]
        else:
            return {"optimizer": optimizer,
                    "lr_scheduler": scheduler,
                    "monitor": self.val_kwargs.main_loss}

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if self.ema is not None:
            self.ema.update(self.model_parameters())

    def on_after_backward(self):
        if self.grad_clipper is not None:
            grad_norm, clipping_threshold = self.grad_clipper(self)
        else:
            grad_norm = utils.grad_norm(self)
            clipping_threshold = float("inf")

        if self.trainer.global_step % 25 == 0:
            clipped_norm = min(grad_norm, clipping_threshold)
            opt = self.trainer.optimizers[0]
            current_lr = opt.state_dict()["param_groups"][0]["lr"]
            self.logger.log_metrics(
                {"grad/norm": grad_norm,
                 "grad/clipped_norm": clipped_norm,
                 "grad/step_size": current_lr * clipped_norm},
                step=self.trainer.global_step,
            )

    def on_load_checkpoint(self, checkpoint):
        ema = checkpoint.get("ema", None)
        if self.ema is not None:
            if ema is not None:
                self.ema.load_state_dict(checkpoint["ema"])
            else:
                self._error_loading_ema = True
                log.warn("EMA state_dict not found in checkpoint!")

    def train(self, mode=True, no_ema=False):
        res = super().train(mode)
        if self.ema is None:
            return res
        if not self._error_loading_ema:
            if mode is False and not no_ema:
                self.ema.store(self.model_parameters())
                self.ema.copy_to(self.model_parameters())
            else:
                if self.ema.collected_params is not None:
                    self.ema.restore(self.model_parameters())
        return res

    def eval(self, no_ema=False):
        return self.train(False, no_ema=no_ema)

    def on_save_checkpoint(self, checkpoint):
        if self.ema is not None:
            checkpoint["ema"] = self.ema.state_dict()

    def to(self, *args, **kwargs):
        if self.ema is not None:
            self.ema.to(*args, **kwargs)
        return super().to(*args, **kwargs)

    def do_lr_warmup(self):
        if not hasattr(self, "lr_warmup"):
            return
        if self.lr_warmup is not None and self.trainer.global_step < self.lr_warmup:
            lr_scale = min(1.0, float(self.trainer.global_step + 1) / self.lr_warmup)
            optimizer = self.trainer.optimizers[0]
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * self.lr_original

    def print_count(self):
        num_params = (utils.count_parameters(self.condition_model)
                      + utils.count_parameters(self.score_model))
        print(f"UNIVERSE number of parameters: {num_params}")
        self.condition_model.print_count(indent=2)
        self.score_model.print_count(indent=2)

    def aux_to_wav(self, y_aux):
        return y_aux

    # ── Spectral compression helpers (unchanged) ─────────────────────────────

    def spec_fwd(self, X, c=0.5):
        X_mag = (torch.clamp(X[:, 0] ** 2 + X[:, 1] ** 2, EPSILON)) ** 0.5
        X_mag = X_mag ** c
        X_pha = torch.atan2(X[:, 1] + EPSILON, X[:, 0] + EPSILON)
        return torch.stack([X_mag * torch.cos(X_pha),
                            X_mag * torch.sin(X_pha)], 1)

    def spec_back(self, X, c=0.5):
        X_mag = (torch.clamp(X[:, 0] ** 2 + X[:, 1] ** 2, EPSILON)) ** 0.5
        X_mag = X_mag ** (1.0 / c)
        X_pha = torch.atan2(X[:, 1] + EPSILON, X[:, 0] + EPSILON)
        return torch.stack([X_mag * torch.cos(X_pha),
                            X_mag * torch.sin(X_pha)], 1)