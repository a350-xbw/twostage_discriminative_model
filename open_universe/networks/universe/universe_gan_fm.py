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
The UNIVERSE(++) network with Flow Matching training
(replaces Schrödinger Bridge + HiFi-GAN loss with CFM loss)

Training objective (FlowSE eq. 17):
    L = L_CFM + L_Braun_cond

    L_CFM          = MSE(v_theta(x_t, t, cond), u_t)
    L_Braun_cond   = Braun loss on conditioner output (unchanged)

    where:
        x_t = t*x1 + (1-t)*y + (1-t)*sigma*eps    (forward sample)
        u_t = (x1 - y) - sigma*eps                  (target vector field)

Author: adapted from Robin Scheibler (@fakufaku) original
"""
import itertools
import logging

import torch
import torch.nn.functional as F
import torchaudio
from hydra.utils import instantiate
from omegaconf import OmegaConf

from .blocks_customizedlookahead import PReLU_Conv, ConvBlock
from .universe_fm import Universe          # FM base class


log = logging.getLogger(__name__)


# ── Scheduler helpers (unchanged from original) ──────────────────────────────

def instantiate_scheduler(config_scheduler, optimizer):
    if config_scheduler is None:
        return None
    scheduler = OmegaConf.to_container(config_scheduler, resolve=True)
    lr_sch_kwargs = scheduler.pop("scheduler")
    scheduler["scheduler"] = instantiate(
        {**lr_sch_kwargs, **{"optimizer": optimizer}}, _recursive_=False
    )
    return scheduler


def step_scheduler(scheduler, interval, frequency, epoch, step,
                   is_last_batch, loss_val=None):
    if scheduler is None:
        return
    on_epoch = interval == "epoch" and is_last_batch and (epoch + 1) % frequency == 0
    on_step  = interval == "step" and (step + 1) % frequency == 0
    if on_epoch or on_step:
        if loss_val is not None:
            scheduler.step(loss_val)
        else:
            scheduler.step()


# ── Signal Decoupling Layer (unchanged) ──────────────────────────────────────

class Signal_Decoupling_Layer(torch.nn.Module):
    def __init__(self, in_channels=257 * 4, out_channels=257 * 2):
        super().__init__()
        self.conv1 = PReLU_Conv(4, 16, kernel_size=3, padding="same",
                                apply_cplx_kernel=False)
        self.conv2 = ConvBlock(16, 16, kernel_size=3, padding="same",
                               apply_cplx_kernel=False)
        self.conv3 = PReLU_Conv(16, 2, kernel_size=3, padding="same",
                                apply_cplx_kernel=False,
                                apply_layer_norm=False, apply_act=False)

    def forward(self, cond_out, score_out):
        x = torch.cat([cond_out, score_out], 1).squeeze(2)
        x = self.conv1(x, apply_cplx_multiply=False)
        x = self.conv2(x, apply_cplx_multiply=False)[0]
        x = self.conv3(x, apply_cplx_multiply=False)
        return x.unsqueeze(2)


# ── Main class ───────────────────────────────────────────────────────────────

class UniverseGAN(Universe):
    """
    Universe with Flow Matching training.

    Despite the class name "GAN" (kept for config compatibility), no GAN
    discriminator is used. The class inherits from the FM Universe base
    and overrides training_step with the CFM objective.
    """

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
        detach_cond=False,
        edm=None,
        guided_anisotropic=False,
        inputoutput_magcompression=False,
        fm_sigma_min: float = 0.00,
        fm_sigma_max: float = 0.487,
        fm_T_rev: float = 1.0,
        fm_t_eps: float = 0.03,
        experiment_note: str = "",     # ← 加这一行
    ):
        super().__init__(
            fs=fs,
            normalization_norm=normalization_norm,
            score_model=score_model,
            condition_model=condition_model,
            diffusion=diffusion,
            losses=losses,
            training=training,
            validation=validation,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_clipper=grad_clipper,
            transform=transform,
            normalization_kwargs=normalization_kwargs,
            stft_kwargs=stft_kwargs,
            detach_cond=detach_cond,
            edm=edm,
            guided_anisotropic=guided_anisotropic,
            inputoutput_magcompression=inputoutput_magcompression,
            fm_sigma_min=fm_sigma_min,
            fm_sigma_max=fm_sigma_max,
            fm_T_rev=fm_T_rev,
            fm_t_eps=fm_t_eps,
        )

        # Manual optimisation (kept from original for flexibility)
        self.automatic_optimization = False

        self.log_kwargs = dict(
            on_step=True,
            on_epoch=False,
            logger=True,
            sync_dist=False,
        )

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=fs,
            n_mels=80,
            n_fft=int(fs * 0.04),
            hop_length=int(fs * 0.01),
            center=False,
        )

        log.info(
            f"UniverseGAN (FM): fm_sigma_min={fm_sigma_min}, fm_sigma_max={fm_sigma_max}, "
            f"fm_T_rev={fm_T_rev}, fm_t_eps={fm_t_eps}, "
            f"guided_anisotropic={guided_anisotropic}, "
            f"detach_cond={detach_cond}, "
            f"inputoutput_magcompression={inputoutput_magcompression}"
        )

    def init_losses(self, condition_model, losses, training):
        """Initialize FM losses and optional signal decoupling layer."""
        if losses.use_signal_decoupling:
            self.signal_decoupling_layer = Signal_Decoupling_Layer()
        else:
            self.signal_decoupling_layer = None

        # CFM loss: MSE on vector field
        self.loss_score = instantiate(losses.score_loss, _recursive_=False)
        self.disc_freeze_step = losses.get("disc_freeze_step", 0)

        # Optional auxiliary loss (kept for config compat)
        if losses.get("aux_loss", None) is not None:
            self.loss_aux = instantiate(losses.aux_loss, _recursive_=False)
        else:
            self.loss_aux = None

    def model_parameters(self):
        params = itertools.chain(
            self.get_score_model().parameters(),
            self.condition_model.parameters(),
        )
        if self.signal_decoupling_layer is not None:
            params = itertools.chain(params, self.signal_decoupling_layer.parameters())
        return params
    
    @torch.no_grad()
    def debug_fm_noise_schedule(self, target_cplx, mix_cplx, num_points=11):
        device = mix_cplx.device
        dtype = mix_cplx.dtype

        t_grid = torch.linspace(
            self.fm_t_eps,
            self.fm_T_rev,
            num_points,
            device=device,
            dtype=dtype,
        )

        x0 = target_cplx[:1]   # clean
        y  = mix_cplx[:1]      # noisy

        log.info("\n========== FM Noise Schedule Debug ==========")

        for t_scalar in t_grid:
            t = torch.full((1,), t_scalar.item(), device=device, dtype=dtype)

            # 直接用 FM 自己的采样函数
            x_t, z = self._fm_forward_sample(x0, y, t)

            # FM target vector field
            u_t = self._fm_vector_field_target(x0, y, z)

            # 和 _fm_forward_sample() 完全一致
            t5 = t[:, None, None, None, None]
            mu_t = (1.0 - t5) * x0 + t5 * y
            sigma_t = (1.0 - t5) * self.fm_sigma_min + t5 * self.fm_sigma_max

            # 真实高斯扰动项
            noise_part = x_t - mu_t

            # velocity target 拆开看
            der_mean = y - x0
            der_std = self.fm_sigma_max - self.fm_sigma_min
            noise_velocity = der_std * z

            log.info(
                f"[FM t={t_scalar.item():.4f}] "
                f"sigma_t={sigma_t.mean().item():.4e} | "

                f"z_mean={z.mean().item():.4e}, "
                f"z_std={z.std().item():.4e}, "
                f"z_var={z.var().item():.4e}, "
                f"z_abs_mean={z.abs().mean().item():.4e}, "
                f"z_abs_max={z.abs().max().item():.4e} | "

                f"noise_mean={noise_part.mean().item():.4e}, "
                f"noise_std={noise_part.std().item():.4e}, "
                f"noise_var={noise_part.var().item():.4e}, "
                f"noise_abs_mean={noise_part.abs().mean().item():.4e}, "
                f"noise_abs_max={noise_part.abs().max().item():.4e} | "

                f"der_mean_abs={der_mean.abs().mean().item():.4e}, "
                f"der_mean_max={der_mean.abs().max().item():.4e} | "

                f"noise_velocity_mean={noise_velocity.mean().item():.4e}, "
                f"noise_velocity_std={noise_velocity.std().item():.4e}, "
                f"noise_velocity_var={noise_velocity.var().item():.4e}, "
                f"noise_velocity_abs_mean={noise_velocity.abs().mean().item():.4e} | "

                f"u_t_abs_mean={u_t.abs().mean().item():.4e}, "
                f"u_t_abs_max={u_t.abs().max().item():.4e} | "

                f"x_t_abs_mean={x_t.abs().mean().item():.4e}, "
                f"x_t_abs_max={x_t.abs().max().item():.4e}"
            )

        log.info("============================================\n")

    # ── Training step ────────────────────────────────────────────────────────

    def training_step(self, batch, batch_idx):
        opt_score = self.optimizers()
        sch_score = self.lr_schedulers()

        batch = batch[:2]
        mix, target = batch

        if getattr(self.train_kwargs, "dynamic_mixing", False):
            noise = mix - target
            perm = torch.randperm(noise.shape[0])
            mix = target + noise[perm, ...]

        (mix, target), *stats = self.normalize_batch(
            (mix, target), norm=self.normalization_norm
        )

        # ── STFT ─────────────────────────────────────────────────────────────
        mix_t, pad_left, pad_right = self.padinput(self.transform(mix))
        tgt_t, *_ = self.padinput(self.transform(target))

        mix_cplx    = self.deliver_stft(mix_t)      # y:  noisy STFT
        target_cplx = self.deliver_stft(tgt_t)      # x1: clean STFT

        t = self.sample_t(mix_t.shape[0], mix_t.device, mix_t.dtype)

        #=====================================================================================================#

        # if self.global_step == 0 and batch_idx == 0:
        #     self.debug_fm_noise_schedule(target_cplx, mix_cplx, num_points=11)
        #     raise SystemExit("FM noise schedule debug finished.")
        #=====================================================================================================#

        if self.inputoutput_magcompression:
            mix_cplx = self.spec_fwd(mix_cplx)

        # ── Conditioner ───────────────────────────────────────────────────────
        cond, y_cond_cplx, h, mask_mag = self.condition_model(mix_cplx)

        if self.inputoutput_magcompression:
            y_cond_cplx = self.spec_back(y_cond_cplx)

        if self.detach_cond:
            cond = [c.detach() for c in cond]

        # ── FM forward: x_t = (1-t)*x0 + t*y + sigma_t*z ────────────────────
        # x0=clean(target_cplx), y=noisy(mix_cplx)
        x_t, z = self._fm_forward_sample(target_cplx, mix_cplx, t)
        # x_t, z = self._fm_forward_sample(target_cplx, y_cond_cplx, t) # ！！！！！！！！！！！！！！！！！！！！！！！！！！condition FM
        # # x_t = self._fm_forward_sample(target_cplx, mix_cplx, t) # 不加高斯噪声的情况

        # # ── Target vector field: u_t = (y-x0) + (sigma_max-sigma_min)*z ──────
        u_t = self._fm_vector_field_target(target_cplx, mix_cplx, z)
        # u_t = self._fm_vector_field_target(target_cplx, y_cond_cplx, z) #！！！！！！！！！！！！！！！！！！！！！！！！！！ condition FM
        # # u_t = self._fm_vector_field_target(target_cplx, mix_cplx) # 不加高斯噪声的情况


        # ==================👇 t均匀性 + z标准差 + 符号确认，三合一 ================👇
        if self.global_step % 10000 == 0:
            t5 = t[:, None, None, None, None]
            # ① 符号确认（用真值 u_t）
            err_minus = (x_t - t5 * u_t - target_cplx).abs().mean()   # 期望 ≈0
            err_plus  = (x_t + t5 * u_t - target_cplx).abs().mean()   # 期望 大
            # ② z 标准差（复数randn约定，期望 ≈0.707）
            per_ch_std = z.flatten(2).std(dim=-1).mean()
            log.info(
                f"[step={self.global_step}] "
                f"t: min={t.min():.4f} max={t.max():.4f} mean={t.mean():.4f} "
                f"std={t.std():.4f} (均匀应≈0.28) | "
                f"t[:4]={t[:4].tolist()} | "                          # 看每个样本t不一样
                f"z std={per_ch_std:.4f} (应≈0.707) | "
                f"符号: err(-)= {err_minus:.4e}  err(+)= {err_plus:.4e} "
                f"=> {'减' if err_minus < err_plus else '加'} 正确"
            )
        # ==================👇 t均匀性 + z标准差 + 符号确认，三合一 ================👇

        # ── Vector-field network prediction ──────────────────────────────────
        t_emb   = self._fm_t_embedding(t)
        v_pred  = self.score_model(x_t, t_emb, cond)

        # ── CFM loss ──────────────────────────────────────────────────────────
        l_cfm = self.loss_score(v_pred, u_t)

        # ── 1步reverse：从x_t出发，用v_pred直接跳到t=0 ───────────────────────
        t5    = t[:, None, None, None, None]
        x_hat = x_t - t5 * v_pred    # x_hat ≈ x_0  #确认

        # ── Braun loss on 1步reverse输出 ─────────────────────────────────────
        loss_braun_1step = self.loss_braun(
            torch.complex(x_hat[:, 0].squeeze(1),
                        x_hat[:, 1].squeeze(1)).to(mix.device),
            torch.complex(target_cplx[:, 0].squeeze(1),
                        target_cplx[:, 1].squeeze(1)).to(mix.device),
        )

        # ── Time L1 loss on 1步reverse输出 ─────────────────────────────────────────
        x_hat_wav = self.deliver_istft(x_hat)
        x_hat_wav = self.clampoutput(x_hat_wav, pad_left, pad_right)
        x_hat_wav = x_hat_wav.unsqueeze(1)

        loss_l1_1step = F.l1_loss(x_hat_wav, target)

        # ── Braun loss on conditioner output ──────────────────────────────────
        loss_braun_condout = self.loss_braun(
            torch.complex(y_cond_cplx[:, 0].squeeze(1),
                          y_cond_cplx[:, 1].squeeze(1)).to(mix.device),
            torch.complex(target_cplx[:, 0].squeeze(1),
                          target_cplx[:, 1].squeeze(1)).to(mix.device),
        )
        # ── 总loss ───────────────────────────────────────────────────────────
        loss_gen = l_cfm + loss_braun_condout + loss_braun_1step + loss_l1_1step
        # loss_gen = l_cfm + loss_braun_condout

        # ── NaN / Inf guard ───────────────────────────────────────────────────
        if torch.isnan(loss_gen) or torch.isinf(loss_gen):
            self.log("train_nan_detected", 1.0, on_step=True,
                     prog_bar=True, logger=True)
            if not getattr(self, "_nan_printed", False):
                self._nan_printed = True
                print(
                    f"[NaN/Inf] epoch={self.current_epoch} "
                    f"step={self.global_step} batch_idx={batch_idx}\n"
                    f"  l_cfm={l_cfm.item():.6e}\n"
                    f"  loss_braun_condout={loss_braun_condout.item():.6e}\n"
                    f"  mix  nan={torch.isnan(mix_cplx).any()} "
                    f"inf={torch.isinf(mix_cplx).any()} "
                    f"max={mix_cplx.abs().max():.3e}\n"
                    f"  x_t  nan={torch.isnan(x_t).any()} "
                    f"inf={torch.isinf(x_t).any()} "
                    f"max={x_t.abs().max():.3e}\n"
                    f"  v    nan={torch.isnan(v_pred).any()} "
                    f"inf={torch.isinf(v_pred).any()} "
                    f"max={v_pred.abs().max():.3e}",
                    flush=True,
                )
            opt_score.zero_grad(set_to_none=True)
            return {"loss": torch.tensor(0.0, device=mix.device)}

        # ── Backward + clip + step ────────────────────────────────────────────
        opt_score.zero_grad()
        self.manual_backward(loss_gen)

        grad_norm_score = torch.nn.utils.clip_grad_norm_(
            self.get_score_model().parameters(), self.grad_clip_vals.score
        )
        grad_norm_cond = torch.nn.utils.clip_grad_norm_(
            self.condition_model.parameters(), self.grad_clip_vals.cond
        )

        opt_score.step()

        if self.ema is not None:
            self.ema.update(self.model_parameters())

        self.step_schedulers(sch_score)

        # ── Logging ───────────────────────────────────────────────────────────
        self.log("train/l_cfm", l_cfm,
                 prog_bar=True, batch_size=mix.shape[0], **self.log_kwargs)
        self.log("train/loss_braun_condout", loss_braun_condout,
                 prog_bar=True, batch_size=mix.shape[0], **self.log_kwargs)
        self.log("train/loss", loss_gen,
                 prog_bar=False, batch_size=mix.shape[0], **self.log_kwargs)
        self.log("train/loss_braun_1step", loss_braun_1step,
                 prog_bar=False, batch_size=mix.shape[0], **self.log_kwargs) 
        self.log("train/loss_l1_1step", loss_l1_1step,
                 prog_bar=False, batch_size=mix.shape[0], **self.log_kwargs)
        self.log("grad/score", grad_norm_score, **self.log_kwargs)

        self.log("grad/cond",  grad_norm_cond,  **self.log_kwargs)

    def step_schedulers(self, sch_score):
        step_scheduler(
            sch_score,
            self.schedule_kwargs.generator.interval,
            self.schedule_kwargs.generator.frequency,
            self.current_epoch,
            self.global_step,
            self.trainer.is_last_batch,
            loss_val=None,
        )

    def configure_optimizers(self):
        opt_kwargs = OmegaConf.to_container(self.opt_kwargs.generator, resolve=True)

        weight_decay    = opt_kwargs.pop("weight_decay", 0.0)
        wd_exclude_list = opt_kwargs.pop("weight_decay_exclude", [])

        def pick_excluded(name):
            return any([kw in name for kw in wd_exclude_list])

        excluded, others = [], []
        for submod in [self.get_score_model(), self.condition_model]:
            for name, p in submod.named_parameters():
                if not p.requires_grad:
                    continue
                (excluded if pick_excluded(name) else others).append(p)

        if self.signal_decoupling_layer is not None:
            for name, p in self.signal_decoupling_layer.named_parameters():
                if not p.requires_grad:
                    continue
                (excluded if pick_excluded(name) else others).append(p)

        opt_kwargs = {
            **{"params": [{"params": excluded},
                           {"params": others, "weight_decay": weight_decay}]},
            **opt_kwargs,
        }
        optimizer_gen = instantiate(config=opt_kwargs, _recursive_=False, _convert_="all")

        self.grad_clip_vals = self.opt_kwargs.grad_clip_vals
        self.grad_clipper   = None  # manual clipping in training_step

        if self.schedule_kwargs is not None:
            scheduler_gen = instantiate_scheduler(
                self.schedule_kwargs.get("generator"), optimizer_gen
            )
            return [optimizer_gen], [scheduler_gen]
        else:
            return [optimizer_gen]

    def on_after_backward(self):
        # Gradient clipping is done manually in training_step; nothing here.
        pass