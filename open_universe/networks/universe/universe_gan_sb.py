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
The UNIVERSE(++) network with HiFi-GAN loss

Author: Robin Scheibler (@fakufaku)
"""
import itertools
import logging

import torch
import torch.nn.functional as F
import torchaudio
from hydra.utils import instantiate
from omegaconf import OmegaConf

from .. import bigvgan as gan
from .blocks_customizedlookahead import PReLU_Conv, ConvBlock
from .universe_sb import Universe


log = logging.getLogger(__name__)


def instantiate_scheduler(config_scheduler, optimizer):
    if config_scheduler is None:
        return None

    scheduler = OmegaConf.to_container(config_scheduler, resolve=True)
    lr_sch_kwargs = scheduler.pop("scheduler")
    scheduler["scheduler"] = instantiate(
        {**lr_sch_kwargs, **{"optimizer": optimizer}}, _recursive_=False
    )
    return scheduler


def step_scheduler(
    scheduler, interval, frequency, epoch, step, is_last_batch, loss_val=None
):
    if scheduler is None:
        return

    on_epoch = interval == "epoch" and is_last_batch and (epoch + 1) % frequency == 0
    on_step = interval == "step" and (step + 1) % frequency == 0
    if on_epoch or on_step:
        if loss_val is not None:
            scheduler.step(loss_val)
        else:
            scheduler.step()

class Signal_Decoupling_Layer(torch.nn.Module):
    def __init__(
        self,
        in_channels=257*4,
        out_channels=257*2,
    ):
        super().__init__()
        self.conv1 = PReLU_Conv(4, 16, kernel_size=3, padding="same", apply_cplx_kernel=False)
        self.conv2 = ConvBlock(16, 16, kernel_size=3, padding="same", apply_cplx_kernel=False)
        self.conv3 = PReLU_Conv(16, 2, kernel_size=3, padding="same", apply_cplx_kernel=False, apply_layer_norm=False, apply_act=False)
        
    def forward(self, cond_out, score_out):
        x = torch.cat([cond_out, score_out], 1).squeeze(2)
        x = self.conv1(x, apply_cplx_multiply=False)
        x = self.conv2(x, apply_cplx_multiply=False)[0]
        x = self.conv3(x, apply_cplx_multiply=False)
        x = x.unsqueeze(2)
        return x

def load_pretrainedmodel_inference(ckpt_path, device):
    from ...inference_utils import load_model
    model = load_model(ckpt_path=ckpt_path,
                        device=device)
    return model

def soft_thres_scale_invariant_signal_distortion_ratio(preds, target, zero_mean=True):
    eps = torch.finfo(preds.dtype).eps
    if zero_mean:
        target = target - torch.mean(target, dim=-1, keepdim=True)
        preds = preds - torch.mean(preds, dim=-1, keepdim=True)

    alpha = (torch.sum(preds * target, dim=-1, keepdim=True) + eps) / (torch.sum(target**2, dim=-1, keepdim=True) + eps)
    target_scaled = alpha * target

    noise = target_scaled - preds

    val = (torch.sum(target_scaled**2, dim=-1) + eps) / ((torch.sum(noise**2, dim=-1) + eps) + (0.001*(torch.sum(target_scaled**2, dim=-1) + eps)))
    return torch.mean(10 * torch.log10(val))

class UniverseGAN(Universe):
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
        inputoutput_magcompression=False
    ):
        super().__init__(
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
            normalization_kwargs=normalization_kwargs,
            stft_kwargs=stft_kwargs,
            detach_cond=detach_cond,
            edm=edm,
            guided_anisotropic=guided_anisotropic,
            inputoutput_magcompression=inputoutput_magcompression
        )

        # we have to do this for the GAN
        self.automatic_optimization = False

        self.log_kwargs = dict(
            on_step=True,
            on_epoch=False,
            logger=True,
            sync_dist=False,
        )

        # 48 kHz training:
        # keep the original mel time scale:
        # n_fft: 640 / 16000 = 40 ms -> 1920 / 48000 = 40 ms
        # hop:   160 / 16000 = 10 ms -> 480 / 48000 = 10 ms
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=fs,
            n_mels=80,
            n_fft=int(fs * 0.04),
            hop_length=int(fs * 0.01),
            center=False,
        )
        print("guided_anisotropic", self.guided_anisotropic, "detach_cond", self.detach_cond, "inputoutput_magcompression", self.inputoutput_magcompression)
        
    def compute_mel_spec(self, x):
        x = self.mel_spec(x)
        x = x.squeeze(1)
        norm = (x**2).sum(dim=-2, keepdim=True).mean(dim=-1, keepdim=True).sqrt()
        x = x / norm.clamp(min=1e-5)
        return x

    def init_losses(self, condition_model, losses, training):
        """initialize the GAN losses here"""

        if losses.use_signal_decoupling:
            self.signal_decoupling_layer = Signal_Decoupling_Layer()
        else:
            self.signal_decoupling_layer = None

        self.loss_score = instantiate(losses.score_loss, _recursive_=False)
        self.disc_freeze_step = losses.get("disc_freeze_step", 0)

        if losses.get("aux_loss", None) is not None:
            self.loss_aux = instantiate(losses.aux_loss, _recursive_=False)
        else:
            self.loss_aux = None

    def model_parameters(self):
        # exclude the loss parameters
        params = itertools.chain(
            self.get_score_model().parameters(), self.condition_model.parameters()#, self.snrnet.parameters()
        )
        if self.signal_decoupling_layer is not None:
            params = itertools.chain(params, self.signal_decoupling_layer.parameters())
        return params

    def aux_to_wav(self, y_aux):
        if self.signal_decoupling_layer is not None:
            return self.signal_decoupling_layer(y_aux)
        else:
            return y_aux

    @torch.no_grad()
    def debug_sb_noise_schedule(self, target_cplx, mix_cplx, num_points=11):
        device = mix_cplx.device
        dtype = mix_cplx.dtype

        t_grid = torch.linspace(0.0, 1.0, num_points, device=device, dtype=dtype)

        target_1 = target_cplx[:1]
        mix_1 = mix_cplx[:1]

        z_cplx = torch.randn_like(torch.complex(mix_1[:, 0], mix_1[:, 1]), device=mix_1.device)
        z_cplx = torch.stack([z_cplx.real, z_cplx.imag], 1)

        log.info("\n========== SB Noise Schedule Debug ==========")

        for t_scalar in t_grid:
            time = torch.full((1,), t_scalar.item(), device=device, dtype=dtype)

            mean_, _, _, _, _ = self._mean(target_1, mix_1, time)
            std_ = self._std(time)

            y_cond_cplx_t = mean_ + std_[:, None, None, None, None] * z_cplx
            sb_noise = y_cond_cplx_t - mean_

            log.info(
                f"[SB t={t_scalar.item():.2f}] "
                f"std_mean={std_.mean().item():.4e}, "
                f"std_min={std_.min().item():.4e}, "
                f"std_max={std_.max().item():.4e} | "

                f"z_mean={z_cplx.mean().item():.4e}, "
                f"z_std={z_cplx.std().item():.4e}, "
                f"z_var={z_cplx.var().item():.4e}, "
                f"z_abs_mean={z_cplx.abs().mean().item():.4e}, "
                f"z_abs_max={z_cplx.abs().max().item():.4e} | "

                f"noise_mean={sb_noise.mean().item():.4e}, "
                f"noise_std={sb_noise.std().item():.4e}, "
                f"noise_var={sb_noise.var().item():.4e}, "
                f"noise_abs_mean={sb_noise.abs().mean().item():.4e}, "
                f"noise_abs_max={sb_noise.abs().max().item():.4e} | "

                f"x_t_abs_mean={y_cond_cplx_t.abs().mean().item():.4e}, "
                f"x_t_abs_max={y_cond_cplx_t.abs().max().item():.4e}"
            )

        log.info("============================================\n")

    def training_step(self, batch, batch_idx):
        opt_score = self.optimizers()
        sch_score = self.lr_schedulers()
        has_schedulers = True

        # batch = batch[:2]
        batch = batch[:3]
        mix, target, target_snr = batch
        target_snr = target_snr[:,0].unsqueeze(-1)
        origin_wav_shape = mix.shape

        if len(batch) == 4:
            # in this case we have a special target for the conditioner network
            target_original = batch[2]
        else:
            target_original = target

        if getattr(self.train_kwargs, "dynamic_mixing", False):
            noise = mix - target
            perm = torch.randperm(noise.shape[0])
            mix = target + noise[perm, ...]

        (mix, target, target_original), *stats = self.normalize_batch(
            (mix, target, target_original), norm=self.normalization_norm
        )

        mix, pad_left, pad_right = self.padinput(mix)
        target, *_ = self.padinput(target)

        mix = self.transform(mix)
        target = self.transform(target)

        mix_cplx = self.deliver_stft(mix)
        target_cplx = self.deliver_stft(target)

        #=====================================================================================================#

        if self.global_step == 0 and batch_idx == 0:
            self.debug_sb_noise_schedule(target_cplx, mix_cplx, num_points=11)
            raise SystemExit("SB noise schedule debug finished.")
        #=====================================================================================================#


        if self.inputoutput_magcompression:
            mix_cplx = self.spec_fwd(mix_cplx)

        _, time = self.sample_sigma(mix, self.train_kwargs.time_sampling, 0.0, 1.0)


        # z = torch.randn(mix.shape, dtype=mix.dtype, device=mix.device)
        # z_cplx = self.deliver_stft(z)
        # z = self.clampoutput(z, pad_left, pad_right)
        z_cplx = torch.randn_like(torch.complex(mix_cplx[:,0], mix_cplx[:,1]), device=mix_cplx.device)
        z_cplx = torch.stack([z_cplx.real, z_cplx.imag], 1)

        # run computations
        cond, y_cond_cplx, h, mask_mag = self.condition_model(mix_cplx)

        if self.inputoutput_magcompression:
            y_cond_cplx = self.spec_back(y_cond_cplx)

        y_cond = self.deliver_istft(y_cond_cplx)
        y_cond = self.clampoutput(y_cond, pad_left, pad_right)
        y_cond = y_cond.unsqueeze(1)

        if self.detach_cond:
            cond = [c.detach() for c in cond]

        ################ original SB
        mean_,_,_,_,_ = self._mean(target_cplx, mix_cplx, time) 
        std_ = self._std(time)
        ################
        ################ 1dim or 257dim learnable wx,wy and sigma
        # mean_ = torch.nn.functional.sigmoid(self.learnable_weightx[None, None, None,:, None]) * y_cond_cplx + torch.nn.functional.sigmoid(self.learnable_weighty[None, None, None,:, None]) * mix_cplx
        # std_ = torch.nn.functional.sigmoid(self.learnable_sigma)
        ################
        ################ learn wx,wy and sigma from noisy and condout 1dim
        # B,_,_,_,T = mix_cplx.shape
        # learnable_weightx_weighty_sigma_out = torch.nn.functional.sigmoid(self.learnable_weightx_weighty_sigma(torch.cat([mix_cplx.reshape(B,-1,T).transpose(-2,-1), y_cond_cplx.reshape(B,-1,T).transpose(-2,-1)], -1))).transpose(-2,-1) # B,F,T
        # learnable_weightx, learnable_weighty, std_ = torch.split(learnable_weightx_weighty_sigma_out, 1, -2)
        # learnable_weightx, learnable_weighty, std_ = learnable_weightx.squeeze(1), learnable_weighty.squeeze(1), std_.squeeze(1)
        # mean_ = torch.nn.functional.sigmoid(learnable_weightx[:, None, None, None, :,]) * y_cond_cplx + torch.nn.functional.sigmoid(learnable_weighty[:, None, None, None, :,]) * mix_cplx
        ################
        ################ learn wx,wy and sigma from noisy and condout 257dim
        # B,_,_,Freq,T = mix_cplx.shape
        # learnable_weightx_weighty_sigma_out = torch.nn.functional.sigmoid(self.learnable_weightx_weighty_sigma(torch.cat([mix_cplx.reshape(B,-1,T).transpose(-2,-1), y_cond_cplx.reshape(B,-1,T).transpose(-2,-1)], -1))).transpose(-2,-1) # B,F,T
        # learnable_weightx, learnable_weighty, std_ = torch.split(learnable_weightx_weighty_sigma_out, Freq, -2)
        # mean_ = torch.nn.functional.sigmoid(learnable_weightx[:, None, None, :, :,]) * y_cond_cplx + torch.nn.functional.sigmoid(learnable_weighty[:, None, None, :, :,]) * mix_cplx
        ################
        ################ learn wx,wy from noisy and condout 257dim snrnet
        # B,_,_,Freq,T = mix_cplx.shape
        # learnable_weightx_weighty_out = self.snrnet(y_cond_cplx, mix_cplx, z_cplx)
        # learnable_weightx, learnable_weighty, learnable_sigma = torch.split(learnable_weightx_weighty_out, Freq, -2) # learnable_sigma
        # mean_ = learnable_weightx[:, None, None, :, :,] * y_cond_cplx + learnable_weighty[:, None, None, :, :,] * mix_cplx
        # std_ = learnable_sigma
        ################

        ################ original SB
        y_cond_cplx_t = mean_ + std_[:, None, None, None, None] * z_cplx
        ################
        ################ 1dim or 257dim learnable wx,wy and sigma
        # y_cond_cplx_t = mean_ + std_[None, None, None,:, None] * z_cplx
        ################
        ################ learn wx,wy and sigma from noisy and condout 1dim
        # y_cond_cplx_t = mean_ + std_[:, None, None, None, :,] * z_cplx
        ################
        ################ learn wx,wy and sigma from noisy and condout 257dim
        # y_cond_cplx_t = mean_ + std_[:, None, None, :, :,] * z_cplx
        ################
        ################ learn wx,wy from noisy and condout 257dim snrnet
        # y_cond_cplx_t = mean_ + std_[:, None, None, :, :,] * z_cplx
        
        ################ original SB
        # score_y_cond_cplx = self.score_model(y_cond_cplx_t, std_* torch.ones(y_cond_cplx.shape[0], device=y_cond_cplx.device), cond)

        # with torch.set_grad_enabled(False):
        #     score_y_cond_cplx = self.score_model(y_cond_cplx_t, std_* torch.ones(y_cond_cplx.shape[0], device=y_cond_cplx.device), cond)
        #     mean_2,_,_,_,_ = self._mean(score_y_cond_cplx, mix_cplx, time/2)
        #     std_2 = self._std(time/2)
        #     y_cond_cplx_t2 = mean_2 + std_2[:, None, None, None, None] * z_cplx
        # with torch.set_grad_enabled(True):
        #     score_y_cond_cplx = self.score_model(y_cond_cplx_t2, std_2* torch.ones(y_cond_cplx.shape[0], device=y_cond_cplx.device), cond)
        ################
        ################ 1dim or 257dim learnable wx,wy and sigma / learn wx,wy and sigma from noisy and condout
        score_y_cond_cplx = self.score_model(y_cond_cplx_t, std_* torch.ones(y_cond_cplx.shape[0], device=y_cond_cplx.device), cond) #h=h
        # score_y_cond_cplx = self.score_model(y_cond_cplx_t, self.learnable_nc, cond)
        ################

        y_cond_score_cplx = score_y_cond_cplx
        
        y_cond_score = self.deliver_istft(y_cond_score_cplx)
        y_cond_score = self.clampoutput(y_cond_score, pad_left, pad_right)
        y_cond_score = y_cond_score.unsqueeze(1)

        # Generator optimization
        opt_score.zero_grad()

        # 6. Braun loss
        loss_braun_condout = self.loss_braun(torch.complex(y_cond_cplx[:,0].squeeze(1),y_cond_cplx[:,1].squeeze(1)).to(mix.device), torch.complex(target_cplx[:,0].squeeze(1),target_cplx[:,1].squeeze(1)).to(mix.device))
        loss_braun_condscoreout = self.loss_braun(torch.complex(y_cond_score_cplx[:,0].squeeze(1),y_cond_score_cplx[:,1].squeeze(1)).to(mix.device), torch.complex(target_cplx[:,0].squeeze(1),target_cplx[:,1].squeeze(1)).to(mix.device))

        # loss_sisnr_scoreout = self.loss_sisnr(y_cond_score, target_original) * -1.0 * 0.01
        loss_timel1_condscoreout = F.l1_loss(y_cond_score, target_original)# * 100
        # loss_snr = F.l1_loss(snr_esti, target_snr)

        # loss_mse_scoreout = F.mse_loss(y_cond_score_cplx, target_cplx)

        # loss_gen = loss_braun_condout + loss_braun_condscoreout + loss_timel1_condscoreout + 0.1 * loss_mse_scoreout

        loss_gen = loss_braun_condout + loss_braun_condscoreout + loss_timel1_condscoreout

        if torch.isnan(loss_gen) or torch.isinf(loss_gen):
            self.log("train_nan_detected", 1, on_step=True, prog_bar=True, logger=True)

            if not hasattr(self, "_nan_printed"):
                self._nan_printed = False

            if not self._nan_printed:
                print(
                    f"[NaN/Inf] epoch={self.current_epoch} "
                    f"step={self.global_step} "
                    f"batch_idx={batch_idx}\n"

                    f"loss_braun_condout={loss_braun_condout.item()}\n"
                    f"loss_braun_condscoreout={loss_braun_condscoreout.item()}\n"
                    f"loss_timel1_condscoreout={loss_timel1_condscoreout.item()}\n"

                    f"mix_nan={torch.isnan(mix_cplx).any().item()} "
                    f"mix_inf={torch.isinf(mix_cplx).any().item()} "
                    f"mix_max={mix_cplx.abs().max().item():.6e}\n"

                    f"cond_nan={torch.isnan(y_cond_cplx).any().item()} "
                    f"cond_inf={torch.isinf(y_cond_cplx).any().item()} "
                    f"cond_max={y_cond_cplx.abs().max().item():.6e}\n"

                    f"target_nan={torch.isnan(target_cplx).any().item()} "
                    f"target_inf={torch.isinf(target_cplx).any().item()} "
                    f"target_max={target_cplx.abs().max().item():.6e}\n"

                    f"mean_nan={torch.isnan(mean_).any().item()} "
                    f"mean_inf={torch.isinf(mean_).any().item()} "
                    f"mean_max={mean_.abs().max().item():.6e}\n"

                    f"std_nan={torch.isnan(std_).any().item()} "
                    f"std_inf={torch.isinf(std_).any().item()} "
                    f"std_max={std_.abs().max().item():.6e}\n"

                    f"xt_nan={torch.isnan(y_cond_cplx_t).any().item()} "
                    f"xt_inf={torch.isinf(y_cond_cplx_t).any().item()} "
                    f"xt_max={y_cond_cplx_t.abs().max().item():.6e}\n"

                    f"score_nan={torch.isnan(score_y_cond_cplx).any().item()} "
                    f"score_inf={torch.isinf(score_y_cond_cplx).any().item()} "
                    f"score_max={score_y_cond_cplx.abs().max().item():.6e}\n"

                    f"wav_nan={torch.isnan(y_cond_score).any().item()} "
                    f"wav_inf={torch.isinf(y_cond_score).any().item()} "
                    f"wav_max={y_cond_score.abs().max().item():.6e}\n"

                    f"target_wav_nan={torch.isnan(target_original).any().item()} "
                    f"target_wav_inf={torch.isinf(target_original).any().item()} "
                    f"target_wav_max={target_original.abs().max().item():.6e}",
                    flush=True,
                )
                self._nan_printed = True

            opt_score.zero_grad(set_to_none=True)
            return {"loss": torch.tensor(0.0, device=mix.device)}

        self.manual_backward(loss_gen)

        grad_norm_score = torch.nn.utils.clip_grad_norm_(
            self.get_score_model().parameters(), self.grad_clip_vals.score
        )

        grad_norm_cond = torch.nn.utils.clip_grad_norm_(
            self.condition_model.parameters(), self.grad_clip_vals.cond
        )

        # grad_norm_snrnet = torch.nn.utils.clip_grad_norm_(
        #     self.snrnet.parameters(), self.grad_clip_vals.cond
        # )
        opt_score.step()
        if self.ema is not None:
            self.ema.update(self.model_parameters())
        if has_schedulers:
            self.step_schedulers(sch_score)
       
        self.log(
            "train/loss_braun_condscoreout",
            loss_braun_condscoreout,
            prog_bar=True,
            batch_size=mix.shape[0],
            **self.log_kwargs,
        )
        self.log(
            "train/loss_braun_condout",
            loss_braun_condout,
            prog_bar=True,
            batch_size=mix.shape[0],
            **self.log_kwargs,
        )
        self.log(
            "train/loss_timel1_condscoreout",
            loss_timel1_condscoreout,
            prog_bar=True,
            batch_size=mix.shape[0],
            **self.log_kwargs,
        )

       
        self.log("grad/score", grad_norm_score, **self.log_kwargs)
        self.log("grad/cond", grad_norm_cond, **self.log_kwargs)
        # self.log("grad/snrnet", grad_norm_snrnet, **self.log_kwargs)
       
                    
        # if torch.isnan(loss_gen):
        #     print(
        #         f"Found NaN!! Please investigate. {loss_timel1_condscoreout=} "
        #         f"{loss_braun_condout=}"
        #     )
        #     raise RuntimeError("loss_gen is NaN")
        #     # breakpoint()

    def step_schedulers(self, sch_score):
        # step the schedulers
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
        # generator
        opt_kwargs = OmegaConf.to_container(self.opt_kwargs.generator, resolve=True)

        # We can have a list of keywords to exclude from weight decay
        weight_decay = opt_kwargs.pop("weight_decay", 0.0)
        wd_exclude_list = opt_kwargs.pop("weight_decay_exclude", [])

        def pick_excluded(name):
            return any([kw in name for kw in wd_exclude_list])

        excluded = []
        others = []
        for submod in [self.get_score_model(), self.condition_model]: #, self.snrnet
            excluded += [
                p
                for (name, p) in submod.named_parameters()
                if pick_excluded(name) and p.requires_grad
            ]
            others += [
                p
                for (name, p) in submod.named_parameters()
                if not pick_excluded(name) and p.requires_grad
            ]

        without_weight_decay = {"params": excluded}
        with_weight_decay = {"params": others, "weight_decay": weight_decay}

        # we may have some frozen layers, so we remove these parameters
        # from the optimization
        log.info(f"set optim with {self.opt_kwargs}")
        opt_kwargs = {
            **{"params": [without_weight_decay, with_weight_decay]},
            **opt_kwargs,
        }
        optimizer_gen = instantiate(
            config=opt_kwargs, _recursive_=False, _convert_="all"
        )


        self.grad_clip_vals = self.opt_kwargs.grad_clip_vals
        self.grad_clipper = None

        if self.schedule_kwargs is not None:
            scheduler_gen = instantiate_scheduler(
                self.schedule_kwargs.get("generator"), optimizer_gen
            )
            return [optimizer_gen], [scheduler_gen]
        else:
            return [optimizer_gen]

    def on_after_backward(self):
        pass