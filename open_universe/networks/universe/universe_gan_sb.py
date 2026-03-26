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

        print("guided_anisotropic", self.guided_anisotropic, "detach_cond", self.detach_cond, "inputoutput_magcompression", self.inputoutput_magcompression)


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

    def training_step(self, batch, batch_idx):
        opt_score = self.optimizers()
        sch_score = self.lr_schedulers()
        has_schedulers = sch_score is not None

        batch = batch[:4]
        mix, target, target_snr, fs = batch

        if isinstance(fs, torch.Tensor):
            fs = int(fs[0].item()) if fs.ndim > 0 else int(fs.item())
        else:
            fs = int(fs)

        target_snr = target_snr[:, 0].unsqueeze(-1)
        target_original = target

        if getattr(self.train_kwargs, "dynamic_mixing", False):
            noise = mix - target
            perm = torch.randperm(noise.shape[0], device=noise.device)
            mix = target + noise[perm, ...]

        (mix, target, target_original), *stats = self.normalize_batch(
            (mix, target, target_original), norm=self.normalization_norm
        )

        mix, pad_left, pad_right = self.padinput(mix)
        target, *_ = self.padinput(target)

        mix = self.transform(mix)
        target = self.transform(target)

        # unified STFT path: always use wrapper STFT
        mix_cplx = self.condition_model.wav_to_spec(mix, fs)       # [B,2,1,F,T]
        target_cplx = self.condition_model.wav_to_spec(target, fs) # [B,2,1,F,T]

        _, time = self.sample_sigma(mix, self.train_kwargs.time_sampling, 0.0, 1.0)

        z_cplx = torch.randn_like(
            torch.complex(mix_cplx[:, 0], mix_cplx[:, 1]),
            device=mix_cplx.device,
        )
        z_cplx = torch.stack([z_cplx.real, z_cplx.imag], 1)  # [B,2,1,F,T]

        # conditioning
        cond, y_cond_cplx, h, mask_mag = self.condition_model(mix, fs)  # [B,2,1,F,T]

        if self.inputoutput_magcompression:
            y_cond_cplx = self.spec_back(y_cond_cplx)

        y_cond = self.condition_model.spec_to_wav(y_cond_cplx, fs)
        y_cond = self.clampoutput(y_cond, pad_left, pad_right)
        y_cond = y_cond.unsqueeze(1)

        min_len_cond = min(y_cond.shape[-1], target_original.shape[-1])
        y_cond = y_cond[..., :min_len_cond]
        
        if self.detach_cond:
            cond = [c.detach() for c in cond]

        # original SB mean/std path
        mean_, _, _, _, _ = self._mean(y_cond_cplx, mix_cplx, time)
        std_ = self._std(time)

        y_cond_cplx_t = mean_ + std_[:, None, None, None, None] * z_cplx

        # score model
        score_y_cond_cplx = self.score_model(y_cond_cplx, std_, cond)
        y_cond_score_cplx = score_y_cond_cplx  # [B,2,1,F,T]

        # -------- fix F mismatch before iSTFT / Braun --------
        expected_F = mix_cplx.shape[-2]
        current_F = y_cond_score_cplx.shape[-2]

        if current_F != expected_F:
            spec_4d = y_cond_score_cplx.squeeze(2)  # [B,2,F,T]
            spec_4d = torch.nn.functional.interpolate(
                spec_4d,
                size=(expected_F, spec_4d.shape[-1]),
                mode="bilinear",
                align_corners=False,
            )
            y_cond_score_cplx = spec_4d.unsqueeze(2)  # [B,2,1,F,T]

        y_cond_score = self.condition_model.spec_to_wav(y_cond_score_cplx, fs)
        y_cond_score = self.clampoutput(y_cond_score, pad_left, pad_right)
        y_cond_score = y_cond_score.unsqueeze(1)

        min_len = min(y_cond_score.shape[-1], target_original.shape[-1])
        y_cond_score = y_cond_score[..., :min_len]
        target_original = target_original[..., :min_len]

        # Generator optimization
        opt_score.zero_grad()

        pred_cond = torch.complex(
            y_cond_cplx[:, 0].squeeze(1),
            y_cond_cplx[:, 1].squeeze(1),
        ).to(mix.device)

        pred_score = torch.complex(
            y_cond_score_cplx[:, 0].squeeze(1),
            y_cond_score_cplx[:, 1].squeeze(1),
        ).to(mix.device)

        tgt_spec = torch.complex(
            target_cplx[:, 0].squeeze(1),
            target_cplx[:, 1].squeeze(1),
        ).to(mix.device)

        loss_braun_condout = self.loss_braun(pred_cond, tgt_spec)
        loss_braun_condscoreout = self.loss_braun(pred_score, tgt_spec)
        loss_timel1_condscoreout = F.l1_loss(y_cond_score, target_original)

        loss_gen = loss_braun_condout + loss_braun_condscoreout + loss_timel1_condscoreout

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

        if torch.isnan(loss_gen):
            print(
                f"Found NaN!! Please investigate. "
                f"{loss_timel1_condscoreout=} {loss_braun_condout=}"
            )
            breakpoint()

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

