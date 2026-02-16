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

import math
import torch
import torchaudio
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_ema import ExponentialMovingAverage

from ... import lora
from .blocks_customizedlookahead import PReLU_Conv, ConvBlock, remove_weight_norm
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

class UniverseGANLoRA(Universe):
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

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_mels=80,
            n_fft=640,
            hop_length=160,
            center=False,
        )
        
        pretrained_ckpt = torch.load("/beegfs/work/yihuifu/open-universe-freqdomain/exp/universepp_goodix_16k/noncausal_condition+scorewithinoutnormdnn_braunloss+timescoremse+0.01freqscoremse_sigma5_timedomaingaussiannoise_fixscorednnbug_2/checkpoints/step-00300000_pesq-2.8336.ckpt", map_location=torch.device('cpu'))
        condition_dnn_state_dict = {k.replace("condition_model.", ""): v
                            for k, v in pretrained_ckpt["state_dict"].items()
                            if k.startswith("condition_model.")}
        self.condition_model.load_state_dict(condition_dnn_state_dict)
        score_dnn_state_dict = {k.replace("_edm_model.", ""): v
                            for k, v in pretrained_ckpt["state_dict"].items()
                            if k.startswith("_edm_model.")}
        self._edm_model.load_state_dict(score_dnn_state_dict)
        self.ema.load_state_dict(pretrained_ckpt["ema"])
        self.condition_model.train()  # loader puts in eval mode
        self._edm_model.train()  # loader puts in eval mode
        self._fix_model()

        self.n_steps = 8
        self.n_steps_backprop = 2
        self.lora_rank=4
        self.lora_alpha=4.0
        # toggle the ema weights and remove unused modules in the original model
        
        if isinstance(self.score_model, torch.nn.Module):
            lora.inject(self.score_model, self.lora_rank, self.lora_alpha)
        else:
            lora.inject(self._edm_model, self.lora_rank, self.lora_alpha)
        lora.inject(self.condition_model, self.lora_rank, self.lora_alpha)
        lora.freeze_parameters_except_lora_and_bias(
                self.condition_model, train_biases=True, train_names=[]
        )
        lora.freeze_parameters_except_lora_and_bias(
                self._edm_model, train_biases=True, train_names=[]
        )
        self.ema_decay = getattr(self.train_kwargs, "ema_decay", 0.0)
        log.info(f"Use EMA with decay {self.ema_decay}")
        if self.ema_decay > 0.0:
            self.ema = ExponentialMovingAverage(
                self.trainable_parameters(), decay=self.ema_decay
            )
            self._error_loading_ema = False
        else:
            self.ema = None
            self._error_loading_ema = False

    
    def train(self, mode=True, no_ema=False):
        # res = super().train(
        #     mode
        # )  # call the standard `train` method with the given mode

        if self.ema is None:
            return res

        if not self._error_loading_ema:
            if mode is False and not no_ema:
                # eval
                self.ema.store(self.trainable_parameters())  # store current params in EMA
                self.ema.copy_to(
                    self.trainable_parameters()
                )  # copy EMA parameters over current params for evaluation
            else:
                # train
                if self.ema.collected_params is not None:
                    self.ema.restore(
                        self.trainable_parameters()
                    )  # restore the EMA weights (if stored)
        return True

    def _fix_model(self):
        # toggle the ema weights
        if self.ema is not None:
            self.ema.copy_to(self.model_parameters())
            self.ema = None  # remove ema after that
        remove_weight_norm(self.condition_model)
        remove_weight_norm(self._edm_model)

    def trainable_parameters(self):
        for p in self.parameters():
            if p.requires_grad:
                yield p

    def compute_mel_spec(self, x):
        x = self.mel_spec(x)
        x = x.squeeze(1)
        norm = (x**2).sum(dim=-2, keepdim=True).mean(dim=-1, keepdim=True).sqrt()
        x = x / norm.clamp(min=1e-5)
        return x

    def init_losses(self, condition_model, losses, training):
        """initialize the GAN losses here"""
        # # define discriminators. MPD is used by default
        # self.loss_mpd = gan.MultiPeriodDiscriminator(losses.multi_period_discriminator)

        # # define additional discriminators. BigVGAN uses MRD as default
        # self.loss_mrd = gan.MultiResolutionDiscriminator(losses.multi_resolution_discriminator)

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
            self.get_score_model().parameters(), self.condition_model.parameters()
        )
        # params = itertools.chain(
        #     self.condition_model.parameters()
        # )
        if self.signal_decoupling_layer is not None:
            params = itertools.chain(params, self.signal_decoupling_layer.parameters())
        return params

    def aux_to_wav(self, y_aux):
        if self.signal_decoupling_layer is not None:
            return self.signal_decoupling_layer(y_aux)
        else:
            return y_aux

    def training_step(self, batch, batch_idx):
        # opt_score, opt_disc = self.optimizers()
        opt_score = self.optimizers()
        # sch_score, sch_disc = self.lr_schedulers()
        sch_score = self.lr_schedulers()
        has_schedulers = True

        batch = batch[:2]
        mix, target = batch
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

        if self.inputoutput_magcompression:
            mix_cplx = self.spec_fwd(mix_cplx)
            target_cplx = self.spec_fwd(target_cplx)

        # sigma, _ = self.sample_sigma(mix, self.train_kwargs.time_sampling, 0.0, 1.0)
        # compute parameters
        delta_t = 1.0 / (self.n_steps - 1)
        sigma_ratio = (
            self.diff_kwargs.sigma_max / self.diff_kwargs.sigma_min
        )
        gamma = sigma_ratio**-delta_t
        eta = 1 - gamma**self.diff_kwargs.epsilon
        # beta = math.sqrt(1 - ((1 - eta) / gamma) ** 2)  # paper original
        beta = math.sqrt(
            1 - gamma ** (2 * (self.diff_kwargs.epsilon - 1.0))
        )  # in terms of gamma only

        # discretize time
        time = torch.linspace(0, 1, self.n_steps).type_as(mix)
        time = time.flip(dims=[0])
        sigma = self.get_std_dev(time)
        sigma = torch.broadcast_to(sigma[None, :], (mix.shape[0], sigma.shape[0]))


        # sample the noise and create the target
        # z_cplx = torch.randn([mix_cplx.shape[0], mix_cplx.shape[3], mix_cplx.shape[4]], dtype=torch.complex64, device=mix_cplx.device) # [B,F,T]
        # z_cplx = torch.stack([z_cplx.real, z_cplx.imag], 1).unsqueeze(2) # [B,2,1,F,T]
        # z = self.deliver_istft(z_cplx)
        # z = self.clampoutput(z, pad_left, pad_right).unsqueeze(1)

        z = torch.randn(mix.shape, dtype=mix.dtype, device=mix.device)
        z_cplx = self.deliver_stft(z)
        z = self.clampoutput(z, pad_left, pad_right)

        # run computations
        cond, y_cond_cplx, _, mask_mag = self.condition_model(mix_cplx)
        if self.inputoutput_magcompression:
            y_cond_cplx = self.spec_back(y_cond_cplx)

        y_cond = self.deliver_istft(y_cond_cplx)
        y_cond = self.clampoutput(y_cond, pad_left, pad_right)
        y_cond = y_cond.unsqueeze(1)

        if self.detach_cond:
            cond = [c.detach() for c in cond]

        # compute score
        if self.guided_anisotropic:
            target_mag = (target_cplx[:,0]**2 + target_cplx[:,1]**2) ** 0.5
            noise_cplx = mix_cplx - target_cplx
            noise_mag = (noise_cplx[:,0]**2 + noise_cplx[:,1]**2) ** 0.5
            denominator = (noise_mag**2 + target_mag**2 + torch.finfo(torch.float32).eps)**0.5
            mask_mag = target_mag / denominator
            z_cplx = self.get_processed_z_guided_anisotropic(z_cplx, mask_mag)
            z = self.deliver_istft(z_cplx)
            z = self.clampoutput(z, pad_left, pad_right).unsqueeze(1)

        # initial value
        x_t = sigma[:, 0, None, None, None, None] * z_cplx
        # diffusion steps
        for n in range(0, self.n_steps - 1):
            with torch.set_grad_enabled(n >= self.n_steps - self.n_steps_backprop):
                s_now = sigma[:, n]
                s_next = sigma[:, n + 1]
                score_cplx = self.score_model(x_t, s_now, cond)
                z = torch.randn(mix.shape, dtype=mix.dtype, device=mix.device)
                z_cplx_origin = self.deliver_stft(z)
                z_cplx = z_cplx_origin * s_next[:, None, None, None, None]
                x_t = x_t + s_now[..., None, None, None, None] ** 2 * eta * score_cplx + beta * z_cplx

        # last step always uses backprop
        with torch.set_grad_enabled(self.n_steps_backprop > 0):
            score_cplx = self.score_model(x_t, sigma[:, -1], cond)
            x_score_cplx = x_t + sigma[:, -1, None, None, None, None] ** 2 * score_cplx


        if self.signal_decoupling_layer:
            x_score_cplx = self.signal_decoupling_layer(y_cond_cplx, x_score_cplx)
        
        if self.inputoutput_magcompression:
            x_score_cplx = self.spec_back(x_score_cplx)
            target_cplx = self.spec_back(target_cplx)
        x_score = self.deliver_istft(x_score_cplx)
        x_score = self.clampoutput(x_score, pad_left, pad_right)
        x_score = x_score.unsqueeze(1)

        

        # use a simple mel loss to regularize training
        # mel_y_est = self.compute_mel_spec(y_cond)
        # mel_target = self.compute_mel_spec(target_original)
        # mel_x_score = self.compute_mel_spec(x_score)


        # Generator optimization
        opt_score.zero_grad()

        # 1. Score loss
        # l_score = self.loss_score(sigma[:, None, None, None, None] * score_cplx, -1.0*z_cplx) * 0.01
        # l_score = self.loss_score(sigma[:, None, None, None] * ((score_cplx[:,0]**2+score_cplx[:,1]**2)**0.5)**0.3, 
        #                             -1.0*((z_cplx[:,0]**2+z_cplx[:,1]**2)**0.5)**0.3)
        # l_score_time = self.loss_score(sigma[..., None, None] * score, -z)

        # 2. L1 Mel-Spectrogram Loss
        # loss_mel = torch.nn.functional.l1_loss(mel_y_est, mel_target)
        # loss_mel_x_score = torch.nn.functional.l1_loss(mel_x_score, mel_target)

        # 3. Auxiliary loss
        if self.loss_aux is not None:
            # optional linear warmup of the loss if it is introduced late
            aux_loss_schedule = self.losses_kwargs.get("aux_loss_schedule", {})
            start_step = aux_loss_schedule.get("start_step", 0)
            warmup_steps = aux_loss_schedule.get("warmup_steps", 0)
            if self.global_step >= start_step:
                w = (
                    min(1.0, (self.global_step - start_step) / warmup_steps)
                    if warmup_steps > 0
                    else 1.0
                )
                loss_aux = w * self.loss_aux(y_est, target_original)
            else:
                loss_aux = 0.0
        else:
            loss_aux = 0.0

        # # 4. MPD loss
        # y_df_hat_r, y_df_hat_g, fmap_f_r, fmap_f_g = self.loss_mpd(
        #     target_original, y_cond
        # )
        # loss_fm_f = gan.feature_loss(fmap_f_r, fmap_f_g)
        # loss_gen_f, losses_gen_f = gan.generator_loss(y_df_hat_g)

        # # 5. MRD loss
        # y_ds_hat_r, y_ds_hat_g, fmap_s_r, fmap_s_g = self.loss_mrd(
        #     target_original, y_cond
        # )
        # loss_fm_s = gan.feature_loss(fmap_s_r, fmap_s_g)
        # loss_gen_s, losses_gen_s = gan.generator_loss(y_ds_hat_g)

        # 6. Braun loss
        loss_braun_condout = self.loss_braun(torch.complex(y_cond_cplx[:,0].squeeze(1),y_cond_cplx[:,1].squeeze(1)).to(mix.device), torch.complex(target_cplx[:,0].squeeze(1),target_cplx[:,1].squeeze(1)).to(mix.device))
        # loss_braun_scoreout = self.loss_braun(torch.complex(x_score_cplx[:,0].squeeze(1),x_score_cplx[:,1].squeeze(1)).to(mix.device), torch.complex(target_cplx[:,0].squeeze(1),target_cplx[:,1].squeeze(1)).to(mix.device))

        # 8. score out loss
        loss_pesq_scoreout = self.loss_pesq(target_original, x_score) * 0.1
        pesq_mos_scoreout = self.loss_pesq.mos(target_original, x_score)
        loss_sisnr_scoreout = self.loss_sisnr(x_score, target_original) * -1.0 * 0.01

        # loss_gen = (
        #     l_score * self.losses_kwargs.weights.score + l_score_time * self.losses_kwargs.weights.score
        #     + loss_mel * self.losses_kwargs.weights.mel_l1
        #     + loss_aux * self.losses_kwargs.weights.get("aux", 1.0)
        # )
        # if self.global_step >= self.disc_freeze_step:
        #     loss_gen = loss_gen + loss_gen_s + loss_fm_s #loss_gen_s + loss_gen_f + loss_fm_s + loss_fm_f
        # loss_gen = l_score * self.losses_kwargs.weights.score + l_score_time * self.losses_kwargs.weights.score + loss_braun_condout# + loss_braun_scoreout
        loss_gen = loss_braun_condout + loss_pesq_scoreout + loss_sisnr_scoreout
        # loss_gen = loss_braun_condout

        self.manual_backward(loss_gen)

        grad_norm_score = torch.nn.utils.clip_grad_norm_(
            self.get_score_model().parameters(), self.grad_clip_vals.score
        )

        grad_norm_cond = torch.nn.utils.clip_grad_norm_(
            self.condition_model.parameters(), self.grad_clip_vals.cond
        )
        opt_score.step()
        if self.ema is not None:
            self.ema.update(self.trainable_parameters())
        # if has_schedulers:
            # self.step_schedulers(sch_score, sch_disc)
        if has_schedulers:
            self.step_schedulers(sch_score)

        # every few steps, we log stuff
        # self.log(
        #     "train/loss_disc",
        #     loss_disc,
        #     batch_size=mix.shape[0],
        #     prog_bar=True,
        #     **self.log_kwargs,
        # )
        # self.log(
        #     "train/loss_mpd", loss_disc_f, batch_size=mix.shape[0], **self.log_kwargs
        # )
        # self.log(
        #     "train/loss_mrd", loss_disc_s, batch_size=mix.shape[0], **self.log_kwargs
        # )

        # self.log(
        #     "train/loss_braun_scoreout",
        #     loss_braun_scoreout,
        #     prog_bar=True,
        #     batch_size=mix.shape[0],
        #     **self.log_kwargs,
        # )
        self.log(
            "train/loss_braun_condout",
            loss_braun_condout,
            prog_bar=True,
            batch_size=mix.shape[0],
            **self.log_kwargs,
        )
        self.log(
            "train/loss_pesq_scoreout",
            loss_pesq_scoreout,
            prog_bar=True,
            batch_size=mix.shape[0],
            **self.log_kwargs,
        )
        self.log(
            "train/loss_sisnr_scoreout",
            loss_sisnr_scoreout,
            prog_bar=True,
            batch_size=mix.shape[0],
            **self.log_kwargs,
        )
        self.log(
            "train/pesq_mos_scoreout",
            pesq_mos_scoreout,
            prog_bar=True,
            batch_size=mix.shape[0],
            **self.log_kwargs,
        )
        # self.log("train/score", l_score, batch_size=mix.shape[0], **self.log_kwargs)
        # self.log("train/score_time", l_score_time, batch_size=mix.shape[0], **self.log_kwargs)
        # self.log(
        #     "train/signal_mel", loss_mel, batch_size=mix.shape[0], **self.log_kwargs
        # )
        # self.log(
        #     "train/scoreout_mel", loss_mel_x_score, batch_size=mix.shape[0], **self.log_kwargs
        # )
        if self.loss_aux is not None:
            self.log(
                "train/signal_aux", loss_aux, batch_size=mix.shape[0], **self.log_kwargs
            )
        # self.log("train/mrd_fm", loss_fm_s, batch_size=mix.shape[0], **self.log_kwargs)
        # self.log("train/mpd_fm", loss_fm_f, batch_size=mix.shape[0], **self.log_kwargs)
        # self.log(
        #     "train/mrd_gen", loss_gen_s, batch_size=mix.shape[0], **self.log_kwargs
        # )
        # self.log(
            # "train/mpd_gen", loss_gen_f, batch_size=mix.shape[0], **self.log_kwargs
        # )
        self.log("grad/score", grad_norm_score, **self.log_kwargs)
        self.log("grad/cond", grad_norm_cond, **self.log_kwargs)
        # self.log("grad/mpd", grad_norm_mpd, **self.log_kwargs)
        # self.log("grad/mrd", grad_norm_mrd, **self.log_kwargs)
                    
        if torch.isnan(loss_gen):
            print(
                # f"Found NaN!! Please investigate. {l_score=} {loss_mel=} "
                # f"{loss_gen_s=} {loss_gen_f=} {loss_fm_s=} {loss_fm_f=}"
                f"Found NaN!! Please investigate. {l_score=} "
                f"{l_score_time=} {loss_mel_x_score=}"
            )
            breakpoint()

    # def step_schedulers(self, sch_score, sch_disc):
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
        # step_scheduler(
        #     sch_disc,
        #     self.schedule_kwargs.discriminator.interval,
        #     self.schedule_kwargs.discriminator.frequency,
        #     self.current_epoch,
        #     self.global_step,
        #     self.trainer.is_last_batch,
        #     loss_val=None,
        # )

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
        # for submod in [self.get_score_model(), self.condition_model, self.signal_decoupling_layer]:
        for submod in [self.get_score_model(), self.condition_model]:
        # for submod in [self.condition_model]:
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

        # # optimizer discriminator
        # params_disc = list(self.loss_mrd.parameters())# + list(self.loss_mpd.parameters())
        # optimizer_disc = instantiate(
        #     self.opt_kwargs.discriminator, params=params_disc, _recursive_=False
        # )

        self.grad_clip_vals = self.opt_kwargs.grad_clip_vals
        self.grad_clipper = None

        if self.schedule_kwargs is not None:
            scheduler_gen = instantiate_scheduler(
                self.schedule_kwargs.get("generator"), optimizer_gen
            )
            # scheduler_disc = instantiate_scheduler(
            #     self.schedule_kwargs.get("discriminator"), optimizer_disc
            # )
            # return [optimizer_gen, optimizer_disc], [scheduler_gen, scheduler_disc]
            return [optimizer_gen], [scheduler_gen]
        else:
            # return [optimizer_gen, optimizer_disc]
            return [optimizer_gen]

    def on_after_backward(self):
        pass
