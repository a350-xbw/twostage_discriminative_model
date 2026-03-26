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
The UNIVERSE(++) model with MDN loss

Author: Robin Scheibler (@fakufaku)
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
# from .blocks import remove_weight_norm
from .blocks_customizedlookahead import remove_weight_norm
from .snrnet import SBNet_Interleaving, SNRNet_Naive
from .blocks_customizedlookahead import PReLU_Conv
# torch.set_printoptions(threshold=torch.inf, linewidth=200)

log = logging.getLogger(__name__)


def randn(x, sigma, rng=None):
    noise = torch.randn(x.shape, dtype=torch.complex32, device=x.device, generator=rng)
    return noise * sigma[:, None, None]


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
        edm=None,
        guided_anisotropic=False,
        inputoutput_magcompression=False,
        mel_n_mels=80,
        mel_win_ms=40.0,
        mel_hop_ms=10.0,
        mel_f_min=0.0,
        mel_f_max=None,
        mel_center=False
    ):
        # init superclass
        super().__init__()
        self.save_hyperparameters()
        
        self.mel_n_mels = int(mel_n_mels)
        self.mel_win_ms = float(mel_win_ms)
        self.mel_hop_ms = float(mel_hop_ms)
        self.mel_f_min = float(mel_f_min)
        self.mel_f_max = mel_f_max
        self.mel_center = bool(mel_center)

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

        # optional EDM loss function from paper
        # Elucidating the Design Space of Diffusion-Based Generative Models
        if edm is not None:
            log.info("Use EDM network parameterization")
            # store the parameters
            self.edm_kwargs = edm
            # wrap the original score function
            self._edm_model = instantiate(score_model, _recursive_=False)
            self.score_model = self._edm_score_wrapper
            self.with_edm = True
        else:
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

        # self.snrnet = SBNet_Interleaving(getattr(condition_model, "encoder_act_type", "prelu"))
        # self.snrnet = SNRNet_Naive()

        # for moving average of weights
        # we exclude the loss parameters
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
        # self.loss_pesq = PESQLoss(1.0, sample_rate=16000)
        
        from torchmetrics.audio import ScaleInvariantSignalNoiseRatio
        self.loss_sisnr = ScaleInvariantSignalNoiseRatio()
        # from ...losses import NISQA_Feature_Loss, load_nisqa_model
        # nisqa_model = load_nisqa_model('/beegfs/work/yihuifu/svmlspeech/dependencies/NISQA/weights/nisqa.tar', device='cuda')
        # nisqa_model.eval()
        # self.loss_nisqa = NISQA_Feature_Loss(nisqa_model)
        # from ...losses import PhonemeCTCLoss
        # self.loss_phoctc = PhonemeCTCLoss(device="cuda")
        self.c = 0.3
        self.k = 2.6

        # self.learnable_weightx = torch.nn.Parameter(torch.randn(257))  # 可学习参数1
        # self.learnable_weighty = torch.nn.Parameter(torch.randn(257))  # 可学习参数2
        # self.learnable_sigma = torch.nn.Parameter(torch.randn(257))  # 可学习参数3
        # self.learnable_weightx_weighty_sigma = torch.nn.Linear(257*2*2, 3*257)
        # self.learnable_nc = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(1, 16)), torch.nn.Parameter(torch.randn(1, 32)), torch.nn.Parameter(torch.randn(1, 64)), torch.nn.Parameter(torch.randn(1, 128)), torch.nn.Parameter(torch.randn(1, 128)), torch.nn.Parameter(torch.randn(1, 128)), torch.nn.Parameter(torch.randn(1, 128)), torch.nn.Parameter(torch.randn(1, 64)), torch.nn.Parameter(torch.randn(1, 32)), torch.nn.Parameter(torch.randn(1, 16))])
     

    def padinput(self, x):
        pad_tot = self.stft_kwargs.win_length - self.stft_kwargs.hop_length
        pad_left, pad_right = pad_tot//2, pad_tot-pad_tot//2
        r = x.shape[-1] % self.stft_kwargs.hop_length
        if r != 0:
            pad = self.stft_kwargs.hop_length - r
        else:
            pad = 0
        x = torch.nn.functional.pad(x,(pad_left, pad + pad_right))
        return x, pad_left, pad + pad_right

    def compute_mel_spec(self, x, fs):
        if isinstance(fs, torch.Tensor):
            fs = int(fs[0].item()) if fs.ndim > 0 else int(fs.item())
        else:
            fs = int(fs)

        n_fft = max(16, int(round(fs * self.mel_win_ms / 1000.0)))
        hop_length = max(1, int(round(fs * self.mel_hop_ms / 1000.0)))
        f_max = float(fs / 2.0) if self.mel_f_max is None else float(self.mel_f_max)

        mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=fs,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            n_mels=self.mel_n_mels,
            f_min=self.mel_f_min,
            f_max=f_max,
            center=self.mel_center,
        ).to(x.device)

        x = mel_spec(x)
        x = x.squeeze(1)
        norm = (x**2).sum(dim=-2, keepdim=True).mean(dim=-1, keepdim=True).sqrt()
        x = x / norm.clamp(min=1e-5)
        return x
    
    def clampoutput(self, x, pad_left, pad_right):
        return x[..., pad_left:-pad_right]

    def deliver_stft(self, x):
        x_out = torch.stft(
            x[:,0],
            n_fft=self.stft_kwargs.n_fft,
            hop_length=self.stft_kwargs.hop_length,
            win_length=self.stft_kwargs.win_length,
            window=torch.hann_window(self.stft_kwargs.win_length, dtype=torch.float32, device=x.device),
            center=True,
            onesided=True,
            return_complex=True,
        )
        x_out = torch.stack([x_out.real, x_out.imag], -1)
        x_out = x_out.permute(0,3,1,2).unsqueeze(2)
        return x_out

    def deliver_istft(self, x):
        x = x.squeeze(2)
        x = torch.complex(x[:,0], x[:,1]).to(x.device)
        return torch.istft(
            x,
            n_fft=self.stft_kwargs.n_fft,
            hop_length=self.stft_kwargs.hop_length,
            win_length=self.stft_kwargs.win_length,
            window=torch.hann_window(self.stft_kwargs.win_length, dtype=torch.float32, device=x.device),
            center=True,
            onesided =True
        )

    def norm_score(self, x):
        x = x.squeeze(2)
        norm = (x**2).mean(dim=-2, keepdim=True).mean(dim=-1, keepdim=True).sqrt()
        x = x / norm.clamp(min=1e-5)
        return x

    def model_parameters(self):
        return itertools.chain(
            self.get_score_model().parameters(), self.condition_model.parameters()#, self.snrnet.parameters()
        )

    def remove_weight_norm(self):
        remove_weight_norm(self)

    def init_losses(self, condition_model, losses, training):
        alpha_per_sample = losses.get("mdn_alpha_per_sample", False)
        log.info(f"Losses: Mixture density networks with {alpha_per_sample=}")
        """separate this init to allow to redefine in derived class"""

        cond_input_channels = getattr(condition_model, "input_channels", 1)
        num_targets = 2 if self.with_noise_target else 1

        if losses.weights.signal > 0.0:
            self.loss_signal = MixtureDensityNetworkLoss(
                est_channels=self.n_channels,
                tgt_channels=cond_input_channels * num_targets,
                n_comp=losses.mdn_n_comp,
                sampling_rate=self.fs // cond_input_channels,
                sample_len_s=training.audio_len,
                alpha_per_sample=alpha_per_sample,
            )
        else:
            self.loss_signal = None
        if losses.weights.latent > 0.0:
            self.loss_latent = MixtureDensityNetworkLoss(
                est_channels=self.latent_n_channels,
                tgt_channels=condition_model.n_mels * num_targets,
                n_comp=losses.mdn_n_comp,
                sampling_rate=self.fs // (cond_input_channels * self.tot_ds),
                sample_len_s=training.audio_len,
                alpha_per_sample=alpha_per_sample,
            )
        else:
            self.loss_latent = None
        self.loss_score = instantiate(losses.score_loss, _recursive_=False)

    def normalize_batch(self, batch, norm=None):
        if norm is None:
            norm = self.normalization_norm
        return utils.normalize_batch(batch, norm=norm, **self.normalization_kwargs)

    def _get_edm_weights(self, sigma):
        level_db = self.edm_kwargs.get(
            "data_level_db", self.normalization_kwargs.get("level_db", 0.0)
        )
        sigma_data = 10.0 ** (level_db / 20.0)
        sigma_norm = (sigma**2 + sigma_data**2) ** 0.5

        weights = {
            "skip": sigma_data**2 / (sigma**2 + sigma_data**2),
            "in": 1.0 / sigma_norm,
            "out": sigma * sigma_data / sigma_norm,
            "noise": self.edm_kwargs.noise,
        }

        return weights

    def get_score_model(self):
        if self.with_edm:
            return self._edm_model
        else:
            return self.score_model

    def _edm_score_wrapper(self, x, sigma, cond, with_speech_est=False): #, h=None
        score = self._edm_model(x, sigma, cond) # h
        if with_speech_est:
            return score, speech_est
        else:
            return score

    def print_count(self):
        num_params_score_and_cond = utils.count_parameters(
            self.condition_model
        ) + utils.count_parameters(self.score_model)# + utils.count_parameters(self.snrnet)
        print(f"UNIVERSE number of parameters: {num_params_score_and_cond}")
        self.condition_model.print_count(indent=2)
        self.score_model.print_count(indent=2)


    def aux_to_wav(self, y_aux):
        return y_aux

    def plot(self, x, outpath, wavname, vmin=0, vmax=1):
        T, F=x.shape
        # 转为 numpy
        x_np = x.detach().cpu().numpy()

        # 绘图
        plt.figure(figsize=(6, 3))
        im = plt.imshow(
            x_np.T,            # 注意转置，纵轴是 F
            origin='lower',    # 让低频在下方
            aspect='auto',     # 自适应比例
            cmap='bwr',        # 蓝-白-红色图
            interpolation='nearest',
            extent=[0, T, 0, F],
            vmin=vmin,
            vmax=vmax
        )

        plt.colorbar(im)#, label='Value (0-1)')
        # plt.xlabel('T')
        # plt.ylabel('F')
        # plt.title(wavname)
        plt.tight_layout()
        plt.savefig(outpath, dpi=300, bbox_inches='tight')

    def enhance(
        self,
        mix,
        fs=None,
        n_steps: Optional[int] = None,
        n_breaksteps: Optional[int] = None,
        target: Optional[torch.Tensor] = None,
        rng: Optional[torch.Generator] = None,
        use_aux_signal: Optional[bool] = False,
        keep_rms: Optional[bool] = False,
        ensemble: Optional[int] = None,
        ensemble_stat: Optional[str] = "median",
        T: Optional[float] = None,
        inference: Optional[bool] = False,
        postprocessing: Optional[bool] = False,
        warm_start: Optional[int] = None
    ) -> torch.Tensor:

        if fs is None:
            fs = self.fs
        if isinstance(fs, torch.Tensor):
            fs = int(fs[0].item()) if fs.ndim > 0 else int(fs.item())
        else:
            fs = int(fs)

        if n_steps is None:
            n_steps = self.diff_kwargs.n_steps

        if T is None and not inference:
            T = self.diff_kwargs.T

        if warm_start is None and not inference:
            warm_start = self.diff_kwargs.warm_start


        x_ndim = mix.ndim
        if x_ndim == 1:
            mix = mix[None, None, :]
        elif x_ndim == 2:
            mix = mix[:, None, :]
        elif x_ndim > 3:
            raise ValueError("The input should have at most 3 dimensions")

        mix_rms = mix.square().mean(dim=(-2, -1), keepdim=True).sqrt()

        if ensemble is not None:
            mix_shape = mix.shape
            mix = torch.stack([mix] * ensemble, dim=0)
            mix = mix.view((-1,) + mix_shape[1:])

        # pad to multiple of total downsampling to remove border effects
        mix_len = mix.shape[-1]
        mix, pad_left, pad_right = self.padinput(mix)
        if target is not None:
            target, *_ = self.padinput(target)

        (mix, target), *denorm_args = self.normalize_batch((mix, target))
        mix = self.transform(mix)
        if target is not None:
            self.transform(target)

        
        mix_cplx = self.condition_model.wav_to_spec(mix, fs)

        if self.inputoutput_magcompression:
            mix_cplx = self.spec_fwd(mix_cplx)
        z_origin = torch.randn(mix.shape, dtype=mix.dtype).to(mix.device)

        def score_wrapper(x, s, cond): # h
            score = self.score_model(x, s, cond) #h=h
            return score

        # discretize time
        time = torch.linspace(0, T, n_steps+1).type_as(mix_cplx)
        time = time.flip(dims=[0])
        time_prev = time[0] * torch.ones(mix_cplx.shape[0], device=mix_cplx.device)
        sigma_prev, sigma_T, sigma_bar_prev, alpha_prev, alpha_T, alpha_bar_prev = self._sigmas_alphas(time_prev)
        std_prev = self._std(time[0])

        # conditioning
        starttime = timecount.time()
        cond, aux_signal_cplx, h, mask_mag = self.condition_model(mix, fs)
        if self.inputoutput_magcompression:
            aux_signal_cplx = self.spec_back(aux_signal_cplx)
        endtime = timecount.time()
        condtime = endtime-starttime
        if use_aux_signal:
            # use the signal conditioner output
            x_cplx = aux_signal_cplx

        else:
            y = mix_cplx
            xt = mix_cplx
            # ####
            if warm_start == 0:

                z_cplx = torch.randn_like(torch.complex(aux_signal_cplx[:,0], aux_signal_cplx[:,1]), device=aux_signal_cplx.device)
                z_cplx = torch.stack([z_cplx.real, z_cplx.imag], 1)

                ################ original SB
                mean_, wx, x, wy, y  = self._mean(aux_signal_cplx, y, time_prev)
                std_ = self._std(time_prev)
                ################
                ################ 1dim or 257dim learnable wx,wy and sigma
                # mean_ = torch.nn.functional.sigmoid(self.learnable_weightx[None, None, None,:, None]) * aux_signal_cplx + torch.nn.functional.sigmoid(self.learnable_weighty[None, None, None,:, None]) * mix_cplx
                # std_ = torch.nn.functional.sigmoid(self.learnable_sigma)
                # print("mean,std", torch.mean(torch.nn.functional.sigmoid(self.learnable_weightx[None, None, None,:, None])), torch.mean(torch.nn.functional.sigmoid(self.learnable_weighty[None, None, None,:, None])), torch.mean(std_))
                ################
                ################ learn wx,wy and sigma from noisy and condout 1dim
                # B,_,_,_,T = y.shape
                # learnable_weightx_weighty_sigma_out = torch.nn.functional.sigmoid(self.learnable_weightx_weighty_sigma(torch.cat([y.reshape(B,-1,T).transpose(-2,-1), aux_signal_cplx.reshape(B,-1,T).transpose(-2,-1)], -1))).transpose(-2,-1) # B,F,T
                # learnable_weightx, learnable_weighty, std_ = torch.split(learnable_weightx_weighty_sigma_out, 1, -2)
                # learnable_weightx, learnable_weighty, std_ = learnable_weightx.squeeze(1), learnable_weighty.squeeze(1), std_.squeeze(1)
                # mean_ = torch.nn.functional.sigmoid(learnable_weightx[:, None, None, None, :,]) * aux_signal_cplx + torch.nn.functional.sigmoid(learnable_weighty[:, None, None, None, :,]) * mix_cplx
                ################
                ################ learn wx,wy and sigma from noisy and condout 257dim
                # B,_,_,Freq,T = y.shape
                # learnable_weightx_weighty_sigma_out = torch.nn.functional.sigmoid(self.learnable_weightx_weighty_sigma(torch.cat([y.reshape(B,-1,T).transpose(-2,-1), aux_signal_cplx.reshape(B,-1,T).transpose(-2,-1)], -1))).transpose(-2,-1) # B,F,T
                # learnable_weightx, learnable_weighty, std_ = torch.split(learnable_weightx_weighty_sigma_out, Freq, -2)
                # mean_ = torch.nn.functional.sigmoid(learnable_weightx[:, None, None, :, :,]) * aux_signal_cplx + torch.nn.functional.sigmoid(learnable_weighty[:, None, None, :, :,]) * mix_cplx
                ################
                ################ learn wx,wy from noisy and condout 257dim snrnet
                
                # B,_,_,Freq,T = y.shape
                # learnable_weightx_weighty_out = self.snrnet(aux_signal_cplx, y, z_cplx)
                # learnable_weightx, learnable_weighty, learnable_sigma = torch.split(learnable_weightx_weighty_out, Freq, -2) # learnable_sigma
                # mean_ = learnable_weightx[:, None, None, :, :,] * aux_signal_cplx + learnable_weighty[:, None, None, :, :,] * y

                

                ################ original SB
                xt =  mean_ + std_[:, None, None, None, None] * z_cplx
                # xt = torch.cat([aux_signal_cplx, y, std_[:, None, None, None, None] * z_cplx], 1) # 
                ################
                ################ 1dim or 257dim learnable wx,wy and sigma
                # xt = mean_ + std_[None, None, None,:, None] * z_cplx
                ################
                ################ learn wx,wy and sigma from noisy and condout 1dim
                # xt = mean_ + std_[:, None, None, None, :,] * z_cplx
                ################
                ################ learn wx,wy and sigma from noisy and condout 257dim
                # xt = mean_ + std_[:, None, None, :, :,] * z_cplx
                ################
                ################ learn wx,wy from noisy and condout 257dim snrnet
                # xt = mean_ + learnable_sigma[:, None, None, :, :,] * z_cplx
                # std_ =learnable_sigma
                
                # self.plot(learnable_weightx[0].transpose(1,0), "exp/sb/snrnaivenet2layers_noisycondoutmag_wxwysigma_nosnrloss_subpixelconv/test/fileid_55_wx.jpg", "wx", 0,1) #*torch.ones(z_cplx.shape[3], z_cplx.shape[4]).transpose(1,0)
                # print(torch.mean(learnable_weightx[0].transpose(1,0), 0))
                # self.plot(learnable_weighty[0].transpose(1,0), "exp/sb/snrnaivenet2layers_noisycondoutmag_wxwysigma_nosnrloss_subpixelconv/test/fileid_55_wy.jpg", "wy", 0,1)
                # print(torch.mean(learnable_weighty[0].transpose(1,0), 0))
                # self.plot(learnable_sigma[0].transpose(1,0), "exp/sb/snrnaivenet2layers_noisycondoutmag_wxwysigma_nosnrloss_subpixelconv/test/fileid_55_sigma.jpg", "sigma", 0,1)
                # print(torch.mean(learnable_sigma[0].transpose(1,0), 0))

                # aux_signal_mag = ((aux_signal_cplx[0,0,0].transpose(1,0))**2+(aux_signal_cplx[0,1,0].transpose(1,0))**2)**0.5
                # print(torch.mean(aux_signal_mag,0))
                # aux_signal_mag = 20 * torch.log10(aux_signal_mag + 1e-8)
                # self.plot(aux_signal_mag, "exp/sb/snrnaivenet2layers_noisycondoutmag_wxwysigma_nosnrloss_subpixelconv/test/fileid_55_xcond.jpg", "wy", -180, 30)

                # aux_signal_cplx = learnable_weightx[:, None, None, :, :,] * aux_signal_cplx
                # aux_signal_mag = ((aux_signal_cplx[0,0,0].transpose(1,0))**2+(aux_signal_cplx[0,1,0].transpose(1,0))**2)**0.5
                # print(torch.mean(aux_signal_mag,0))
                # aux_signal_mag = 20 * torch.log10(aux_signal_mag + 1e-8)
                # self.plot(aux_signal_mag, "exp/sb/snrnaivenet2layers_noisycondoutmag_wxwysigma_nosnrloss_subpixelconv/test/fileid_55_wxxcond.jpg", "wy", -180, 30)

                # y_mag = ((y[0,0,0].transpose(1,0))**2+(y[0,1,0].transpose(1,0))**2)**0.5
                # print(torch.mean(y_mag,0))
                # y_mag = 20 * torch.log10(y_mag + 1e-8)
                # self.plot(y_mag, "exp/sb/snrnaivenet2layers_noisycondoutmag_wxwysigma_nosnrloss_subpixelconv/test/fileid_55_y.jpg", "wy", -180, 30)

                # y = learnable_weighty[:, None, None, :, :,] * y
                # y_mag = ((y[0,0,0].transpose(1,0))**2+(y[0,1,0].transpose(1,0))**2)**0.5
                # print(torch.mean(y,0))
                # y_mag = 20 * torch.log10(y_mag + 1e-8)
                # self.plot(y_mag, "exp/sb/snrnaivenet2layers_noisycondoutmag_wxwysigma_nosnrloss_subpixelconv/test/fileid_55_wyy.jpg", "wy", -180, 30)

                # z_mag = ((z_cplx[0,0,0].transpose(1,0))**2+(z_cplx[0,1,0].transpose(1,0))**2)**0.5
                # print(torch.mean(z_mag,0))
                # z_mag = 20 * torch.log10(z_mag + 1e-8)
                # self.plot(z_mag, "exp/sb/snrnaivenet2layers_noisycondoutmag_wxwysigma_nosnrloss_subpixelconv/test/fileid_55_z.jpg", "wy", -180, 30)

                # z_cplx = learnable_sigma[:, None, None, :, :,] * z_cplx
                # z_mag = ((z_cplx[0,0,0].transpose(1,0))**2+(z_cplx[0,1,0].transpose(1,0))**2)**0.5
                # print(torch.mean(z_mag,0))
                # z_mag = 20 * torch.log10(z_mag + 1e-8)
                # self.plot(z_mag, "exp/sb/snrnaivenet2layers_noisycondoutmag_wxwysigma_nosnrloss_subpixelconv/test/fileid_55_sigmaz.jpg", "wy", -180, 30)

            ################ original SB
            # n_start = 1
            # for n in range(n_start, n_steps+1):
            #     time_now = time[n] * torch.ones(mix_cplx.shape[0], device=mix_cplx.device)
            #     sigma_t, sigma_T, sigma_bart, alpha_t, alpha_T, alpha_bart = self._sigmas_alphas(time_now)
            #     score = score_wrapper(xt, std_prev* torch.ones(mix_cplx.shape[0], device=mix_cplx.device), cond)
            #     # Calculate scaling for the first-order discretization from the paper
            #     weight_prev = alpha_t * sigma_t * sigma_bart / (alpha_prev * sigma_prev * sigma_bar_prev + torch.finfo(torch.float32).eps)
            #     weight_estimate = (
            #         alpha_t
            #         / (sigma_T**2 + torch.finfo(torch.float32).eps)
            #         * (sigma_bart**2 - sigma_bar_prev * sigma_t * sigma_bart / (sigma_prev + torch.finfo(torch.float32).eps))
            #     )
            #     weight_prior_mean = (
            #         alpha_t
            #         / (alpha_T * sigma_T**2 + torch.finfo(torch.float32).eps)
            #         * (sigma_t**2 - sigma_prev * sigma_t * sigma_bart / (sigma_bar_prev + torch.finfo(torch.float32).eps))
            #     )
            #     # View as [B, C, D, T]
            #     weight_prev = weight_prev[:, None, None, None, None]
            #     weight_estimate = weight_estimate[:, None, None, None, None]
            #     weight_prior_mean = weight_prior_mean[:, None, None, None, None]
            #     # Update state: weighted sum of previous state, current estimate and prior
            #     # if n == n_breaksteps:
            #     #     xt = weight_estimate * score
            #     #     break
            #     if n!= n_steps:
            #         xt = weight_prev * xt + weight_estimate * score + weight_prior_mean * y
            #     else:
            #         xt = weight_estimate * score
            #     alpha_prev = alpha_t
            #     sigma_prev = sigma_t
            #     sigma_bar_prev = sigma_bart
            #     std_prev = self._std(time_now)
            # x_cplx = xt

            # for n in range(n_start, n_steps+1):
            #     score = score_wrapper(xt, std_* torch.ones(mix_cplx.shape[0], device=mix_cplx.device), cond)
            #     time_now = time[n] * torch.ones(mix_cplx.shape[0], device=mix_cplx.device)
            #     mean_, wx, x, wy, y  = self._mean(score, y, time_now)
            #     std_ = self._std(time_now)
            #     xt =  mean_ + std_[:, None, None, None, None] * z_cplx
            # x_cplx = score

            ################ 1dim or 257dim learnable wx,wy and sigma
            # std_ = torch.nn.functional.sigmoid(self.learnable_sigma)
            ################
            ################ learn wx,wy and sigma from noisy and condout 1dim
            # B,_,_,_,T = y.shape
            # learnable_weightx_weighty_sigma_out = torch.nn.functional.sigmoid(self.learnable_weightx_weighty_sigma(torch.cat([y.reshape(B,-1,T).transpose(-2,-1), aux_signal_cplx.reshape(B,-1,T).transpose(-2,-1)], -1))).transpose(-2,-1) # B,F,T
            # _, _, std_ = torch.split(learnable_weightx_weighty_sigma_out, 1, -2)
            # std_ = std_.squeeze(1)
            ################
            ################ learn wx,wy and sigma from noisy and condout 257dim
            # B,_,_,Freq,T = y.shape
            # learnable_weightx_weighty_sigma_out = torch.nn.functional.sigmoid(self.learnable_weightx_weighty_sigma(torch.cat([y.reshape(B,-1,T).transpose(-2,-1), aux_signal_cplx.reshape(B,-1,T).transpose(-2,-1)], -1))).transpose(-2,-1) # B,F,T
            # _, _, std_ = torch.split(learnable_weightx_weighty_sigma_out, Freq, -2)
            # std_ = std_.squeeze(1)
            ################
            score = score_wrapper(aux_signal_cplx, None, cond) #, h
            # score = score_wrapper(xt, self.learnable_nc, cond)

            x_cplx = score  #score
            # print(torch.mean(std_[0].transpose(1,0), 0))
            # self.plot(((x_cplx[0,0,0]**2+x_cplx[0,1,0]**2)**0.5).transpose(1,0), "exp/sb/snrnaivenet2layers_noisycondoutmag_wxwysigma_nosnrloss_subpixelconv/testwxwy_step-00300000/fileid_55_scoreout_nosubpixel.jpg", "sigma")

            if postprocessing:
                # x = self.deliver_istft(x_cplx)
                # x = x.unsqueeze(1)
                # normfactor = x.abs().max()
                # x = x/normfactor
                # x_cplx = self.deliver_stft(x)
                x_wav_pp = self.condition_model.spec_to_wav(self.transform(x_cplx, inv=True), fs)
                _, x_cplx, _, _ = self.condition_model(x_wav_pp.unsqueeze(1), fs)
                # x_cplx[:,:,:,0]=0.0
            if self.signal_decoupling_layer:
                x_cplx = self.signal_decoupling_layer(aux_signal_cplx, x_cplx)

        # inverse transform
        x_cplx = self.transform(x_cplx, inv=True)

        x = self.condition_model.spec_to_wav(x_cplx, fs)
        # if postprocessing:
        #     x = x*normfactor

        # x = self.denormalize_batch(x, *denorm_args).squeeze(1)

        # remove the padding and restore signal scale
        x = self.clampoutput(x, pad_left, pad_right)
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
                raise NotImplementedError()
        wavtime = mix.shape[-1]/16000
        # 对齐长度
        x = x[..., :mix_len]
        return x #, wavtime, condtime, scoretime


    def enhance_stream(
        self,
        mix,
        n_steps: Optional[int] = None,
        n_breaksteps: Optional[int] = None,
        target: Optional[torch.Tensor] = None,
        rng: Optional[torch.Generator] = None,
        use_aux_signal: Optional[bool] = False,
        keep_rms: Optional[bool] = False,
        ensemble: Optional[int] = None,
        ensemble_stat: Optional[str] = "median",
        T: Optional[float] = None,
        inference: Optional[bool] = False,
        postprocessing: Optional[bool] = False,
        warm_start: Optional[int] = None
    ) -> torch.Tensor:

        if n_steps is None:
            n_steps = self.diff_kwargs.n_steps

        if T is None and not inference:
            T = self.diff_kwargs.T

        if warm_start is None and not inference:
            warm_start = self.diff_kwargs.warm_start


        x_ndim = mix.ndim
        if x_ndim == 1:
            mix = mix[None, None, :]
        elif x_ndim == 2:
            mix = mix[:, None, :]
        elif x_ndim > 3:
            raise ValueError("The input should have at most 3 dimensions")

        mix_rms = mix.square().mean(dim=(-2, -1), keepdim=True).sqrt()

        if ensemble is not None:
            mix_shape = mix.shape
            mix = torch.stack([mix] * ensemble, dim=0)
            mix = mix.view((-1,) + mix_shape[1:])

        # pad to multiple of total downsampling to remove border effects
        mix_len = mix.shape[-1]
        mix, pad_left, pad_right = self.padinput(mix)
        if target is not None:
            target, *_ = self.padinput(target)

        (mix, target), *denorm_args = self.normalize_batch((mix, target))
        mix = self.transform(mix)
        if target is not None:
            self.transform(target)

        
        mix_cplx = self.deliver_stft(mix)
        if target is not None:
            target_cplx = self.deliver_stft(target)
        if self.inputoutput_magcompression:
            mix_cplx = self.spec_fwd(mix_cplx)
        z_origin = torch.randn(mix.shape, dtype=mix.dtype).to(mix.device)
        z_cplx_origin = self.deliver_stft(z_origin)

        def score_wrapper(x, s, cond):
            score = self.score_model(x, s, cond)
            return score

        # discretize time
        time = torch.linspace(0, T, n_steps+1).type_as(mix_cplx)
        time = time.flip(dims=[0])
        time_prev = time[0] * torch.ones(mix_cplx.shape[0], device=mix_cplx.device)
        sigma_prev, sigma_T, sigma_bar_prev, alpha_prev, alpha_T, alpha_bar_prev = self._sigmas_alphas(time_prev)
        std_prev = self._std(time[0])

        # conditioning
        x_cplx_list = []
        h_gru_cond = None
        h_gru_score = None
        for i in tqdm(range(mix_cplx.shape[-1])):
            cond, aux_signal_cplx, h, mask_mag, h_gru_cond = self.condition_model.forward_stream(mix_cplx[...,i:i+1], h_gru_cond)         
            y = mix_cplx[...,i:i+1]
            B,_,_,Freq,T = y.shape
            _, learnable_weightx_weighty_out = self.snrnet(aux_signal_cplx, y)
            
            learnable_weightx, learnable_weighty = torch.split(learnable_weightx_weighty_out, Freq, -2) # learnable_sigma
            mean_ = learnable_weightx[:, None, None, :, :,] * aux_signal_cplx + learnable_weighty[:, None, None, :, :,] * y

            z_cplx = torch.randn_like(torch.complex(aux_signal_cplx[:,0], aux_signal_cplx[:,1]), device=aux_signal_cplx.device)
            z_cplx = torch.stack([z_cplx.real, z_cplx.imag], 1)

            xt = mean_# + learnable_sigma[:, None, None, :, :,] * z_cplx
            std_ = mean_

            # score, h_gru_score = score_wrapper(xt, std_, cond, h_gru_score)
            score, h_gru_score = self._edm_model.forward_stream(xt, std_, cond, h_gru_score)
            x_cplx_list.append(score)
        
        x_cplx = torch.cat(x_cplx_list, -1)
        
        def clear_prelu_conv_cache(model):
            for name, module in model.named_modules():
                if isinstance(module, PReLU_Conv):
                    module.cache = None
        clear_prelu_conv_cache(self.condition_model)
        clear_prelu_conv_cache(self._edm_model)
       
        # inverse transform
        x_cplx = self.transform(x_cplx, inv=True)

        x = self.deliver_istft(x_cplx)

        # remove the padding and restore signal scale
        x = self.clampoutput(x, pad_left, pad_right)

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
                raise NotImplementedError()
        wavtime = mix.shape[-1]/16000
        return x#, wavtime, condtime, scoretime

    def forward(self, xt, sigma, cond):
        return self.score_model(xt, sigma, cond)

    def _sigmas_alphas(self, t):
        alpha_t = torch.ones_like(t)
        alpha_T = torch.ones_like(t)
        sigma_t = torch.sqrt((self.c*(self.k**(2*t)-1.0)) \
            / (2*torch.log(torch.tensor(self.k))))                              # Table 1
        sigma_T = torch.sqrt((self.c*(self.k**(2*1.0)-1.0)) \
            / (2*torch.log(torch.tensor(self.k))))                              # Table 1   
        
        alpha_bart = alpha_t / (alpha_T + torch.finfo(torch.float32).eps)                             # below Eq. (9)
        sigma_bart = torch.sqrt(sigma_T**2 - sigma_t**2 + torch.finfo(torch.float32).eps)             # below Eq. (9)

        return sigma_t, sigma_T, sigma_bart, alpha_t, alpha_T, alpha_bart

    def _mean(self, x0, y, t):
        sigma_t, sigma_T, sigma_bart, alpha_t, alpha_T, alpha_bart = self._sigmas_alphas(t)

        w_xt = alpha_t * sigma_bart**2 / (sigma_T**2 + torch.finfo(torch.float32).eps)                # below Eq. (11)
        w_yt = alpha_bart * sigma_t**2 / (sigma_T**2 + torch.finfo(torch.float32).eps)                # below Eq. (11)
        mu = w_xt[:, None, None, None, None] * x0 + w_yt[:, None, None, None, None] * y     # Eq. (11)
        return mu, w_xt, x0, w_yt, y

    def _std(self, t):
        sigma_t, sigma_T, sigma_bart, alpha_t, alpha_T, alpha_bart = self._sigmas_alphas(t)

        sigma_xt = (alpha_t * sigma_bart * sigma_t) / (sigma_T + torch.finfo(torch.float32).eps) 
        return sigma_xt

    def on_train_epoch_start(self):
        pass

    def adapt_time_sampling(self, x):
        with torch.no_grad():
            if not hasattr(self, "pr_cum"):
                # default to time uniform in first epoch
                time = x.new_zeros(x.shape[0]).uniform_()
            else:
                pr_cum = torch.broadcast_to(
                    self.pr_cum, (x.shape[0], self.pr_cum.shape[0])
                )
                time = x.new_zeros(x.shape[0])
                dice_roll = x.new_zeros(x.shape[0]).uniform_()
                for i in range(self.val_score_values.shape[0]):
                    ts, te = self.val_score_bins[i], self.val_score_bins[i + 1]
                    cand = x.new_zeros(x.shape[0]).uniform_() * (te - ts) + ts
                    time = torch.where(
                        torch.logical_and(
                            dice_roll >= pr_cum[:, i], dice_roll < pr_cum[:, i + 1]
                        ),
                        cand,
                        time,
                    )
        return time

    def sample_sigma(
        self, x, time_sampling="time_uniform", t_min=0.0, t_max=1.0, rng=None
    ):
        # sample the variance
        u = torch.rand(x.shape[0], generator=rng, dtype=x.dtype, device=x.device)
        time = (t_max - t_min) * u + t_min
        s_min = self.diff_kwargs.sigma_min
        s_max = self.diff_kwargs.sigma_max
        if time_sampling == "time_uniform":
            # geometric variance schedule
            # sigma = self.get_std_dev(time)
            sigma = time
        elif time_sampling == "sigma_linear":
            sigma = (s_max - s_min) * time + s_min
        elif time_sampling == "diffsym":
            # differential symmetric sampling
            # explanation:
            # 1) sample sigma uniformly
            # 2) apply a tranformation to time that has the same
            #    derivative as the standard deviation progression,
            #    but symmetric with respect to time
            # 3) then, apply the geometric progression
            sigma = (s_max - s_min) * time + s_min
            sigma = s_max + s_min - sigma
            num = torch.log10((s_max + s_min - sigma) / s_min)
            denom = math.log10(s_max / s_min)
            time = 1.0 - num / denom
            sigma = self.get_std_dev(time)
        elif time_sampling == "adaptive":
            time = self.adapt_time_sampling(x)
            sigma = self.get_std_dev(time)
        elif time_sampling == "time_discrete":
            n_steps = self.diff_kwargs.get("n_steps", 32)
            steps = torch.linspace(0.0, 1.0, n_steps).to(x.device)
            idx = abs(steps[:, None] - time[None, :]).min(dim=0).indices
            time = steps[idx]
            sigma = self.get_std_dev(time)
        elif time_sampling.startswith("time_normal"):
            try:
                alpha = torch.tensor(float(time_sampling.split("_")[2]))
            except (IndexError, ValueError):
                alpha = torch.tensor(
                    0.95
                )  # we want to use 100 * alpha % of the distribution

            time = utils.random.center_truncated_normal(
                area=alpha,
                min=t_min,
                max=t_max,
                size=x.shape[0],
                generator=rng,
                device=x.device,
            )
            sigma = self.get_std_dev(time)
        elif time_sampling == "fixed":
            time = torch.ones(x.shape[0], device=x.device, dtype=x.dtype) * 0.3
            # sigma = self.get_std_dev(time)
            sigma = time
        elif time_sampling.startswith("discrete"):
            # options = [0.25, 0.5, 0.75, 1.0]
            options = [0.15, 0.3]
            if time_sampling == "discrete_batchsamevalue":
                value = options[torch.randint(0, 2, (1,)).item()] #4 
                time = torch.ones(x.shape[0], device=x.device, dtype=x.dtype) * value
            elif time_sampling == "discrete_batchdiffvalue":
                time = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
                # time[:x.shape[0]//4] = time[:x.shape[0]//4]*options[0]
                # time[x.shape[0]//4:x.shape[0]//2] = time[x.shape[0]//4:x.shape[0]//2]*options[1]
                # time[x.shape[0]//2:x.shape[0]//4+x.shape[0]//2] = time[x.shape[0]//2:x.shape[0]//4+x.shape[0]//2]*options[2]
                # time[x.shape[0]//4+x.shape[0]//2:] = time[x.shape[0]//4+x.shape[0]//2:]*options[3]
                time[:x.shape[0]//2] = time[:x.shape[0]//2]*options[0]
                time[x.shape[0]//2:] = time[x.shape[0]//2:]*options[1]
                time = time[torch.randperm(time.shape[0])]
                # sigma = self.get_std_dev(time)
            sigma = time
        else:
            raise NotImplementedError()
        return sigma, time

    def compute_losses(
        self,
        mix,
        target,
        fs,
        train=True,
        time_sampling="time_uniform",
        t_min=0.0,
        t_max=1.0,
        rng=None,
    ):
        mix, pad_left, pad_right = self.padinput(mix)
        target, *_ = self.padinput(target)

        mix_cplx = self.condition_model.wav_to_spec(mix, fs)
        # target_cplx = self.deliver_stft(tgt_trans)
        target_cond_cplx = self.condition_model.wav_to_spec(target, fs)

        # if self.inputoutput_magcompression:
        #     mix_cplx = self.spec_fwd(mix_cplx)

        # if self.with_noise_target:
        #     noise = mix - target
        #     target_aux = torch.cat((target, noise), dim=1)
        #     target_aux_trans = torch.cat((tgt_trans, self.transform(noise)), dim=1)
        # else:
        #     target_aux = target
        #     target_aux_trans = tgt_trans

        _, time = self.sample_sigma(mix, time_sampling, t_min, t_max, rng=rng)

        # run computations
        cond, y_cond_cplx, _, mask_mag = self.condition_model(mix, fs)

        if self.detach_cond:
            cond = [c.detach() for c in cond]

        # z_cplx = torch.randn_like(torch.complex(y_cond_cplx[:,0], y_cond_cplx[:,1]), device=y_cond_cplx.device)
        # z_cplx = torch.stack([z_cplx.real, z_cplx.imag], 1)

        # B,_,_,Freq,T = mix_cplx.shape
        # _, learnable_weightx_weighty_out = self.snrnet(y_cond_cplx, mix_cplx, z_cplx)
        # learnable_weightx, learnable_weighty, learnable_sigma = torch.split(learnable_weightx_weighty_out, Freq, -2) # learnable_sigma
        # mean_ = learnable_weightx[:, None, None, :, :,] * y_cond_cplx + learnable_weighty[:, None, None, :, :,] * mix_cplx

        

        # xt = mean_ + learnable_sigma[:, None, None, :, :,] * z_cplx
        # std_ = learnable_sigma#learnable_sigma
        # score_y_cond_cplx = self.score_model(xt, std_, cond)
        # y_cond_score_cplx = score_y_cond_cplx
        
        # y_cond_score = self.deliver_istft(y_cond_score_cplx)
        # y_cond_score = self.clampoutput(y_cond_score, pad_left, pad_right)
        # y_cond_score = y_cond_score.unsqueeze(1)

        pred_spec = torch.complex(y_cond_cplx[:, 0].squeeze(1), y_cond_cplx[:, 1].squeeze(1)).to(mix.device)

        tgt_spec = torch.complex(target_cond_cplx[:, 0].squeeze(1), target_cond_cplx[:, 1].squeeze(1)).to(mix.device)

        # compute losses
        loss_braun_condout = self.loss_braun(pred_spec, tgt_spec)
        # loss_braun_condout = self.loss_braun(torch.complex(y_cond_cplx[:,0].squeeze(1),y_cond_cplx[:,1].squeeze(1)).to(mix.device), torch.complex(target_cplx[:,0].squeeze(1),target_cplx[:,1].squeeze(1)).to(mix.device))
        # loss_braun_condscoreout = self.loss_braun(torch.complex(y_cond_score_cplx[:,0].squeeze(1),y_cond_score_cplx[:,1].squeeze(1)).to(mix.device), torch.complex(target_cplx[:,0].squeeze(1),target_cplx[:,1].squeeze(1)).to(mix.device))
        # loss_timel1_condscoreout = torch.nn.functional.l1_loss(y_cond_score, target)

        if train:
            if self.losses_kwargs.weights.latent > 0.0 and h_est is not None:
                mel_target = self.compute_mel_spec(target_aux, fs)
                mel_target = mel_target / torch.linalg.norm(
                    mel_target, dim=(-2, -1), keepdim=True
                ).clamp(min=1e-5)
                l_latent = self.loss_latent(h_est, mel_target)
            else:
                l_latent = l_score.new_zeros(1)

            if self.losses_kwargs.weights.signal > 0.0:
                l_signal = self.loss_signal(y_est, target_aux_trans)
            else:
                l_signal = l_score.new_zeros(1)

            loss = self.losses_kwargs.weights.score * l_score
            if torch.isnan(l_score):
                log.warn("Score loss is nan...")
                breakpoint()

            if not torch.isnan(l_signal):
                loss = loss + self.losses_kwargs.weights.signal * l_signal
            else:
                log.warn("Signal loss is nan, skip for total loss")

            if not torch.isnan(l_latent):
                loss = loss + self.losses_kwargs.weights.latent * l_latent
            else:
                log.warn("Latent loss is nan, skip for total loss")

            return loss, l_score, l_signal, l_latent
        else:
            return loss_braun_condout#, loss_braun_condscoreout, loss_timel1_condscoreout

    def training_step(self, batch, batch_idx):
        batch = batch[:4]
        mix, target, target_snr, fs = batch

        if isinstance(fs, torch.Tensor):
            fs = int(fs[0].item()) if fs.ndim > 0 else int(fs.item())
        else:
            fs = int(fs)

        if getattr(self.train_kwargs, "dynamic_mixing", False):
            noise = mix - target
            perm = torch.randperm(noise.shape[0])
            mix = target + noise[perm, ...]

        (mix, target), *stats = self.normalize_batch(
            (mix, target), norm=self.normalization_norm
        )

        loss, l_score, l_signal, l_latent = self.compute_losses(
            mix, target, fs, train=True, time_sampling=self.train_kwargs.time_sampling
        )

        # every 10 steps, we log stuff
        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            logger=True,
            sync_dist=False,
            batch_size=mix.shape[0],
        )
        kwargs = dict(
            batch_size=mix.shape[0],
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
            sync_dist=False,
        )
        self.log("train/score", l_score, **kwargs)
        self.log("train/signal", l_signal, **kwargs)
        self.log("train/latent", l_latent, **kwargs)

        self.do_lr_warmup()

        return loss

    def on_train_epoch_end(self):
        pass

    def on_validation_epoch_start(self):
        self.n_batches_est_done = 0

        # save some samples to tensorboard
        self.n_tb_samples_saved = 0
        self.num_tb_samples = self.val_kwargs.get("num_tb_samples", 0)
        if not hasattr(self, "first_val_done"):
            self.first_val_done = False
        else:
            self.first_val_done = True

        # de-randomize the validation step
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(682479040)

    def validation_step(self, batch, batch_idx, dataset_i=0):
        batch = batch[:4]
        mix, target, target_snr, fs = batch

        if isinstance(fs, torch.Tensor):
            fs = int(fs[0].item()) if fs.ndim > 0 else int(fs.item())
        else:
            fs = int(fs)

        batch_scaled, *stats = self.normalize_batch((mix, target), norm=self.normalization_norm)
        mix, target = batch_scaled
        batch_size = mix.shape[0]

        loss_braun_condout = self.compute_losses(
            mix,
            target,
            fs,
            train=False
        )

        self.log(
            "val/loss_braun_condout",
            loss_braun_condout,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )

        # validation separation losses
        if (
            self.trainer.testing
            or self.n_batches_est_done < self.val_kwargs.max_enh_batches
        ):
            mix, target, target_snr, fs = batch

            if isinstance(fs, torch.Tensor):
                fs = int(fs[0].item()) if fs.ndim > 0 else int(fs.item())
            else:
                fs = int(fs)

            self.n_batches_est_done += 1
            est = self.enhance(mix, fs=fs, rng=self.rng)
            est = est.unsqueeze(1)

            # Save some samples to tensorboard (only in the main process)
            if self.n_tb_samples_saved < self.num_tb_samples:
                num_save = min(
                    self.num_tb_samples - self.n_tb_samples_saved, batch_size
                )
                for idx in range(num_save):
                    sample_id = f"{self.global_rank}_{self.n_tb_samples_saved}"

                    mix_ = mix[idx] * 0.95 / torch.max(torch.abs(mix[idx]))
                    mix_loud = torchaudio.functional.loudness(mix[idx], fs)

                    if not self.first_val_done:
                        self.logger.experiment.add_audio(
                            f"mix/{sample_id}",
                            mix_.cpu(),
                            global_step=self.global_step,
                            sample_rate=fs,
                        )

                        tgt_loud = torchaudio.functional.loudness(target[idx], fs)
                        tgt_gain = 10 ** ((mix_loud - tgt_loud) / 20)
                        self.logger.experiment.add_audio(
                            f"target/{sample_id}",
                            (target[idx] * tgt_gain).cpu(),
                            global_step=self.global_step,
                            sample_rate=fs,
                        )

                    est_loud = torchaudio.functional.loudness(est[idx], fs)
                    est_gain = 10 ** ((mix_loud - est_loud) / 20)
                    self.logger.experiment.add_audio(
                        f"enh/{sample_id}",
                        (est[idx] * est_gain).cpu(),
                        global_step=self.global_step,
                        sample_rate=fs,
                    )

                    self.n_tb_samples_saved += 1
                    if self.n_tb_samples_saved >= self.num_tb_samples:
                        break

            for name, loss in self.enh_losses.items():
                # val_metric = loss(est, target)
                min_len = min(est.shape[-1], target.shape[-1])
                est = est[..., :min_len]
                target = target[..., :min_len]

                val_metric = loss(est, target)

                if not isinstance(val_metric, dict):
                    val_metric = {"": val_metric}

                for sub_name, loss_val in val_metric.items():
                    self.log(
                        name + sub_name,
                        loss_val.to(mix.device),
                        on_epoch=True,
                        sync_dist=True,
                        batch_size=batch_size,
                    )

    def on_validation_epoch_end(self):
        pass

    def on_test_epoch_start(self):
        self.on_validation_epoch_start()

    def test_step(self, batch, batch_idx, dataset_i=None):
        return self.validation_step(batch, batch_idx, dataset_i=dataset_i)

    def test_epoch_end(self, outputs):
        """
        Called at the end of validation to aggregate outputs.
        :param outputs: list of individual outputs of each validation step.
        """
        self.validation_epoch_end(outputs)

    def configure_optimizers(self):
        opt_kwargs = OmegaConf.to_container(self.opt_kwargs, resolve=True)

        # the warm-up parameter is handled separately
        self.lr_warmup = opt_kwargs.pop("lr_warmup", None)
        self.lr_original = self.opt_kwargs.lr

        # We can have a list of keywords to exclude from weight decay
        weight_decay = opt_kwargs.pop("weight_decay", 0.0)
        wd_exclude_list = opt_kwargs.pop("weight_decay_exclude", [])

        def pick_excluded(name):
            return any([kw in name for kw in wd_exclude_list])

        excluded = [
            p
            for (name, p) in self.named_parameters()
            if pick_excluded(name) and p.requires_grad
        ]
        others = [
            p
            for (name, p) in self.named_parameters()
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

        # this will be called in on_after_backward
        self.grad_clipper = instantiate(self.grad_clip_kwargs)

        if scheduler is None:
            return [optimizer]
        else:
            return {
                "optimizer": optimizer,
                "lr_scheduler": scheduler,
                "monitor": self.val_kwargs.main_loss,
            }

    def optimizer_step(self, *args, **kwargs):
        # Method overridden so that the EMA params are updated after each optimizer step
        super().optimizer_step(*args, **kwargs)
        if self.ema is not None:
            self.ema.update(self.model_parameters())

    def on_after_backward(self):
        if self.grad_clipper is not None:
            grad_norm, clipping_threshold = self.grad_clipper(self)
        else:
            # we still want to compute this for monitoring in tensorboard
            grad_norm = utils.grad_norm(self)
            clipped_norm = grad_norm

        # log every few iterations
        if self.trainer.global_step % 25 == 0:
            clipped_norm = min(grad_norm, clipping_threshold)

            # get the current learning reate
            opt = self.trainer.optimizers[0]
            current_lr = opt.state_dict()["param_groups"][0]["lr"]

            self.logger.log_metrics(
                {
                    "grad/norm": grad_norm,
                    "grad/clipped_norm": clipped_norm,
                    "grad/step_size": current_lr * clipped_norm,
                },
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
        res = super().train(
            mode
        )  # call the standard `train` method with the given mode

        if self.ema is None:
            return res

        if not self._error_loading_ema:
            if mode is False and not no_ema:
                # eval
                self.ema.store(self.model_parameters())  # store current params in EMA
                self.ema.copy_to(
                    self.model_parameters()
                )  # copy EMA parameters over current params for evaluation
            else:
                # train
                if self.ema.collected_params is not None:
                    self.ema.restore(
                        self.model_parameters()
                    )  # restore the EMA weights (if stored)
        return res

    def eval(self, no_ema=False):
        return self.train(False, no_ema=no_ema)

    def on_save_checkpoint(self, checkpoint):
        if self.ema is not None:
            checkpoint["ema"] = self.ema.state_dict()

    def to(self, *args, **kwargs):
        """Override PyTorch .to() to also transfer the EMA of the model weights"""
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

    def get_processed_z_guided_anisotropic(self, Z_input, IRM):
        Z_input_mag = (Z_input[:,0]**2 + Z_input[:,1]**2) ** 0.5
        Z_input_pha = torch.atan2(Z_input[:,1], Z_input[:,0])
        Z_output_mag = Z_input_mag * (1.0+IRM**0.3)#(1.0-IRM**1.3)
        Z_output_real = Z_output_mag * torch.cos(Z_input_pha)
        Z_output_imag = Z_output_mag * torch.sin(Z_input_pha)
        Z_output = torch.stack([Z_output_real, Z_output_imag], 1)
        return Z_output

    def spec_fwd(self, X, c=0.5):
        X_mag = (torch.clamp(X[:,0]**2 + X[:,1]**2, EPSILON)) ** 0.5
        X_mag = X_mag**c
        X_pha = torch.atan2(X[:,1]+EPSILON, X[:,0]+EPSILON)
        X_real = X_mag*torch.cos(X_pha)
        X_imag = X_mag*torch.sin(X_pha)
        X = torch.stack([X_real, X_imag], 1)
        return X

    def spec_back(self, X, c=0.5):
        X_mag = (torch.clamp(X[:,0]**2 + X[:,1]**2, EPSILON)) ** 0.5
        X_mag = X_mag**(1.0/c)
        X_pha = torch.atan2(X[:,1]+EPSILON, X[:,0]+EPSILON)
        X_real = X_mag*torch.cos(X_pha)
        X_imag = X_mag*torch.sin(X_pha)
        X = torch.stack([X_real, X_imag], 1)
        return X
