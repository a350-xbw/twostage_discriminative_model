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
# NoisyDataset module

A simple dataset for speech enhancement where the clean/noisy samples are
stored in two different folders.

Author: Robin Scheibler (@fakufaku)
"""
import logging
import math
import os
import random
from pathlib import Path
from typing import Optional, Union
import pandas as pd
import numpy as np
import yaml
from copy import deepcopy
import re
import ast
import soxr

import torch
import torchaudio
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

log = logging.getLogger(__name__)

import sys
sys.path.append('/beegfs/work_fast/data/shared/urgent2025_challenge/simulation')
from simulate_data_from_param import buildFFmpegCommand, mix_noise, wind_noise, add_reverberation, bandwidth_limitation, clipping, codec_compression, packet_loss, read_audio, process_one_sample
from rir_utils import estimate_early_rir

def get_speech_noise_rir_dict(simulation_config_path=None):
    with open(simulation_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    speech_dic = {}
    for scp in cfg["speech_scps"]:
        with open(scp, "r") as f:
            for line in f:
                uid, fs, audio_path = line.strip().split()
                assert uid not in speech_dic, (uid, fs)
                speech_dic[uid] = audio_path

    noise_dic = {}
    for scp in cfg["noise_scps"]:
        with open(scp, "r") as f:
            for line in f:
                uid, fs, audio_path = line.strip().split()
                assert uid not in noise_dic, (uid, fs)
                noise_dic[uid] = audio_path
    noise_dic = dict(noise_dic)

    wind_noise_dic = {}
    for scp in cfg["wind_noise_scps"]:
        with open(scp, "r") as f:
            for line in f:
                uid, fs, audio_path = line.strip().split()
                assert uid not in wind_noise_dic, (uid, fs)
                wind_noise_dic[uid] = audio_path
    wind_noise_dic = dict(wind_noise_dic)
    noise_dic.update(wind_noise_dic)

    rir_dic = None
    if cfg["rir_scps"] is not None:
        rir_dic = {}
        for scp in cfg["rir_scps"]:
            with open(scp, "r") as f:
                for line in f:
                    uid, fs, audio_path = line.strip().split()
                    assert uid not in rir_dic, (uid, fs)
                    rir_dic[uid] = audio_path
    rir_dic = dict(rir_dic)
    return speech_dic, noise_dic, wind_noise_dic, rir_dic

def get_meta(meta_path=None):
    meta = []
    with open(meta_path, "r") as f:
        headers = next(f).strip().split("\t")
        for line in f:
            meta.append(dict(zip(headers, line.strip().split("\t"))))
    return meta

class NoisyDataset(Dataset):
    """
    A simple dataset for speech enhancement where the clean/noisy samples are
    stored in two different folders.

    Parameters
    ----------
    audio_path : str or Path
        Path to the root folder containing the dataset
    audio_len : int or float
        Length of the audio samples in seconds. If the samples are shorter,
        they are repeated, if they are longer, they are truncated.
    fs : int
        Sampling frequency of the audio samples.
    split : str
        The sub-folder where the target split (e.g., test, val, etc.) is stored.
        If `None`, the root folder is used.
    noisy_folder : str
        The sub-folder where the noisy samples are stored.
    clean_folder : str
        The sub-folder where the clean samples are stored. If `None`, the clean
        samples are not available and they will be replaced by a single 0.
    """

    def __init__(
        self,
        audio_len: Union[int, float] = 4,
        fs: Optional[int] = 16000,
        matatsv: Optional[str] = "matatsv",
        simulation_config_path: Optional[str] = "simulation_config_path",
    ):
        self.info = get_meta(matatsv)
        self.speech_dic, self.noise_dic, self.wind_noise_dic, self.rir_dic = get_speech_noise_rir_dict(simulation_config_path)

        if audio_len is not None:
            self.audio_len = int(audio_len * fs)
        else:
            self.audio_len = None
        self.fs = fs
        log.info(
                f"{self.__class__}: path={matatsv} "
                f"{len(self.info)} noisy/clean pairs"
            )

    def __len__(self):
        return len(self.info)

    def __getitem__(self, idx):
        uid = self.info[idx]["id"]
        fs = int(self.info[idx]["fs"])
        snr = float(self.info[idx]["snr_dB"])
        force_1ch = True

        speech = self.speech_dic[self.info[idx]["speech_uid"]]
        speech = os.path.join("/beegfs/work_fast/data/shared/urgent2025_challenge/", speech)
        noise = self.noise_dic[self.info[idx]["noise_uid"]]
        noise = os.path.join("/beegfs/work_fast/data/shared/urgent2025_challenge/", noise)
        speech_sample = read_audio(speech, force_1ch=force_1ch, fs=fs)[0]
        noise_sample = read_audio(noise, force_1ch=force_1ch, fs=fs)[0]

        noisy_speech = deepcopy(speech_sample)

        # augmentation information, split by /
        augmentations = self.info[idx]["augmentation"].split("/")

        rir_uid = self.info[idx]["rir_uid"]
        if rir_uid != "none":
            rir = self.rir_dic[rir_uid]
            rir = os.path.join("/beegfs/work_fast/data/shared/urgent2025_challenge/", rir)
            rir_sample = read_audio(rir, force_1ch=force_1ch, fs=fs)[0]
            noisy_speech = add_reverberation(speech_sample, rir_sample)
            # make sure the clean speech is aligned with the input noisy speech
            early_rir_sample = estimate_early_rir(rir_sample, fs=fs)
            speech_sample = add_reverberation(speech_sample, early_rir_sample)
        else:
            noisy_speech = speech_sample

        rng = np.random.default_rng(int(uid.split("_")[-1]))

        # simulation with non-linear wind-noise mixing
        if self.info[idx]["noise_uid"].startswith("wind_noise"):
            nuid = self.info[idx]["noise_uid"]
            augmentation = [a for a in augmentations if a.startswith("wind_noise")]
            assert (
                len(augmentation) == 1
            ), f"Configuration for the wind-noise simulation is necessary: {augmentation} {nuid}"

            # threshold, ratio, attack, release, sc_gain, snr, clipping, clipping_threshold
            match = re.fullmatch(
                f"wind_noise\(threshold=(.*),ratio=(.*),attack=(.*),release=(.*),sc_gain=(.*),clipping=(.*),clipping_threshold=(.*)\)",
                augmentation[0],
            )
            (
                threshold_,
                ratio_,
                attack_,
                release_,
                sc_gain_,
                clipping_,
                clipping_threshold_,
            ) = match.groups()
            noisy_speech, noise_sample = wind_noise(
                noisy_speech,
                noise_sample,
                fs,
                uid,
                float(threshold_),
                float(ratio_),
                float(attack_),
                float(release_),
                float(sc_gain_),
                bool(clipping_),
                float(clipping_threshold_),
                float(snr),
                rng=rng,
            )
        # just an additive noise
        else:
            noisy_speech, noise_sample = mix_noise(
                noisy_speech, noise_sample, snr=snr, rng=rng
            )

        # apply an additional augmentation
        for augmentation in augmentations:
            if augmentation == "none" or augmentation == "":
                pass
            elif augmentation.startswith("wind_noise"):
                pass
            elif augmentation.startswith("bandwidth_limitation"):
                match = re.fullmatch(f"bandwidth_limitation-(.*)->(\d+)", augmentation)
                res_type, fs_new = match.groups()
                noisy_speech = bandwidth_limitation(
                    noisy_speech, fs=fs, fs_new=int(fs_new), res_type=res_type
                )
            elif augmentation.startswith("clipping"):
                match = re.fullmatch(f"clipping\(min=(.*),max=(.*)\)", augmentation)
                min_, max_ = map(float, match.groups())
                noisy_speech = clipping(noisy_speech, min_quantile=min_, max_quantile=max_)
            elif augmentation.startswith("codec"):
                # match = re.fullmatch(f"codec\(vbr_quality=(.*)\)", augmentation)
                # vbr_quality_ = match.groups()[0]
                # noisy_speech = codec_compression(noisy_speech, fs, float(vbr_quality_))
                match = re.fullmatch(
                    f"codec\(format=(.*),encoder=(.*),qscale=(.*)\)", augmentation
                )
                format, encoder, qscale = match.groups()
                noisy_speech = codec_compression(
                    noisy_speech, fs, format=format, encoder=encoder, qscale=int(qscale)
                )

            elif augmentation.startswith("packet_loss"):
                match = re.fullmatch(
                    f"packet_loss\(packet_loss_indices=(.*),packet_duration_ms=(.*)\)",
                    augmentation,
                )
                packet_loss_indices_, packet_duration_ms_ = match.groups()
                packet_loss_indices_ = ast.literal_eval(
                    packet_loss_indices_
                )  # convert string to list
                noisy_speech = packet_loss(
                    noisy_speech, fs, packet_loss_indices_, int(packet_duration_ms_)
                )
            else:
                raise NotImplementedError(augmentation)

        length = int(self.info[idx]["length"])
        assert noisy_speech.shape[-1] == length, (self.info[idx], noisy_speech.shape)

        # normalization
        scale = 0.9 / max(
            np.max(np.abs(noisy_speech)),
            np.max(np.abs(speech_sample)),
            np.max(np.abs(noise_sample)),
        )
        noisy_speech = noisy_speech * scale
        speech_sample = speech_sample * scale
        if fs != self.fs:
            noisy_speech = soxr.resample(noisy_speech[0], fs, self.fs)
            speech_sample = soxr.resample(speech_sample[0], fs, self.fs)
            noisy_speech = torch.from_numpy(noisy_speech).unsqueeze(0)
            speech_sample = torch.from_numpy(speech_sample).unsqueeze(0)
        else:
            noisy_speech = torch.from_numpy(noisy_speech)
            speech_sample = torch.from_numpy(speech_sample)
        if self.audio_len is not None:
            ori_len = noisy_speech.shape[-1]
            if ori_len < self.audio_len:
                rep = math.ceil(self.audio_len / ori_len)
                noisy_speech = torch.tile(noisy_speech, dims=(rep,))[..., : self.audio_len]
                speech_sample = torch.tile(speech_sample, dims=(rep,))[..., : self.audio_len]
            else:
                st_idx = random.randint(0, ori_len - self.audio_len)
                noisy_speech = noisy_speech[..., st_idx : st_idx + self.audio_len]
                speech_sample = speech_sample[..., st_idx : st_idx + self.audio_len]
        
        snr_dB = torch.tensor(np.array([0.0]), dtype=torch.float32)
        snr_xi = 10**(-(snr_dB-7.5)/5)/(1+10**(-(snr_dB-7.5)/5))
        return noisy_speech.float(), speech_sample.float(), snr_xi, uid
        

if __name__ == "__main__":
    from torch.utils.data import DataLoader
    dataset = NoisyDataset(audio_len=3.5,
                fs=16000,
                split="val",
                matatsv="meta_val.tsv",
                simulation_config_path="simulation_validation.yaml",
            )
    loader = DataLoader(
                dataset,
                batch_size=8,
                num_workers=1,
                drop_last=True,
                shuffle=False,
                pin_memory=True,
            )
    for i, data in enumerate(loader):
        torchaudio.save("1n.flac", data[0][:,0], 16000)
        torchaudio.save("1c.flac", data[1][:,0], 16000)
        print(xxx.shape)

