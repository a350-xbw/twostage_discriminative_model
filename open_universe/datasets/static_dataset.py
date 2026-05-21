# =========================
# FILE: datasets/noisy_dataset_from_meta_tsv.py
# =========================
# Folder-pairing (noisy/clean) + meta lookup (fs, snr_dB)
# returns (mix, target, target_snr, fs)
#
import logging
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union


import torch
import torchaudio

import soundfile as sf

from hydra.utils import to_absolute_path
from torch.utils.data import Dataset

log = logging.getLogger(__name__)


def _read_tsv_meta(meta_tsv: Union[str, Path], strict_cols: bool = True) -> List[Dict[str, str]]:
    """
    读取 meta.tsv，返回每一行的 dict

    strict_cols=True：
        - 每一行列数必须和 header 一致，否则报错
    strict_cols=False：
        - 少列补空，多列截断
    """
    meta_tsv = Path(to_absolute_path(str(meta_tsv)))
    rows: List[Dict[str, str]] = []
    with meta_tsv.open("r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n")
        headers = header.split("\t")
        for ln, line in enumerate(f, start=2):
            line = line.rstrip("\n")
            vals = line.split("\t")

            # 严格模式：列数不一致直接报错（防止 text 里有 TAB）
            if strict_cols and len(vals) != len(headers):
                raise RuntimeError(
                    f"[meta.tsv] column mismatch at line {ln}: got {len(vals)} expect {len(headers)}. "
                    f"Tip: check if 'text' contains TAB. meta_tsv={meta_tsv}"
                )

            # 非严格模式：自动修正列数
            if len(vals) < len(headers):
                vals = vals + [""] * (len(headers) - len(vals))
            elif len(vals) > len(headers):
                vals = vals[: len(headers)]

            rows.append(dict(zip(headers, vals)))
    return rows


def _norm_two_parts(p: str) -> str:
    """
    统一路径为最后两段：xxx/yyy.flac
    用于 meta lookup 对齐
    """
    pp = Path(p)
    parts = pp.parts
    if len(parts) >= 2:
        return f"{parts[-2]}/{parts[-1]}"
    return pp.name


class NoisyDatasetFromMetaTSV(Dataset):
    """
    数据集核心逻辑：

    1）文件配对（真正决定数据对齐）：
        noisy_dir / clean_dir 按“文件名相同”做 pairing

    2）meta.tsv 只用于：
        - 查 fs（采样率）
        - 查 snr_dB

    3）返回：
        (mix, target, target_snr, fs)

    4）额外：
        - fs_list 在 init 阶段构建，用于 same-fs sampler（不加载音频）
    """

    def __init__(
        self,
        root_dir: Union[str, Path],
        meta_tsv: Union[str, Path],
        *,
        split: str = "train",
        audio_len_sec: Optional[float] = 2.0,   # 固定裁剪长度（秒）
        require_clean: bool = True,            # 是否必须存在 clean
        verify_sr: bool = True,                # 是否检查 sr 一致
        mono_mixdown: bool = False,            # 多通道是否转单通道
        fs_target: Optional[int] = None,       # 是否强制重采样
        strict_meta_cols: bool = False,
        noisy_folder: str = "noisy",
        clean_folder: str = "clean",
    ):
        super().__init__()

        # -------------------------
        # 基础配置
        # -------------------------
        self.root_dir = Path(to_absolute_path(str(root_dir)))
        self.split = str(split)

        self.audio_len_sec = float(audio_len_sec) if audio_len_sec is not None else None
        self.require_clean = bool(require_clean)
        self.verify_sr = bool(verify_sr)
        self.mono_mixdown = bool(mono_mixdown)
        self.fs_target = int(fs_target) if fs_target is not None else None

        # -------------------------
        # 1) 构建 meta 索引
        # -------------------------
        rows = _read_tsv_meta(meta_tsv, strict_cols=strict_meta_cols)

        # 两种索引方式：
        # 1）按 noisy/xxx.flac
        # 2）按 id（文件名 stem）
        self.rel2fs: Dict[str, int] = {}
        self.rel2snr: Dict[str, float] = {}
        self.id2fs: Dict[str, int] = {}
        self.id2snr: Dict[str, float] = {}

        miss_meta = 0

        for r in rows:
            fs_str = r.get("fs", "")
            snr_str = r.get("snr_dB", "")
            rid = r.get("id", "")
            np = r.get("noisy_path", "")

            # 解析 fs
            try:
                fs_val = int(float(fs_str)) if fs_str != "" else None
            except Exception:
                fs_val = None

            # 解析 snr
            try:
                snr_val = float(snr_str) if snr_str != "" else float("nan")
            except Exception:
                snr_val = float("nan")

            # fs 解析失败则跳过该 meta 行
            if fs_val is None:
                miss_meta += 1
                continue

            # 按 id 建索引
            if rid:
                self.id2fs[rid] = fs_val
                self.id2snr[rid] = snr_val

            # 按 noisy_path 建索引（归一化路径）
            if np:
                rel = _norm_two_parts(np)  # -> noisy/xxx.flac
                self.rel2fs[rel] = fs_val
                self.rel2snr[rel] = snr_val

        # -------------------------
        # 2) 文件夹 pairing
        # -------------------------
        base = self.root_dir / self.split
        noisy_dir = base / noisy_folder
        clean_dir = base / clean_folder

        if not noisy_dir.exists():
            raise FileNotFoundError(f"noisy_dir not found: {noisy_dir}")

        if not clean_dir.exists():
            if self.require_clean:
                raise FileNotFoundError(f"clean_dir not found: {clean_dir}")
            clean_dir = None

        # 所有 noisy 文件
        noisy_files = sorted([fn for fn in os.listdir(noisy_dir) if (noisy_dir / fn).is_file()])

        # 如果有 clean，则取交集
        if clean_dir is not None:
            clean_set = {fn for fn in os.listdir(clean_dir) if (clean_dir / fn).is_file()}
            file_list = sorted(list(set(noisy_files) & clean_set))
        else:
            file_list = noisy_files

        if len(file_list) == 0:
            raise RuntimeError(f"No pairs found under noisy='{noisy_dir}' clean='{clean_dir}'")

        # pairs: 存每条样本的信息
        pairs: List[Tuple[Path, Optional[Path], str, Optional[int], float]] = []
        fs_list: List[int] = []

        miss_lookup = 0

        for fn in file_list:
            np = noisy_dir / fn
            cp = (clean_dir / fn) if clean_dir is not None else None
            key = Path(fn).stem

            # 优先按 noisy/xxx 查 meta
            rel = f"{noisy_folder}/{fn}"
            fs_meta = self.rel2fs.get(rel, None)
            snr_meta = self.rel2snr.get(rel, float("nan"))

            # fallback 到 id
            if fs_meta is None:
                fs_meta = self.id2fs.get(key, None)
                snr_meta = self.id2snr.get(key, snr_meta)

            # 构建 fs_list（给 sampler 用，不加载音频）
            if fs_meta is None:
                miss_lookup += 1
                fs_list.append(0)  # 没查到 meta，放入 0 bucket
            else:
                fs_list.append(int(self.fs_target) if self.fs_target is not None else int(fs_meta))

            pairs.append((np, cp, key, fs_meta, snr_meta))

        self.pairs = pairs
        self.fs_list = fs_list  # 用于 same-fs sampler

        # -------------------------
        # 打印 fs 分布（非常关键）
        # -------------------------
        dist: Dict[int, int] = {}
        for fs in self.fs_list:
            dist[fs] = dist.get(fs, 0) + 1

        log.info(
            f"[{self.__class__.__name__}:{self.split}] pairs={len(self.pairs)} "
            f"| fs_dist={dist} | fs_target={self.fs_target} "
            f"| meta_rows_miss_fs={miss_meta} | miss_meta_lookup={miss_lookup} "
            f"| base={base} | meta={to_absolute_path(str(meta_tsv))}"
        )

    def __len__(self) -> int:
        return len(self.pairs)
    
    def _load_audio(self, path: Union[str, Path]) -> Tuple[torch.Tensor, int]:
        """
        用 soundfile 读取音频，避免新版 torchaudio 走 torchcodec/ffmpeg。
        
        返回:
            wav: [C, T] float32
            sr: int
        """
        wav_np, sr = sf.read(str(path), always_2d=True, dtype="float32")
        # soundfile: [T, C] -> torch: [C, T]
        wav = torch.from_numpy(wav_np).transpose(0, 1).contiguous()
        return wav, int(sr)

    def _maybe_mixdown(self, wav: torch.Tensor) -> torch.Tensor:
        """多通道 -> 单通道"""
        if self.mono_mixdown and wav.ndim == 2 and wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        return wav

    def _maybe_resample(self, wav: torch.Tensor, sr: int) -> Tuple[torch.Tensor, int]:
        """如果设置 fs_target，则统一重采样"""
        if self.fs_target is not None and sr != self.fs_target:
            wav = torchaudio.functional.resample(wav, sr, self.fs_target)
            sr = self.fs_target
        return wav, sr

    def _crop_or_repeat_pair(
        self,
        mix: torch.Tensor,
        target: Optional[torch.Tensor],
        target_len: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        保证长度一致：
        - 太短：repeat
        - 太长：随机 crop
        """
        ori_len = mix.shape[-1]

        if ori_len == target_len:
            return mix, target

        # 太短 -> repeat
        if ori_len < target_len:
            rep = math.ceil(target_len / ori_len)
            mix = torch.tile(mix, dims=(1, rep))[..., :target_len]
            if target is not None:
                target = torch.tile(target, dims=(1, rep))[..., :target_len]
            return mix, target

        # 太长 -> 随机裁剪
        st = random.randint(0, ori_len - target_len)
        mix = mix[..., st : st + target_len]
        if target is not None:
            target = target[..., st : st + target_len]
        return mix, target

    def __getitem__(self, idx: int):
        """
        返回：
            mix, target, target_snr, fs_out
        """
        noisy_path, clean_path, key, fs_meta, snr_db = self.pairs[idx]

        # -------------------------
        # 读取 noisy
        # -------------------------
        # mix, sr_n = torchaudio.load(str(noisy_path))
        mix, sr_n = self._load_audio(noisy_path)
        mix = self._maybe_mixdown(mix)
        mix, sr_n = self._maybe_resample(mix, sr_n)

        # -------------------------
        # 读取 clean
        # -------------------------
        target = None
        sr_c = sr_n

        if clean_path is not None and clean_path.exists():
            # target, sr_c0 = torchaudio.load(str(clean_path))
            target, sr_c0 = self._load_audio(clean_path)
            target = self._maybe_mixdown(target)
            target, sr_c = self._maybe_resample(target, sr_c0)
        else:
            if self.require_clean:
                raise FileNotFoundError(f"clean not found for key={key}: {clean_path}")
            target = None

        # -------------------------
        # 决定输出 fs
        # 优先级：fs_target > meta > 实际加载 sr
        # -------------------------
        if self.fs_target is not None:
            fs_out = int(self.fs_target)
        elif fs_meta is not None:
            fs_out = int(fs_meta)
        else:
            fs_out = int(sr_n)

        # -------------------------
        # sr 一致性检查
        # -------------------------
        if self.verify_sr:
            if int(sr_n) != int(sr_c):
                raise RuntimeError(f"sr mismatch mix={sr_n} target={sr_c} key={key}")

            if self.fs_target is None and fs_meta is not None and int(sr_n) != int(fs_meta):
                raise RuntimeError(f"meta sr mismatch: loaded_sr={sr_n} meta_fs={fs_meta} key={key}")

        # -------------------------
        # 固定长度裁剪 / repeat
        # -------------------------
        if self.audio_len_sec is not None:
            target_len = int(round(self.audio_len_sec * fs_out))
            mix, target = self._crop_or_repeat_pair(mix, target, target_len)

        # 如果没有 clean，用 0 填充
        if target is None:
            target = mix.new_zeros(mix.shape)

        # -------------------------
        # 构建 snr tensor
        # NaN -> 0
        # -------------------------
        if snr_db != snr_db:  # NaN check
            target_snr = torch.tensor([0.0], dtype=torch.float32)
        else:
            target_snr = torch.tensor([float(snr_db)], dtype=torch.float32)

        return mix, target, target_snr, fs_out