# open_universe/datasets/noisy_dataset_meta.py
import os
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from collections import Counter

import torch
import torchaudio
from torch.utils.data import Dataset, get_worker_info


# =========================
# Print gate: rank0 + worker0 only
# =========================
def _is_rank0() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def _is_worker0() -> bool:
    wi = get_worker_info()
    return (wi is None) or (wi.id == 0)


def _can_print() -> bool:
    return _is_rank0() and _is_worker0()


# =========================
# Read TSV: header -> dict
# =========================
def get_meta(meta_path: Union[str, Path]):
    meta = []
    with open(meta_path, "r", encoding="utf-8-sig") as f:
        headers = next(f).strip().split("\t")
        for line in f:
            line = line.strip()
            if not line:
                continue
            meta.append(dict(zip(headers, line.split("\t"))))
    return meta


class NoisyDatasetFromMetaTSV(Dataset):
    """
    Dataset that loads audio samples from TSV metadata file.
    Supports multi-sampling-rate training.

    ✅ Ensures noisy and clean are perfectly aligned after cropping.
    ✅ Adds low-noise debug print to verify (noisy_path, clean_path) pairing and signal relation.
    """

    def __init__(
        self,
        meta_tsv: Union[str, Path],
        root_dir: Union[str, Path] = ".",
        audio_len_sec: Optional[float] = 4.0,
        split: str = "train",
        require_clean: bool = True,
        verify_sr: bool = True,
        mono_mixdown: bool = False,
        fs_target: Optional[int] = None,   # optional fixed fs filter
        # =========================
        # Debug knobs
        # =========================
        debug_print: bool = True,
        debug_first_n: int = 20,
    ):
        self.meta_tsv = Path(meta_tsv)
        self.root_dir = Path(root_dir)
        self.audio_len_sec = None if audio_len_sec is None else float(audio_len_sec)
        self.split = split
        self.require_clean = require_clean
        self.verify_sr = verify_sr
        self.mono_mixdown = mono_mixdown

        # debug
        self.debug_print = bool(debug_print)
        self.debug_first_n = int(debug_first_n)
        self._dbg_printed = 0  # only used on rank0+worker0

        if not self.meta_tsv.exists():
            raise FileNotFoundError(f"meta.tsv not found: {self.meta_tsv}")

        # Load metadata
        self.info: List[Dict[str, str]] = get_meta(self.meta_tsv)
        if len(self.info) == 0:
            raise RuntimeError(f"No valid rows in: {self.meta_tsv}")

        # Build fs_list for SameSRBatchSampler
        self.fs_list: List[int] = []
        for r in self.info:
            if "fs" not in r:
                raise ValueError("meta.tsv missing column: fs")
            try:
                self.fs_list.append(int(float(r["fs"])))
            except Exception:
                raise ValueError(f"Invalid fs value: {r.get('fs')}")

        # Optional: fixed sampling-rate filter (e.g. 16k only)
        self.fs_target = int(fs_target) if fs_target is not None else None
        if self.fs_target is not None:
            keep = [i for i, fs in enumerate(self.fs_list) if int(fs) == self.fs_target]
            if len(keep) == 0:
                raise RuntimeError(
                    f"No samples found with fs_target={self.fs_target} in {self.meta_tsv}"
                )
            self.info = [self.info[i] for i in keep]
            self.fs_list = [self.fs_list[i] for i in keep]

        # Print dataset info once (rank0 + worker0 only)
        if _can_print():
            cnt = Counter(self.fs_list)
            print(
                f"[Dataset:{self.split}] Loaded {len(self.info)} samples | "
                f"fs_distribution={dict(sorted(cnt.items()))}",
                flush=True,
            )

    def __len__(self):
        return len(self.info)

    def _rewrite_path(self, p: str) -> Path:
        """Convert relative path to absolute path."""
        if p is None:
            raise RuntimeError("Audio path is None")

        p = str(p).strip()
        if p == "":
            raise RuntimeError("Empty audio path")

        path = Path(p)
        if path.is_absolute():
            return path

        if p.startswith("./"):
            p = p[2:]

        return self.root_dir / p

    def _load_audio(self, rel_path: str) -> Tuple[torch.Tensor, int, Path]:
        """Load audio file and return waveform + sampling rate + resolved path."""
        path = self._rewrite_path(rel_path)

        if not path.exists():
            raise FileNotFoundError(f"Audio not found: {path}")

        wav, sr = torchaudio.load(str(path))  # [C, T]

        if self.mono_mixdown and wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)

        return wav, int(sr), path

    @staticmethod
    def _rms_2d(x_ct: torch.Tensor) -> float:
        # x: [C,T] or [T]
        if x_ct.ndim == 2:
            x = x_ct[0]
        else:
            x = x_ct
        return float(torch.sqrt(torch.mean(x.float() * x.float()) + 1e-12).item())

    @staticmethod
    def _l1_2d(a_ct: torch.Tensor, b_ct: torch.Tensor) -> float:
        if a_ct.ndim == 2:
            a = a_ct[0]
        else:
            a = a_ct
        if b_ct.ndim == 2:
            b = b_ct[0]
        else:
            b = b_ct
        n = min(a.numel(), b.numel())
        return float((a[:n].float() - b[:n].float()).abs().mean().item())

    @staticmethod
    def _corr_2d(a_ct: torch.Tensor, b_ct: torch.Tensor) -> float:
        if a_ct.ndim == 2:
            a = a_ct[0]
        else:
            a = a_ct
        if b_ct.ndim == 2:
            b = b_ct[0]
        else:
            b = b_ct
        n = min(a.numel(), b.numel(), 16000)  # cap to 1s@16k for cheap debug
        a = a[:n].float()
        b = b[:n].float()
        a = a - a.mean()
        b = b - b.mean()
        den = (a.norm() * b.norm()).clamp_min(1e-12)
        return float((a @ b / den).item())

    def __getitem__(self, idx: int):

        # idx = 0     # 单样本：永远取第0条（想换样本就改这里）

        r = self.info[idx]
        key = r["id"]
        fs = int(float(r["fs"]))

        # Load noisy
        noisy, sr_noisy, noisy_path = self._load_audio(r["noisy_path"])
        if self.verify_sr and sr_noisy != fs:
            raise RuntimeError(f"[SR mismatch] key={key}: meta_fs={fs}, noisy_sr={sr_noisy}")

        # Load clean (if provided)
        cp_raw = r.get("clean_path", None)
        cp = str(cp_raw).strip() if cp_raw is not None else None
        invalid = {"", "none", "null", "nan", "<not-available>"}

        if cp is not None and cp.lower() not in invalid:
            clean, sr_clean, clean_path = self._load_audio(cp)
            if self.verify_sr and sr_clean != fs:
                raise RuntimeError(f"[SR mismatch] key={key}: meta_fs={fs}, clean_sr={sr_clean}")
        else:
            if self.require_clean:
                raise RuntimeError(f"Missing clean_path for key={key} but require_clean=True")
            clean = torch.zeros_like(noisy)
            clean_path = Path("<none>")

        # Low-noise debug: verify pairing / similarity (rank0+worker0 only)
        if (
            _can_print()
            and self.debug_print
            and self._dbg_printed < self.debug_first_n
            and str(self.split).lower() != "test"
        ):
            self._dbg_printed += 1

            rn = self._rms_2d(noisy)
            rc = self._rms_2d(clean)
            l1 = self._l1_2d(noisy, clean)
            corr = self._corr_2d(noisy, clean)

            # quick “same audio?” probe
            nprobe = min(noisy.shape[-1], clean.shape[-1], 256)
            same_ratio = float(
                (noisy[..., :nprobe].float() == clean[..., :nprobe].float()).float().mean().item()
            )

            print(
                f"[DBG-DATA][{self.split}] idx={idx} key={key} fs={fs} "
                f"noisy='{str(noisy_path)}' clean='{str(clean_path)}' | "
                f"rms(noisy)={rn:.3e} rms(clean)={rc:.3e} L1(noisy-clean)={l1:.3e} corr={corr:.3f} "
                f"same_ratio@{nprobe}={same_ratio:.3f}",
                flush=True,
            )

        # Test split: return full length
        if str(self.split).lower() == "test":
            snr_val = float(r.get("snr_dB", 0.0))
            target_snr = torch.tensor([snr_val], dtype=torch.float32)

            return noisy, clean, target_snr, key, fs


        # Aligned crop (same start)
        if self.audio_len_sec is not None:
            target_len = int(round(self.audio_len_sec * fs))

            T_noisy = noisy.shape[-1]
            T_clean = clean.shape[-1]
            if T_noisy != T_clean:
                raise RuntimeError(
                    f"[LENGTH MISMATCH] key={key}: noisy={T_noisy}, clean={T_clean}. "
                    f"noisy and clean must have identical length!"
                )

            T = T_noisy

            # If too short, repeat to at least target_len
            if T < target_len:
                rep = math.ceil(target_len / T)
                noisy = torch.tile(noisy, dims=(1, rep))
                clean = torch.tile(clean, dims=(1, rep))
                T = noisy.shape[-1]

            # Random aligned crop
            if T > target_len:
                st = int(torch.randint(0, T - target_len + 1, (1,)).item())
                # st = 0  # 单样本过拟合：固定同一段
                noisy = noisy[..., st: st + target_len]
                clean = clean[..., st: st + target_len]
            else:
                noisy = noisy[..., :target_len]
                clean = clean[..., :target_len]

            # Final checks
            assert noisy.shape[-1] == target_len, f"noisy shape mismatch: {noisy.shape[-1]} != {target_len}"
            assert clean.shape[-1] == target_len, f"clean shape mismatch: {clean.shape[-1]} != {target_len}"
            assert noisy.shape[-1] == clean.shape[-1], "noisy/clean length mismatch after crop"

        snr_val = float(r.get("snr_dB", 0.0))
        target_snr = torch.tensor([snr_val], dtype=torch.float32)  # shape [1]

        return noisy, clean, target_snr, key, fs

