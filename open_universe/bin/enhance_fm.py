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
# Inference script (Flow Matching version)

Enhance all wav/mp3/flac files in a folder using a pre-trained FM model.
The folder structure is maintained.

Author: adapted from Robin Scheibler (@fakufaku)
"""
import argparse
import sys
from pathlib import Path
import os

import torch
import soundfile as sf
import torchaudio
from tqdm import tqdm

from open_universe import inference_utils

AUDIO_SUFFIXES = [".wav", ".mp3", ".flac"]


def handle_help():
    help_idx = -1
    try:
        help_idx = sys.argv.index("--help")
    except ValueError:
        pass
    try:
        help_idx = sys.argv.index("-h")
    except ValueError:
        pass

    if "--model" not in sys.argv:
        return False

    if help_idx >= 0:
        sys.argv.pop(help_idx)
        requires_help = True
    else:
        requires_help = False

    return requires_help


def find_files(path):
    if not path.is_dir():
        files = [path]
        rel_path = path.parent
        dir_proc = False
    else:
        files = []
        rel_path = path
        dir_proc = True
        for p in path.rglob("*"):
            if p.suffix in AUDIO_SUFFIXES:
                files.append(p)
    return files, rel_path, dir_proc


def resample(audio, fs, target_fs):
    if fs != target_fs:
        audio = torchaudio.functional.resample(audio, fs, target_fs)
    return audio


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1", "y"):
        return True
    if v.lower() in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Enhance a file or a directory of audio files (Flow Matching)"
    )
    parser.add_argument(
        "input", type=Path,
        help="Path to an audio file or a folder of audio files"
    )
    parser.add_argument(
        "output", type=Path,
        help="Output path. For a folder input, the original structure is retained.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="line-corporation/open-universe:plusplus",
        help="A model stored in the model zoo or a local checkpoint path",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        help="Huggingface access token",
    )
    parser.add_argument(
        "--model-strict",
        action="store_true",
        help="Use strict policy to load the model.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1028282,
        help="Deterministic seed for reproducible results",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to use, e.g. cuda:0, cpu. Default: cuda:0.",
    )
    # ── FM inference control ──────────────────────────────────────────────────
    parser.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help=(
            "Number of Euler ODE steps (NFE). "
            "Overrides diffusion.n_steps in the config. "
            "Paper shows NFE=5 ≈ 60-step diffusion quality."
        ),
    )
    parser.add_argument(
        "--use-aux-signal",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="If True, return conditioner output directly (skips ODE). Default: False.",
    )
    parser.add_argument(
        "--post-processing",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Apply conditioner as a post-processing step after ODE.",
    )
    parser.add_argument(
        "--keep-rms",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Preserve the RMS level of the input mixture in the output.",
    )
    parser.add_argument(
        "--save-at-model-fs",
        action="store_true",
        help="Save at model sampling rate instead of resampling back to original fs.",
    )
    parser.add_argument(
        "--fs",
        type=int,
        default=None,
        help="Only process files whose original sampling rate equals this value.",
    )

    requires_help = handle_help()
    args, _ = parser.parse_known_args()
    print(args)

    # ── Device ───────────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = args.device
        if not (device == "cpu" or device.startswith("cuda")):
            raise ValueError(
                "Device name should be 'cpu' or 'cuda:X'. " f"Got: {device}"
            )
    else:
        print("CUDA not available, defaulting to CPU.")
        device = "cpu"

    # ── Load model ───────────────────────────────────────────────────────────
    model = inference_utils.load_model(
        args.model, device=device, strict=args.model_strict,
        hf_token=args.hf_token,
    )
    model.eval()

    # ── Seed ─────────────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False

    # ── Build enhance kwargs ──────────────────────────────────────────────────
    enhance_kwargs = dict(
        n_steps=args.n_steps,               # None → uses model default
        use_aux_signal=args.use_aux_signal,
        postprocessing=args.post_processing,
        keep_rms=args.keep_rms,
        inference=True,
    )
    print("enhance_kwargs:", enhance_kwargs)

    # ── File discovery ────────────────────────────────────────────────────────
    files, rel_path, dir_proc = find_files(args.input)

    if dir_proc:
        files = tqdm(files)

    for path in files:
        # resolve output path
        if dir_proc:
            output_path = args.output / path.relative_to(rel_path)
            output_path.parent.mkdir(exist_ok=True, parents=True)
        else:
            if args.output.is_dir():
                output_path = args.output / path.name
            else:
                output_path = args.output
            output_path.parent.mkdir(exist_ok=True, parents=True)

        # load audio
        audio_np, fs = sf.read(str(path), always_2d=True)
        audio = torch.from_numpy(audio_np.T).float().to(device)  # [C, T]

        if args.fs is not None and fs != args.fs:
            print(f"[Skip] {path}: fs={fs}, requested={args.fs}")
            continue

        with torch.no_grad():
            audio = resample(audio, fs, model.fs)
            enh = model.enhance(audio, **enhance_kwargs)

            if args.save_at_model_fs:
                save_fs = model.fs
            else:
                enh = resample(enh, model.fs, fs)
                save_fs = fs

        enh_np = enh.detach().cpu().numpy().T   # [T, C]
        sf.write(str(output_path), enh_np, save_fs)