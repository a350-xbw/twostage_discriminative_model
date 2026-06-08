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
# Inference script

This script will use a pre-trained model to enhance all the wav/mp3/flac files
in a folder and store the enhanced files in a new folder.
The folder structure is maintained.

Author: Robin Scheibler (@fakufaku)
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

    # model may add new argument, so if the model is present, we want to defer
    # processing of help until after the model arguments are added
    if "--model" not in sys.argv:
        return False

    if help_idx >= 0:
        sys.argv.pop(help_idx)
        requires_help = True
    else:
        requires_help = False

    return requires_help


def find_files(path):
    # find all the files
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
        description="Enhance a file or a directory of audio files"
    )
    parser.add_argument(
        "input", type=Path, help="Path to an audio file or a folder of audio files"
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Output path for the enhanced files. In the case of a folder, the orignal structure is retained.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="line-corporation/open-universe:plusplus",
        help="A model stored in the MLU model zoo",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        help="Huggingface access token",
    )
    parser.add_argument(
        "--model-strict",
        action="store_true",
        help="Use strict policy to load the model. Can help uncover problems.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1028282,
        help="Set a deterministic seed to get reproducible results",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="The device to use, e.g. cuda:0, cpu. Default: cuda:0.",
    )
    parser.add_argument(
        "--warm-start",
        type=lambda x: int(x) if x is not None else None,
        default=None,
        help='An optional integer argument')
    parser.add_argument(
        "--n-steps",
        type=lambda x: int(x) if x is not None else None,
        default=None,
        help='An optional integer argument')
    parser.add_argument(
        "--n-breaksteps",
        type=lambda x: int(x) if x is not None else None,
        default=None,
        help='An optional integer argument')
    parser.add_argument(
        "--recalculate-Tprime",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help='')
    parser.add_argument(
        "--initial-T",
        type=float,
        default=1.0,
        help='An optional integer argument')
    parser.add_argument(
        "--post-processing",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help='')
    parser.add_argument(
        "--save-at-model-fs",
        action="store_true",
        help="Save enhanced audio at model sampling rate instead of resampling back to original sampling rate.",
    )
    parser.add_argument(
        "--fs",
        type=int,
        default=None,
        help="Only enhance files whose original sampling rate equals this value. If None, enhance all files.",
    )

    # do a partial parsing to know what model to get
    requires_help = handle_help()
    args, _ = parser.parse_known_args()
    print(args)

    # choose device
    if torch.cuda.is_available():
        device = args.device
        if not (device == "cpu" or device.startswith("cuda")):
            raise ValueError(
                "Device name should be 'cpu' or 'cuda:X' where X is an integer. "
                f"Provided {device}"
            )
    else:
        print("Default to CPU inference because CUDA is not available.")
        device = "cpu"

    # load model
    model = inference_utils.load_model(
        args.model, device=device, strict=args.model_strict, hf_token=args.hf_token
    )
    model.eval()
    # torch.set_num_threads(1)

    # use a deterministic rng to get repeatable results
    # rng = torch.Generator(device=device)
    # rng.manual_seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)  # 适用于多个 GPU
        torch.backends.cudnn.deterministic = False  # 让 cuDNN 选择确定性算法
        torch.backends.cudnn.benchmark = False  # 关闭 cuDNN 的自动优化

    # now add the arguments of the model to the parser
    inference_utils.add_enhance_arguments(model, parser)

    # finish the parsing
    if requires_help:
        sys.argv.append("--help")
    args = parser.parse_args()

    # get group arguments to use with enhance command
    arg_groups = {}
    for group in parser._action_groups:
        group_dict = {a.dest: getattr(args, a.dest, None) for a in group._group_actions}
        arg_groups[group.title] = argparse.Namespace(**group_dict)
    enhance_kwargs = vars(arg_groups["enhance"])

    # set the rng
    # enhance_kwargs["rng"] = rng
    # Keep this aligned with Universe.enhance(...).
    # For SB-VE ODE debug, use_aux_signal=False enters the SB bridge path.
    enhance_kwargs["inference"] = True
    enhance_kwargs["use_aux_signal"] = False
    enhance_kwargs["warm_start"] = args.warm_start
    enhance_kwargs["n_steps"] = args.n_steps
    enhance_kwargs["n_breaksteps"] = args.n_breaksteps
    enhance_kwargs["T"] = args.initial_T
    enhance_kwargs["postprocessing"] = args.post_processing
    print(enhance_kwargs)


    files, rel_path, dir_proc = find_files(args.input)

    if dir_proc:
        files = tqdm(files)
    wavtime = 0
    condtime = 0
    scoretime = 0
    for path in files:
        if dir_proc:
            output_path = args.output / path.relative_to(rel_path)
            output_path.parent.mkdir(exist_ok=True, parents=True)
        else:
            if args.output.is_dir():
                output_path = args.output / path.name
            else:
                output_path = args.output
            output_path.parent.mkdir(exist_ok=True, parents=True)
        # if os.path.exists(output_path):
        #     continue
        # audio, fs = torchaudio.load(path)
        # audio, fs = torchaudio.load(str(path))
        audio_np, fs = sf.read(str(path), always_2d=True)

        # soundfile: [T, C] -> torch/torchaudio: [C, T]
        audio = torch.from_numpy(audio_np.T).float()    

        if args.fs is not None and fs != args.fs:
            print(f"[Skip fs] {path}: original fs={fs}, requested fs={args.fs}")
            continue

        audio = audio.to(device)

        with torch.no_grad():
            audio = resample(audio, fs, model.fs)
            enh = model.enhance(audio, **enhance_kwargs)
            # wavtime += wavt
            # condtime += condt
            # scoretime += scoret
            if args.save_at_model_fs:
                save_fs = model.fs
            else:
                enh = resample(enh, model.fs, fs)
                save_fs = fs
        # torchaudio.save(output_path, enh.cpu(), fs)
        # torchaudio.save(str(output_path), enh.cpu(), save_fs)
        enh_np = enh.detach().cpu().numpy().T
        sf.write(str(output_path), enh_np, save_fs)
        # print(xxx.shape)
    # print(wavtime, condtime, scoretime, condtime/wavtime, scoretime/wavtime)