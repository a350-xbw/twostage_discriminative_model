import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr


# ============================================================
# Paths
# ============================================================

REPO_ROOT = Path(
    "/beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model"
)

NOISY_PATH = Path(
    "/beegfs/work_fast/teamproject_mmseg/DATA/my_testset/noisy/fileid_357.flac"
)

CLEAN_PATH = Path(
    str(NOISY_PATH).replace("/noisy/", "/clean/")
)

CHECKPOINT_PATH = Path(
    "/beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/"
    "exp/sb_causal/2026-05-03_18-38-47_/checkpoints/last.ckpt"
)

OUTPUT_DIR = Path(
    "/beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/debug"
)

PESQ_SCRIPT = Path(
    "/beegfs/work_fast/teamproject_mmseg/open-universe/tools/urgent_pesq_caculate.py"
)

DEVICE = "cuda:0"

AUDIO_SUFFIXES = [".wav", ".flac", ".mp3"]


# ============================================================
# Utils
# ============================================================

def compute_snr(clean_path: Path, noisy_path: Path):
    clean, fs_clean = sf.read(clean_path, dtype="float32")
    noisy, fs_noisy = sf.read(noisy_path, dtype="float32")

    if clean.ndim > 1:
        clean = clean[:, 0]

    if noisy.ndim > 1:
        noisy = noisy[:, 0]

    if fs_clean != fs_noisy:
        print(f"[SNR] Resample noisy: {fs_noisy} -> {fs_clean}")
        noisy = soxr.resample(noisy, fs_noisy, fs_clean)

    length = min(len(clean), len(noisy))
    clean = clean[:length]
    noisy = noisy[:length]

    noise = noisy - clean

    clean_power = np.sum(clean ** 2)
    noise_power = np.sum(noise ** 2)

    if noise_power <= 0:
        return float("inf")

    snr = 10.0 * np.log10(clean_power / noise_power)
    return snr


def run_enhance(input_dir: Path, output_dir: Path):
    cmd = [
        "python",
        "-m",
        "open_universe.bin.enhance",
        str(input_dir),
        str(output_dir),
        "--model",
        str(CHECKPOINT_PATH),
        "--device",
        DEVICE,
        "--save-at-model-fs",
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + ":" + env.get("PYTHONPATH", "")

    print("========== Run enhance ==========")
    print(f"Work dir: {REPO_ROOT}")
    print(" ".join(cmd))
    print("=================================")

    subprocess.run(
        cmd,
        check=True,
        cwd=str(REPO_ROOT),
        env=env,
    )


def run_pesq(clean_file: Path, noisy_file: Path, tag: str):
    tmp_scp = OUTPUT_DIR / f"{NOISY_PATH.stem}_tmp_pesq_{tag}.scp"

    cmd = [
        "python",
        str(PESQ_SCRIPT),
        "--clean_file",
        str(clean_file),
        "--noisy_file",
        str(noisy_file),
        "--output_scp",
        str(tmp_scp),
    ]

    print(f"========== PESQ: {tag} ==========")
    print(" ".join(cmd))

    subprocess.run(cmd, check=True)

    if tmp_scp.exists():
        with open(tmp_scp, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        for line in lines:
            print(line)

        tmp_scp.unlink()

    print("=================================")


def find_enhanced_file(output_dir: Path):
    audio_files = []

    for suffix in AUDIO_SUFFIXES:
        audio_files.extend(output_dir.rglob(f"*{suffix}"))

    if len(audio_files) == 0:
        raise RuntimeError(f"No enhanced audio found in {output_dir}")

    if len(audio_files) > 1:
        print("[Warning] Multiple enhanced files found:")
        for p in audio_files:
            print(f"  {p}")
        print(f"[Use] {audio_files[0]}")

    return audio_files[0]


# ============================================================
# Main
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    stem = NOISY_PATH.stem

    print("========== Paths ==========")
    print(f"Repo root:       {REPO_ROOT}")
    print(f"Noisy path:      {NOISY_PATH}")
    print(f"Clean path:      {CLEAN_PATH}")
    print(f"Checkpoint path: {CHECKPOINT_PATH}")
    print(f"Output dir:      {OUTPUT_DIR}")
    print(f"PESQ script:     {PESQ_SCRIPT}")
    print(f"Device:          {DEVICE}")
    print("===========================")

    # ============================================================
    # Print noisy SNR
    # ============================================================

    if CLEAN_PATH.exists():
        snr = compute_snr(CLEAN_PATH, NOISY_PATH)

        print("========== Noisy SNR ==========")
        print(f"Clean path: {CLEAN_PATH}")
        print(f"Noisy path: {NOISY_PATH}")
        print(f"SNR:        {snr:.2f} dB")
        print("===============================")
    else:
        print(f"[SNR Skip] Clean file not found: {CLEAN_PATH}")

    # ============================================================
    # Prepare temp dirs
    # ============================================================

    work_dir = OUTPUT_DIR / "debug_inputs"

    original_input_dir = work_dir / "original_input"
    fake_24k_48k_input_dir = work_dir / "fake_24k_to_48k_input"

    original_enhance_dir = OUTPUT_DIR / "enhance_original_tmp"
    fake_24k_48k_enhance_dir = OUTPUT_DIR / "enhance_24k_to_48k_tmp"

    for d in [
        original_input_dir,
        fake_24k_48k_input_dir,
        original_enhance_dir,
        fake_24k_48k_enhance_dir,
    ]:
        if d.exists():
            shutil.rmtree(d)

        d.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # 1. Original noisy enhance
    # ============================================================

    original_input_path = original_input_dir / NOISY_PATH.name
    shutil.copy2(NOISY_PATH, original_input_path)

    print("========== Original enhance ==========")
    print(f"[Original input] {NOISY_PATH}")
    print(f"[Copied to]      {original_input_path}")
    print("======================================")

    run_enhance(original_input_dir, original_enhance_dir)

    enhanced_original = find_enhanced_file(original_enhance_dir)
    final_original_path = OUTPUT_DIR / f"{stem}_enhanced_original.wav"

    shutil.copy2(enhanced_original, final_original_path)

    print(f"[Saved original enhanced] {final_original_path}")

    # ============================================================
    # 2. Noisy: original fs -> 24k -> 48k, then enhance
    # ============================================================

    wav, fs = sf.read(NOISY_PATH, dtype="float32")

    print("========== Resample test input ==========")
    print(f"Original noisy fs: {fs}")
    print("Downsample: original -> 24000")

    wav_24k = soxr.resample(wav, fs, 24000)

    print("Upsample: 24000 -> 48000")

    wav_24k_to_48k = soxr.resample(wav_24k, 24000, 48000)

    fake_input_path = fake_24k_48k_input_dir / f"{stem}_input_24k_to_48k.wav"
    sf.write(fake_input_path, wav_24k_to_48k, 48000)

    final_fake_input_path = OUTPUT_DIR / f"{stem}_input_24k_to_48k.wav"
    shutil.copy2(fake_input_path, final_fake_input_path)

    print(f"[Saved fake 24k->48k input] {final_fake_input_path}")
    print("=========================================")

    run_enhance(fake_24k_48k_input_dir, fake_24k_48k_enhance_dir)

    enhanced_fake = find_enhanced_file(fake_24k_48k_enhance_dir)
    final_fake_enhanced_path = OUTPUT_DIR / f"{stem}_enhanced_24k_to_48k.wav"

    shutil.copy2(enhanced_fake, final_fake_enhanced_path)

    print(f"[Saved 24k->48k enhanced] {final_fake_enhanced_path}")

    # ============================================================
    # PESQ
    # ============================================================

    if CLEAN_PATH.exists():
        run_pesq(
            CLEAN_PATH,
            final_original_path,
            "enhanced_original",
        )

        run_pesq(
            CLEAN_PATH,
            final_fake_input_path,
            "input_24k_to_48k",
        )

        run_pesq(
            CLEAN_PATH,
            final_fake_enhanced_path,
            "enhanced_24k_to_48k",
        )
    else:
        print(f"[PESQ Skip] Clean file not found: {CLEAN_PATH}")

    # ============================================================
    # Done
    # ============================================================

    print("========== Done ==========")
    print(f"Noisy SNR clean path: {CLEAN_PATH}")
    print(f"Original enhanced:    {final_original_path}")
    print(f"24k->48k input:       {final_fake_input_path}")
    print(f"24k->48k enhanced:    {final_fake_enhanced_path}")
    print("==========================")


if __name__ == "__main__":
    main()