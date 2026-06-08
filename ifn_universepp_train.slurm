#!/bin/bash 

#SBATCH --job-name=train_500k
#SBATCH -o logs/%x-%j.log
#SBATCH -e logs/%x-%j.log
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G 
#SBATCH --time=8-00:00:00 
#SBATCH --gres=gpu:pro6000b_24gb:1 
#SBATCH --partition=ifn
#SBATCH --qos=normal

source ~/anaconda3/etc/profile.d/conda.sh
conda activate open-universe-new

# # # Train
# HYDRA_FULL_ERROR=1 python -u train.py experiment=sb_causal \
#       ckpt_path=/beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/exp/sb_causal/2026-06-05_11-49-05_/checkpoints/last.ckpt


# enhance
python -m open_universe.bin.enhance_sb \
    /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/noisy \
    /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance/1_20k_n5_995 \
    --model /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/exp/sb_causal/2026-06-01_19-44-05_/checkpoints/step-00200000_pesq-1.0369.ckpt \
    --device cuda:0 \
    --n-steps 5 \
    --initial-T 0.995 \
    --model-strict \
    --save-at-model-fs 

# # Evaluation Metrics
# python /beegfs/work_fast/teamproject_mmseg/open-universe/tools/urgent_pesq_caculate.py \
#     --clean_dir /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/clean \
#     --noisy_dir /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance/1_50k_n10_995 \
#     --output_scp /beegfs/work_fast/teamproject_mmseg/Score/PESQ/1_50k_n1_995.csv

# python /beegfs/work_fast/teamproject_mmseg/open-universe/tools/urgent_lsd_caculate.py \
#     --clean_dir /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/clean \
#     --noisy_dir /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance/02-05-2026_48k_test \
#     --output_scp /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/log/twostage_model/lsd_enhance_02_05.scv \
#     --target_fs 48000

# python /beegfs/work_fast/teamproject_mmseg/open-universe/tools/urgent_nisqa_caculate.py \
#     --wav_dir /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance/50k_n10_995 \
#     --output_csv /beegfs/work_fast/teamproject_mmseg/Score/NISQA/50k_n10_995_nisqa.csv \
#     --nisqa_model /beegfs/work_fast/teamproject_mmseg/urgent2024_challenge/lib/NISQA/weights/nisqa.tar \
#     --device cpu


# source ~/anaconda3/etc/profile.d/conda.sh
# conda activate open-universe
# python /beegfs/work_fast/teamproject_mmseg/open-universe/tools/urgent_dnsmos_caculate.py \
#   --wav_dir /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance/50k_n5_995 \
#   --output_csv /beegfs/work_fast/teamproject_mmseg/Score/DNSMOS/1_50k_n5_995_dnsmos.csv \
#   --primary_model /beegfs/work_fast/teamproject_mmseg/urgent2024_challenge/DNSMOS/sig_bak_ovr.onnx \
#   --p808_model /beegfs/work_fast/teamproject_mmseg/urgent2024_challenge/DNSMOS/model_v8.onnx \
#   --device cuda \
#   --convert_to_torch


# source ~/anaconda3/etc/profile.d/conda.sh
# conda activate utmos
# python /beegfs/work_fast/teamproject_mmseg/open-universe/tools/urgent_utmos_caculate.py \
#   --wav_dir /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance/50k_n5_995 \
#   --output_csv /beegfs/work_fast/teamproject_mmseg/Score/UTMOS/enhance/50k_n5_995_utmos.csv \
#   --utmos_model /beegfs/work_fast/teamproject_mmseg/urgent2024_challenge/lib/UTMOS/epoch=3-step=7459.ckpt

# python /beegfs/work_fast/teamproject_mmseg/open-universe/tools/urgent_estoi_caculate.py \
#   --clean_dir /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/clean \
#   --enhanced_dir /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance/50k_n5_995 \
#   --output_csv /beegfs/work_fast/teamproject_mmseg/Score/ESTOI/50k_n5_995_estoi.csv


# python /beegfs/work_fast/teamproject_mmseg/open-universe/tools/urgent_lps_caculate.py \
#   --clean_dir /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/clean \
#   --enhanced_dir /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance/50k_n5_995 \
#   --output_csv /beegfs/work_fast/teamproject_mmseg/Score/LPS/50k_n5_995_lps.csv \
#   --device cuda