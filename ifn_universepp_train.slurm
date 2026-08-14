#!/bin/bash 

#SBATCH --job-name=score_FM_no_gaussian_during_training_n10
#SBATCH -o logs/%x-%j.log
#SBATCH -e logs/%x-%j.log
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G 
#SBATCH --time=8-00:00:00 
#SBATCH --gres=gpu:1 
#SBATCH --partition=ifn
#SBATCH --qos=low

source ~/anaconda3/etc/profile.d/conda.sh
conda activate open-universe

# gpu:pro6000b_24gb

# Train
# HYDRA_FULL_ERROR=1 python -u train.py experiment=fm

# python /beegfs/work_fast/teamproject_mmseg/open-universe/tools/calculate_audio_duration.py --input_dir /beegfs/work_fast/teamproject_mmseg/DATA/multifs_data_validation/clean

# # enhance
# python -m open_universe.bin.enhance_fm\
#     /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/noisy \
#     /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance_new/FM_no_gaussian_during_training_n10 \
#     --model /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/exp/fm/01-07_train_without_gaussian_with_new_loss/checkpoints/step-00500000_pesq-1.7346.ckpt \
#     --device cuda:0 \
#     --n-steps 10\
#     --use-aux-signal False \
#     --model-strict \
#     --save-at-model-fs 

    

set -o pipefail   # 注意：不加 -e，让单个指标失败不影响其它

# ===================== 只改这里 =====================
TAG=FM_no_gaussian_during_training_n10                        # 实验标签，所有输出都用它
ENH=/beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance_new/FM_no_gaussian_during_training_n10   # 增强结果目录
CLEAN=/beegfs/work_fast/teamproject_mmseg/DATA/my_testset/clean
TARGET_FS=48000
# ===================================================

TOOLS=/beegfs/work_fast/teamproject_mmseg/open-universe/tools
SCORE=/beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/score_new
PRIMARY=/beegfs/work_fast/teamproject_mmseg/urgent2024_challenge/DNSMOS/sig_bak_ovr.onnx
P808=/beegfs/work_fast/teamproject_mmseg/urgent2024_challenge/DNSMOS/model_v8.onnx
NISQA_MODEL=/beegfs/work_fast/teamproject_mmseg/urgent2024_challenge/lib/NISQA/weights/nisqa.tar
UTMOS_MODEL=/beegfs/work_fast/teamproject_mmseg/urgent2024_challenge/lib/UTMOS/epoch=3-step=7459.ckpt

# 每个指标一个输出目录，文件名一律 <TAG>_<metric>.csv
mkdir -p "$SCORE"/{PESQ,DNSMOS,NISQA,UTMOS,ESTOI,LPS,LSD}

source ~/anaconda3/etc/profile.d/conda.sh

# ---------- open-universe 环境: PESQ / LSD / NISQA / DNSMOS / ESTOI / LPS ----------
conda activate open-universe

echo "==== [$TAG] PESQ ===="
python "$TOOLS/urgent_pesq_caculate.py" \
    --clean_dir "$CLEAN" \
    --noisy_dir "$ENH" \
    --output_scp "$SCORE/PESQ/${TAG}_pesq.csv"

echo "==== [$TAG] DNSMOS ===="
python "$TOOLS/urgent_dnsmos_caculate.py" \
    --wav_dir "$ENH" \
    --output_csv "$SCORE/DNSMOS/${TAG}_dnsmos.csv" \
    --primary_model "$PRIMARY" \
    --p808_model "$P808" \
    --device cuda \
    --convert_to_torch

# echo "==== [$TAG] LSD ===="
# python "$TOOLS/urgent_lsd_caculate.py" \
#     --clean_dir "$CLEAN" \
#     --noisy_dir "$ENH" \
#     --output_scp "$SCORE/LSD/${TAG}_lsd.csv" \
#     --target_fs "$TARGET_FS"

echo "==== [$TAG] NISQA ===="
python "$TOOLS/urgent_nisqa_caculate.py" \
    --wav_dir "$ENH" \
    --output_csv "$SCORE/NISQA/${TAG}_nisqa.csv" \
    --nisqa_model "$NISQA_MODEL" \
    --device cpu

echo "==== [$TAG] ESTOI ===="
python "$TOOLS/urgent_estoi_caculate.py" \
    --clean_dir "$CLEAN" \
    --enhanced_dir "$ENH" \
    --output_csv "$SCORE/ESTOI/${TAG}_estoi.csv"

echo "==== [$TAG] LPS ===="
python "$TOOLS/urgent_lps_caculate.py" \
    --clean_dir "$CLEAN" \
    --enhanced_dir "$ENH" \
    --output_csv "$SCORE/LPS/${TAG}_lps.csv" \
    --device cuda

# ---------- utmos 环境: UTMOS ----------
conda deactivate
conda activate utmos

echo "==== [$TAG] UTMOS ===="
python "$TOOLS/urgent_utmos_caculate.py" \
    --wav_dir "$ENH" \
    --output_csv "$SCORE/UTMOS/${TAG}_utmos.csv" \
    --utmos_model "$UTMOS_MODEL"

echo "==== [$TAG] ALL DONE ===="