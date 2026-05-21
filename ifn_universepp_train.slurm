#!/bin/bash 

#SBATCH --job-name=pesq_alltraindata
#SBATCH --output=logs/pesq_alltraindata.%j.out
#SBATCH --error=logs/pesq_alltraindata.%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G 
#SBATCH --time=8-00:00:00 
#SBATCH --gres=gpu:1 
#SBATCH --partition=ifn
#SBATCH --qos=normal

source ~/anaconda3/etc/profile.d/conda.sh
conda activate open-universe-new

# # Train
# HYDRA_FULL_ERROR=1 python -u train.py experiment=sb_causal

# enhance
# python -m open_universe.bin.enhance \
#     /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/noisy \
#     /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance/21_05_2026_alltraindata \
#     --model /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/exp/sb_causal/2026-05-13_13-10-11_/checkpoints/step-00550000_pesq-2.2867.ckpt \
#     --device cuda:0 \
#     --save-at-model-fs 

# python /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/debug/debug_24k_to_48k_enhance.py

python /beegfs/work_fast/teamproject_mmseg/open-universe/tools/urgent_pesq_caculate.py \
    --clean_dir /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/clean \
    --noisy_dir /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance/21_05_2026_alltraindata  \
    --output_scp /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/log/trainalldata/21_05_2026_trainalldata_pesq.scv

# python /beegfs/work_fast/teamproject_mmseg/open-universe/tools/urgent_lsd_caculate.py \
#     --clean_dir /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/clean \
#     --noisy_dir /beegfs/work_fast/teamproject_mmseg/twostages_discriminative_model/enhance/02-05-2026_48k_test \
#     --output_scp /beegfs/work_fast/teamproject_mmseg/DATA/my_testset/log/twostage_model/lsd_enhance_02_05.scv \
#     --target_fs 48000