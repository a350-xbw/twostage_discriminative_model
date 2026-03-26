#!/bin/bash 

#SBATCH --job-name=train_two_uses_16000
#SBATCH --output=logs/train_two_uses_16000.%j.out
#SBATCH --error=logs/train_two_uses_16000.%j.err
#SBATCH --cpus-per-task=1 
#SBATCH --mem=64G 
#SBATCH --time=8-00:00:00 
#SBATCH --gres=gpu:a100:1 
#SBATCH --partition=ifn
#SBATCH --qos=low

source ~/anaconda3/etc/profile.d/conda.sh
conda activate open-universe

# 关键：别在别处再带 -n/--ntasks
HYDRA_FULL_ERROR=1 python -u train.py experiment=sb_causal

