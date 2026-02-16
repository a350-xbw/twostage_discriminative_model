#!/bin/bash

#SBATCH --job-name=gen1.1M+disscratch
#SBATCH --partition=highpriority
#SBATCH --account=highpriority
#SBATCH --qos=highpriority_qos
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:pro6000b_48gb:1
#SBATCH --mem=32000M
#SBATCH --time=200:00:00
#SBATCH --open-mode=append
#SBATCH --exclude=gpu01

# Load modules
module load cuda/12.2
module load comp/gcc/11.2.0

# Training highpriority
srun python train.py experiment=sb_causal