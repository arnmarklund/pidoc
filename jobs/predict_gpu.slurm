#!/bin/bash
#SBATCH --job-name=predict

#SBATCH -t 23:50:00
#SBATCH -N 1
#SBATCH --gres=gpu:4                # 4 GPU par nœud

#SBATCH --output=logs/%x.out
#SBATCH --error=logs/%x.err

source .pidoc/bin/activate
module load cuda/cuda-12.3
nvidia-smi

export NCCL_DEBUG=INFO

time srun python -u predict.py