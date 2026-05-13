#!/bin/bash
#SBATCH --job-name=piDOC

#SBATCH --partition=public
#SBATCH -N 1
#SBATCH --mem=0030G

#SBATCH -t 0:30:00
#SBATCH --output=logs/%x.out
#SBATCH --error=logs/%x.err

source .pidoc/bin/activate
module load cuda/cuda-12.3
nvidia-smi
export NCCL_DEBUG=INFO


time python predict_real.py 
