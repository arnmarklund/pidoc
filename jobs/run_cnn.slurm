#!/bin/bash
#SBATCH --job-name=CMD1.0.2
##SBATCH --partition=publicgpu
#SBATCH -p grantgpu -A g2024a281g
#SBATCH -t 23:59:00
#SBATCH -N 1
#SBATCH --constraint=gpudp
##SBATCH --constraint="gpuh100|gpua100|gpuv100"
#SBATCH --gres=gpu:4                # 4 GPU par nœud
#SBATCH --exclusive
#SBATCH --output=logs/CNN/%x.out
#SBATCH --error=logs/CNN/%x.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=arn.marklund@astro.unistra.fr


source .pidoc/bin/activate

#Tensorflow 2.18 is not compatible with cuda-12.3
#module load cuda/cuda-11.8

export NCCL_DEBUG=INFO

nvidia-smi

## Make sure to update the configuration file (in pidoc/conf/config.yaml)
time srun python -u train_keras.py 
