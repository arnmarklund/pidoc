#!/bin/bash
#SBATCH --job-name=CED1.0.0
##SBATCH --partition=publicgpu
#SBATCH -p grantgpu -A g2024a281g
#SBATCH -t 23:59:00
#SBATCH -N 1
#SBATCH --constraint=gpudp
##SBATCH --constraint="gpuh100|gpua100|gpuv100"
#SBATCH --gres=gpu:2                # 4 GPU par nœud
#SBATCH --output=logs/CED/%x.out
#SBATCH --error=logs/CED/%x.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=arn.marklund@astro.unistra.fr

source /home2020/home/observatoire/marklund/miniconda3/etc/profile.d/conda.sh
conda activate piDOC

##source /home2020/home/observatoire/marklund/pidoc/piDOC_AM/.arn/bin/activate

## Make sure to update the configuration file (in pidoc/conf/config.yaml)
time srun python -u train_keras.py 
