#!/bin/bash
#SBATCH --job-name=piDOC_CED
#SBATCH -p grantgpu -A g2024a281g
#SBATCH -t 0:30:00
#SBATCH -N 1
#SBATCH --constraint=gpudp
#SBATCH --gres=gpu:4                # 4 GPU par nœud
#SBATCH --exclusive
#SBATCH --output=logs/%x.out
#SBATCH --error=logs/%x.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=arn.marklund@astro.unistra.fr

source .pidoc/bin/activate

#time python build_predictions.py 
time python real_predictions.py 