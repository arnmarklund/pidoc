#!/bin/bash
#SBATCH --job-name=train_pidoc
#SBATCH --partition=publicgpu

#SBATCH -t 71:59:00
#SBATCH -N 1

#SBATCH --gres=gpu:4                # 4 GPU par nœud
#SBATCH --exclusive
#SBATCH --output=logs/CED/%x.out
#SBATCH --error=logs/CED/%x.err




source .pidoc/bin/activate

module load cuda/cuda-12.6.2
nvidia-smi



export NCCL_DEBUG=INFO
export NCCL_NVLS_ENABLE=0
export NCCL_DEBUG_SUBSYS=INIT,COLL
export NCCL_ASYNC_ERROR_HANDLING=1


## Make sure to update the configuration file (in pidoc/conf/config.yaml)
time srun python -u train_pidoc2.py 