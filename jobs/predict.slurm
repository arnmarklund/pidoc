#!/bin/bash
#SBATCH --job-name=piDOC
#SBATCH --partition=public
#SBATCH -t 1:00:00
#SBATCH -N 1
#SBATCH --mem=0030G
#SBATCH --output=logs/%x.out
#SBATCH --error=logs/%x.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=arn.marklund@astro.unistra.fr

source .pidoc/bin/activate

#TODO: Make it a GPU based script??

time python build_predictions.py 