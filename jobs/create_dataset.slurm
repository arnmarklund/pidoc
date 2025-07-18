#!/bin/bash
#SBATCH --job-name=create_ds
#SBATCH --partition=public
#SBATCH -t 6:00:00
#SBATCH -N 1
#SBATCH --mem=0030G
#SBATCH --output=logs/%x.out
#SBATCH --error=logs/%x.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=arn.marklund@astro.unistra.fr

time python generate.py