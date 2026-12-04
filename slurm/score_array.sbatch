#!/bin/bash
# EXAMPLE ONLY -- written for MIT Engaging, adjust partitions and paths.
# One complex per array task; the categorical Jacobian is 20*L forward passes, so a
# 1452-residue pair takes ~14 min on an A100 and peaks near 4 GB of host RAM.
#SBATCH -J gpb-score
#SBATCH -p mit_normal_gpu --gres=gpu:1 -c 4 --mem=64G -t 06:00:00
#SBATCH -o logs/score_%A_%a.out
set -euo pipefail
REPO=${REPO:-$PWD}
CKPT=${CKPT:-tattabio/gLM2_650M}
STEM=$(python3 -c "
import json; print(json.load(open('$REPO/data/complexes.json'))[$SLURM_ARRAY_TASK_ID]['stem'])")
gpb score --model glm2 --checkpoint "$CKPT" --only "$STEM" \
    --out "$REPO/results/${CKPT##*/}_${STEM}.tsv" --save-maps "$REPO/maps/${CKPT##*/}"
