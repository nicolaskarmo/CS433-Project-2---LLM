#!/bin/bash
#SBATCH --job-name=base_cur95
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=14:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
# Stage 1: web pretraining (his curriculum, scaled: 4992 steps)
python -m scripts.base_train --depth=12 --max-seq-len=1024 --window-pattern=L \
  --mixture=configs/mixtures/baseline.json --num-iterations=4992 --batch-size=512 \
  --device-batch-size=32 --model-tag=nk_web4992 --save-every=1000
# Stage 2: math/code continuation from the web checkpoint (2031 steps)
python -m scripts.base_train --init-from="nk_web4992:4992" --max-seq-len=1024 --window-pattern=L \
  --mixture="finemath:0.6,codeparrot:0.4" --num-iterations=2031 --batch-size=512 \
  --device-batch-size=32 --model-tag=nk_cur95 --save-every=1000
