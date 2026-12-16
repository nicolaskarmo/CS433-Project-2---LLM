#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
set -e; cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/pkg45 PYTHONUNBUFFERED=1
python -m scripts.make_submission --model rl:code-rl-b --runner runs/experiment.sh \
    --data-card=configs/data/calc_mask_card.json --out $NANOCHAT_BASE_DIR/submission
python -m scripts.evaluate --submission $NANOCHAT_BASE_DIR/submission \
    --output $NANOCHAT_BASE_DIR/evaluation.json --save-outputs $NANOCHAT_BASE_DIR/outputs.jsonl
python -m scripts.check_submission --submission $NANOCHAT_BASE_DIR/submission \
    --evaluation $NANOCHAT_BASE_DIR/evaluation.json --outputs $NANOCHAT_BASE_DIR/outputs.jsonl
