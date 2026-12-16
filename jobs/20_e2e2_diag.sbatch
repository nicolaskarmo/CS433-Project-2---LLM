#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
set -e; cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/e2e22 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
python -m scripts.evaluate --model sft:calc-mask --output results/e2e2_cm.json
python jobs/replay.py sft:calc-mask results/replay/e2e2_cm.jsonl
python jobs/replay.py rl:rl results/replay/e2e2_rl.jsonl
python jobs/replay_summary.py
