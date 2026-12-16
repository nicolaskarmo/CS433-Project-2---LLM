#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -e; cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/linked PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
mkdir -p results/replay
for spec in rl:nm-rl-a rl:nm-rl-b rl:nm-rl-c sft:nk_cur95_nm sft:nk_cur95_cm rl:nk_cur95_cm_rl; do
  python jobs/replay.py "$spec" "results/replay/${spec#*:}.jsonl"
done
python jobs/replay_summary.py
