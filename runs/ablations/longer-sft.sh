#!/bin/bash
# =============================================================================
# Ablation: spend most of the unused budget on a longer first SFT stage.
#
# Changed from the full method (runs/experiment.sh): the first SFT stage runs 9,000 updates instead of 1,280, on the
# whole first shard of TinyGSM and the whole GSM8K-derived subset of MetaMathQA (configs/data/longer_sft.json) instead
# of 84,000 and 120,000 of their problems. GSM8K, MBPP, SmolTalk and Magicoder get twice the weight, so the 9,000
# updates stay within one pass. The second SFT stage and the code RL stage are the full method's.
# Training FLOPs: about 2.81e18 instead of 2.42e18.
#
#   bash runs/ablations/longer-sft.sh
# =============================================================================
set -e
source runs/ablations/setup.sh

python -m scripts.prepare_data --config configs/data/longer_sft.json --num-workers="${SLURM_CPUS_PER_TASK:-8}"
python -m scripts.prepare_data --rl

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=long --model-step=3072 --output-tag=longer-sft-parent \
    --mixture="gsm8k:32,mbpp:64,tinygsm_all:1,smoltalk:8,metamath_all:2,magicoder:6" --calc-mask=metamath_all,smoltalk \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=9000 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=longer-sft-parent --output-tag=longer-sft-sft \
    --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" --calc-mask=metamath120k \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_rl $SEP \
    --source=sft --model-tag=longer-sft-sft --model-step=1024 --output-tag=longer-sft \
    --math-tokens=0 --code-tokens=3e7 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model rl:longer-sft --output results/longer-sft.json
