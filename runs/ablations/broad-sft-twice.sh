#!/bin/bash
# =============================================================================
# Ablation: the broad mixture in both SFT stages.
#
# Changed from ladder step 4 (4-calculator-mask.sh): the second stage keeps the first stage's broad mixture instead of
# shifting towards GSM8K and MBPP. It lists the sources in reverse order, which gives the same weights a different
# shuffle, so the second stage does not replay the first stage's order. Same updates, learning rates and FLOPs.
#
#   bash runs/ablations/broad-sft-twice.sh
# =============================================================================
set -e
source runs/ablations/setup.sh

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=long --model-step=3072 --output-tag=broad-sft-twice-parent \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" --calc-mask=metamath120k,smoltalk \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=broad-sft-twice-parent --output-tag=broad-sft-twice \
    --mixture="magicoder:3,metamath120k:2,smoltalk:4,tinygsm_wide:4,mbpp:32,gsm8k:16" --calc-mask=metamath120k,smoltalk \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:broad-sft-twice --output results/broad-sft-twice.json
