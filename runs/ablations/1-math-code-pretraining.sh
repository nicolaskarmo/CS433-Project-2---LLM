#!/bin/bash
# =============================================================================
# Ladder step 1: the baseline + math/code pretraining.
#
# Changed from step 0 (runs/baseline.sh): after FineWeb, pretraining continues for 3,072 updates on 60% FineMath and
# 40% CodeParrot (runs/ablations/setup.sh). The SFT is the baseline's.
#
#   bash runs/ablations/1-math-code-pretraining.sh
# =============================================================================
set -e
source runs/ablations/setup.sh

# The baseline's 21K TinyGSM problems (our recipe uses 84K)
python -m scripts.prepare_data --config configs/data/baseline.json --only tinygsm

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=long --model-step=3072 --output-tag=step-1 \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=32 \
    --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:step-1 --output results/step-1.json
