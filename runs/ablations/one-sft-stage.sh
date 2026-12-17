#!/bin/bash
# =============================================================================
# Ablation: one SFT stage instead of two.
#
# Changed from ladder step 4 (4-calculator-mask.sh): one stage of 2,304 updates (1,280 + 1,024) over the union of both
# stages' data, instead of a broad stage followed by a focused one. The weights are the sums of the two stages' weights,
# so each source's share of the pool is close to its average share over the two stages. The first stage's learning
# rate schedule (initial fraction 0.8) runs over all 2,304 updates. Same updates and FLOPs as step 4.
#
#   bash runs/ablations/one-sft-stage.sh
# =============================================================================
set -e
source runs/ablations/setup.sh

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=long --model-step=3072 --output-tag=one-sft-stage \
    --mixture="gsm8k:80,mbpp:160,tinygsm_wide:7,smoltalk:4,metamath120k:3,magicoder:4" --calc-mask=metamath120k,smoltalk \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=2304 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:one-sft-stage --output results/one-sft-stage.json
