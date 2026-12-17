#!/bin/bash
# =============================================================================
# Ablation: web text instead of math/code text in the second pretraining phase.
#
# Changed from ladder step 4 (4-calculator-mask.sh): the 3,072 updates after the 2,520-step web checkpoint continue on
# FineWeb instead of 60% FineMath and 40% CodeParrot. Same updates, batch and FLOPs, so the comparison with step 4
# separates the data from the compute. The web reader restarts, so this rereads the FineWeb shards of the web phase
# (the math/code phase also repeats its shards, about three and two times). Both SFT stages are step 4's.
#
#   bash runs/ablations/web-pretraining.sh
# =============================================================================
set -e
source runs/ablations/setup.sh web

if [ ! -f "$NANOCHAT_BASE_DIR/base_checkpoints/web-long/model_003072.pt" ]; then
    $LAUNCH scripts.base_train $SEP \
        --init-from=web:2520 --max-seq-len=1024 --window-pattern=L \
        --mixture=configs/mixtures/baseline.json --num-iterations=3072 --save-every=1536 \
        --batch-size=512 --device-batch-size=32 \
        --model-tag=web-long --run=$WANDB_RUN
fi

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=web-long --model-step=3072 --output-tag=web-pretraining-parent \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" --calc-mask=metamath120k,smoltalk \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=web-pretraining-parent --output-tag=web-pretraining \
    --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" --calc-mask=metamath120k \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:web-pretraining --output results/web-pretraining.json
