#!/bin/bash
# =============================================================================
# Spend 4,992 updates on FineWeb and 2,031 on math/code. Compare both SFT
# variants on this checkpoint, then run code RL on the masked one.
#
#   bash runs/ablations/more-web.sh
# =============================================================================
set -e
source runs/ablations/setup.sh data

if [ ! -f "$NANOCHAT_BASE_DIR/base_checkpoints/more-web/model_002031.pt" ]; then
    $LAUNCH scripts.base_train $SEP \
        --depth=12 --max-seq-len=1024 --window-pattern=L \
        --mixture=configs/mixtures/baseline.json --num-iterations=4992 --save-every=1000 \
        --batch-size=512 --device-batch-size=32 --model-tag=web4992 --run=$WANDB_RUN

    $LAUNCH scripts.base_train $SEP \
        --init-from=web4992:4992 --max-seq-len=1024 --window-pattern=L \
        --mixture="finemath:0.6,codeparrot:0.4" --num-iterations=2031 --save-every=1000 \
        --batch-size=512 --device-batch-size=32 --model-tag=more-web --run=$WANDB_RUN
fi

# Unmasked SFT
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=more-web --model-step=2031 --output-tag=more-web-no-mask-parent \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=more-web-no-mask-parent --output-tag=more-web-no-mask \
    --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:more-web-no-mask --output results/more-web-no-mask.json

# Masked SFT
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=more-web --model-step=2031 --output-tag=more-web-mask-parent \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" --calc-mask=metamath120k,smoltalk \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=more-web-mask-parent --output-tag=more-web-mask \
    --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" --calc-mask=metamath120k \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:more-web-mask --output results/more-web-mask.json

# Code RL
python -m scripts.prepare_data --rl

$LAUNCH scripts.chat_rl $SEP \
    --source=sft --model-tag=more-web-mask --model-step=1024 --output-tag=more-web-rl \
    --math-tokens=0 --code-tokens=3e7 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model rl:more-web-rl --output results/more-web-rl.json
