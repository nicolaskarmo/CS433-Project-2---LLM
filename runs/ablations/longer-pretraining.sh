#!/bin/bash
# =============================================================================
# Ablation: spend most of the unused budget on longer math/code pretraining.
#
# Changed from the full method (runs/experiment.sh): the math/code phase after the 2,520-step web checkpoint runs 4,480
# updates instead of 3,072, on 24 FineMath and 10 CodeParrot shards instead of 5 and 4 (configs/data/longer_pretraining.json),
# so it repeats documents less. Same 60/40 mixture and batch. Both SFT stages and the code RL stage are the full method's.
# Training FLOPs: about 2.99e18 instead of 2.42e18.
#
#   bash runs/ablations/longer-pretraining.sh
# =============================================================================
set -e
source runs/ablations/setup.sh web

python -m scripts.prepare_data --config configs/data/longer_pretraining.json --num-workers="${SLURM_CPUS_PER_TASK:-8}"
python -m scripts.prepare_data --rl

if [ ! -f "$NANOCHAT_BASE_DIR/base_checkpoints/longer/model_004480.pt" ]; then
    $LAUNCH scripts.base_train $SEP \
        --init-from=web:2520 --max-seq-len=1024 --window-pattern=L \
        --mixture="finemath_more:0.6,codeparrot_more:0.4" --num-iterations=4480 --save-every=2240 \
        --batch-size=512 --device-batch-size=32 \
        --model-tag=longer --run=$WANDB_RUN
fi

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=longer --model-step=4480 --output-tag=longer-pretraining-parent \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" --calc-mask=metamath120k,smoltalk \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=longer-pretraining-parent --output-tag=longer-pretraining-sft \
    --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" --calc-mask=metamath120k \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:longer-pretraining-sft --output results/longer-pretraining-sft.json

$LAUNCH scripts.chat_rl $SEP \
    --source=sft --model-tag=longer-pretraining-sft --model-step=1024 --output-tag=longer-pretraining \
    --math-tokens=0 --code-tokens=3e7 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model rl:longer-pretraining --output results/longer-pretraining.json
