#!/bin/bash
# =============================================================================
# CS-433 calculator-mask ablation: no mask (the control).
#   bash runs/ablations/no-mask.sh
# The final recipe (runs/experiment.sh) without --calc-mask: both SFT stages train on every assistant token.
# Measured: 28.50%, 28.09% and 26.53% (evaluations/no-mask-1, -2, -3).
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:?Set a private run directory}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
NAME=no-mask
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse the base checkpoints web:2520 and long:3072 (data, tokenizer, pretraining skipped)
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra "${GPU_EXTRA:-gpu}"
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

OUT="$NANOCHAT_BASE_DIR/results/$NAME"
mkdir -p "$NANOCHAT_BASE_DIR/base_checkpoints" "$NANOCHAT_BASE_DIR/results"
mkdir "$OUT"

if [ -z "$SKIP_PRETRAIN" ] && [ -z "${SKIP_DATA:-}" ]; then
# -----------------------------------------------------------------------------
# Data (standard pipeline, configs/data/calc_mask.json) and the fixed FineWeb tokenizer
python -m scripts.prepare_data --config configs/data/calc_mask.json --num-workers="${SLURM_CPUS_PER_TASK:-8}"
python -m scripts.tok_train
fi

if [ -z "$SKIP_PRETRAIN" ]; then
mkdir "$NANOCHAT_BASE_DIR/base_checkpoints/web" "$NANOCHAT_BASE_DIR/base_checkpoints/long"
# -----------------------------------------------------------------------------
# Pretraining: d12 on FineWeb, then 3,072 math/code updates (as in runs/experiment.sh)
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/baseline.json \
    --num-iterations=2520 \
    --device-batch-size=32 \
    --model-tag=web --run=$WANDB_RUN
$LAUNCH scripts.base_train $SEP \
    --init-from="web:2520" --max-seq-len=1024 --window-pattern=L \
    --mixture="finemath:0.6,codeparrot:0.4" --num-iterations=3072 --save-every=1536 \
    --batch-size=512 --device-batch-size=32 \
    --model-tag=long --run=$WANDB_RUN
fi

# -----------------------------------------------------------------------------
# SFT: the final recipe's two stages, without the mask
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=long --model-step=3072 --output-tag=$NAME-parent \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN
$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=$NAME-parent --output-tag=$NAME \
    --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding), then check the lineage, mask, FLOPs and predictions
$LAUNCH scripts.evaluate $SEP --model sft:$NAME --output "$OUT/evaluation.json" --save-outputs="$OUT/outputs.jsonl"
python -m scripts.verify_ablation "$NAME"
