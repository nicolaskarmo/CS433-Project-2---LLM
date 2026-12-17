# Source from a runner to prepare the shared data and checkpoints. Pass "data" or
# "web" to stop before a pretraining stage that the ablation replaces.
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
mkdir -p "$NANOCHAT_BASE_DIR"

case "$NPROC" in 1|2|4|8|16) ;; *) echo "NPROC must divide 16" >&2; exit 2 ;; esac

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra "${GPU_EXTRA:-gpu}"
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [[ ${1:-} == "" && -f "$NANOCHAT_BASE_DIR/base_checkpoints/long/model_003072.pt" ]]; then
    return
fi
# Data and tokenizer
python -m scripts.prepare_data --config configs/data/calc_mask.json --num-workers="${SLURM_CPUS_PER_TASK:-8}"
if [ ! -f "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt" ]; then
    python -m scripts.tok_train
fi
if [[ ${1:-} == data ]]; then return; fi

# Pretraining on FineWeb, as in runs/baseline.sh
if [ ! -f "$NANOCHAT_BASE_DIR/base_checkpoints/web/model_002520.pt" ]; then
    $LAUNCH scripts.base_train $SEP \
        --depth=12 --max-seq-len=1024 --window-pattern=L \
        --mixture=configs/mixtures/baseline.json \
        --num-iterations=2520 \
        --device-batch-size=32 \
        --model-tag=web --run=$WANDB_RUN
fi
if [[ ${1:-} == web ]]; then return; fi

# Continue from the 2,520-step web checkpoint for 3,072 math/code updates.
$LAUNCH scripts.base_train $SEP \
    --init-from=web:2520 --max-seq-len=1024 --window-pattern=L \
    --mixture="finemath:0.6,codeparrot:0.4" --num-iterations=3072 --save-every=1536 \
    --batch-size=512 --device-batch-size=32 \
    --model-tag=long --run=$WANDB_RUN
