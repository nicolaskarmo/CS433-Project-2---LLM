#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: our EXPERIMENT RUNNER. It rebuilds the submitted model from scratch.
#
#   tokenizer (FineWeb)  ->  pretrain d12 on FineWeb, then on FineMath + CodeParrot (2.27e18 FLOPs)
#   ->  two SFT stages with the calculator mask (0.12e18)  ->  fixed RL stage on code problems (0.03e18)  ->  greedy decoding
#
# Total: 81% of the 3e18 FLOP budget. Validation score: 44.61 on average over three runs (43.19 to 45.62).
# Calculator mask (scripts/calc_mask.py): no loss on the number that a MetaMathQA or SmolTalk answer writes after '=',
# so these answers no longer teach the model to type a result where GSM8K's answers call the calculator.
#
#   bash runs/experiment.sh                       # 1 GPU, as measured (more GPUs change the SFT packing)
#   NPROC=4 bash runs/experiment.sh               # 4 GPUs on one node
#   WANDB_RUN=experiment bash runs/experiment.sh  # with wandb logging (run `wandb login` first)
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
mkdir -p "$NANOCHAT_BASE_DIR"

case "$NPROC" in 1|2|4|8|16) ;; *) echo "NPROC must divide 16" >&2; exit 2 ;; esac
[[ -z "$(ls -A "$NANOCHAT_BASE_DIR")" ]] || { echo "Use a fresh NANOCHAT_BASE_DIR" >&2; exit 1; }

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra "${GPU_EXTRA:-gpu}"
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# -----------------------------------------------------------------------------
# Data, built with the standard pipeline (dedup + decontamination + manifests), see configs/data/calc_mask.json:
# pretraining: FineWeb web text. d12 at a 12:1 data:param ratio trains on ~1.3B tokens; the packing crops ~35% of
# tokens, so we need ~2B tokens of documents ~ 4 shards (~0.7B tokens and ~2GB each).
# Continued pretraining uses five FineMath shards and four CodeParrot shards.
# SFT: GSM8K-train, MBPP (non-test splits), up to 84K TinyGSM, 46K SmolTalk and 120K MetaMathQA documents, and Magicoder.
python -m scripts.prepare_data --config configs/data/calc_mask.json --num-workers="${SLURM_CPUS_PER_TASK:-8}"
# The fixed RL problems (nanochat/rl.py). Code RL uses TinyGSM and MBPP.
python -m scripts.prepare_data --rl

# Tokenizer: the fixed one (BPE, 32K vocab, ~2B characters of fineweb), the same for every team (CPU, free)
python -m scripts.tok_train

# -----------------------------------------------------------------------------
# Pretraining: d12 (110M scaling params), context 1024, nanochat's compute-optimal 12 tokens/param
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/baseline.json \
    --num-iterations=2520 \
    --device-batch-size=32 \
    --model-tag=web --run=$WANDB_RUN

# Continue from the 2,520-step web checkpoint for 3,072 math/code updates.
$LAUNCH scripts.base_train $SEP \
    --init-from=web:2520 --max-seq-len=1024 --window-pattern=L \
    --mixture="finemath:0.6,codeparrot:0.4" --num-iterations=3072 --save-every=1536 \
    --batch-size=512 --device-batch-size=32 \
    --model-tag=long --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# SFT on a broad mixture, then on one weighted towards GSM8K and MBPP. Both stages use the calculator mask.
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=long --model-step=3072 --output-tag=calc-parent \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" --calc-mask=metamath120k,smoltalk \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=calc-parent --output-tag=calc-mask \
    --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" --calc-mask=metamath120k \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# RL (fixed; we choose only the token budgets): 3e7 tokens on code problems, none on math problems
$LAUNCH scripts.chat_rl $SEP \
    --source=sft --model-tag=calc-mask --model-step=1024 --output-tag=rl \
    --math-tokens=0 --code-tokens=3e7 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Package the last RL step, score the package with the official evaluation and check it against this recipe
python -m scripts.make_submission --model rl:rl --runner runs/experiment.sh \
    --data-card=configs/data/calc_mask_card.json --out "$NANOCHAT_BASE_DIR/submission"
python -m scripts.evaluate --submission "$NANOCHAT_BASE_DIR/submission" \
    --output "$NANOCHAT_BASE_DIR/evaluation.json" --save-outputs "$NANOCHAT_BASE_DIR/outputs.jsonl"
python -m scripts.check_submission --submission "$NANOCHAT_BASE_DIR/submission" \
    --evaluation "$NANOCHAT_BASE_DIR/evaluation.json" --outputs "$NANOCHAT_BASE_DIR/outputs.jsonl"
