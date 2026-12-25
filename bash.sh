#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TASK="${TASK:-a}"
EPOCHS="${EPOCHS:-5}"
SHARD_SIZE="${SHARD_SIZE:-2000}"
BATCH_SIZE="${BATCH_SIZE:-64}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
VAL_EVERY_N_SHARDS="${VAL_EVERY_N_SHARDS:-5}"
VAL_SAMPLES="${VAL_SAMPLES:-5000}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$SCRIPT_DIR/checkpoints}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"
TMP_HF_CACHE="${TMP_HF_CACHE:-$SCRIPT_DIR/tmp_hf_cache}"

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --hf-token)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] --hf-token requires a value." >&2
                exit 1
            fi
            export HF_TOKEN="$2"
            shift 2
            ;;
        --hf-token=*)
            export HF_TOKEN="${1#*=}"
            shift
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

cleanup() {
    if [[ -d "$TMP_HF_CACHE" ]]; then
        echo "[CLEANUP] Removing temporary Hugging Face cache: $TMP_HF_CACHE"
        rm -rf "$TMP_HF_CACHE"
    fi
}
trap cleanup EXIT

echo "=== SemEval-2026 Task 13 (Task A | GraphV1EmbLarge) Streaming Trainer ==="

# 1. Verify codebase files and create required folders
REQUIRED_FILES=(
    "$SCRIPT_DIR/requirements.txt"
    "$SCRIPT_DIR/src/__init__.py"
    "$SCRIPT_DIR/src/config.py"
    "$SCRIPT_DIR/src/parser.py"
    "$SCRIPT_DIR/src/model.py"
    "$SCRIPT_DIR/src/streaming.py"
    "$SCRIPT_DIR/src/checkpoint.py"
    "$SCRIPT_DIR/src/train.py"
)

for f in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "$f" ]]; then
        echo "[ERROR] Missing required file: $f" >&2
        exit 1
    fi
done

mkdir -p "$CHECKPOINT_DIR" "$LOG_DIR" "$TMP_HF_CACHE"
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 not found in PATH." >&2
    exit 1
fi

# 2. Install needed dependencies (preserve pre-installed CUDA PyTorch if present)
echo "[SETUP] Checking Python dependencies..."
if ! python3 -c "import torch" >/dev/null 2>&1; then
    echo "[SETUP] Installing torch..."
    python3 -m pip install -q torch
else
    python3 -c "import torch; print(f'[SETUP] Using existing torch {torch.__version__} (cuda={torch.cuda.is_available()})')"
fi

echo "[SETUP] Installing/verifying requirements..."
python3 -m pip install -q -r "$SCRIPT_DIR/requirements.txt"

# Preserve any pre-existing HF login token before isolating HF caches into TMP_HF_CACHE
if [[ -z "${HF_TOKEN:-}" ]] && [[ -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
    CACHED_TOKEN=$(python3 -c "from huggingface_hub import get_token; print(get_token() or '')" 2>/dev/null || true)
    if [[ -n "$CACHED_TOKEN" ]]; then
        export HF_TOKEN="$CACHED_TOKEN"
    elif [[ -t 0 ]]; then
        read -r -s -p "Enter Hugging Face token (press Enter to try unauthenticated streaming): " INPUT_HF_TOKEN
        echo ""
        if [[ -n "$INPUT_HF_TOKEN" ]]; then
            export HF_TOKEN="$INPUT_HF_TOKEN"
        fi
    fi
fi

export HF_HOME="$TMP_HF_CACHE"
export HF_DATASETS_CACHE="$TMP_HF_CACHE/datasets"
export HF_HUB_CACHE="$TMP_HF_CACHE/hub"

echo "[VERIFY] Verifying Hugging Face streaming access for Task $TASK..."
python3 -m src.streaming --verify-only --task "$TASK"

# 4. Inspect existing latest shard & best-accuracy model checkpoints
echo "[CHECKPOINT] Inspecting $CHECKPOINT_DIR..."
python3 -m src.train --inspect-only --checkpoint-dir "$CHECKPOINT_DIR"

# 5. Launch or resume sharded streaming training
echo "[TRAIN] Starting / resuming training..."
python3 -u -m src.train \
    --task "$TASK" \
    --epochs "$EPOCHS" \
    --shard-size "$SHARD_SIZE" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum-steps "$GRAD_ACCUM_STEPS" \
    --val-every-n-shards "$VAL_EVERY_N_SHARDS" \
    --val-samples "$VAL_SAMPLES" \
    --checkpoint-dir "$CHECKPOINT_DIR" \
    --log-dir "$LOG_DIR" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
