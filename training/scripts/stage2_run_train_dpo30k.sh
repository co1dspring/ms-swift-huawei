#!/usr/bin/env bash
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
MODELS_DIR="${MODELS_DIR:-$PROJECT_ROOT/models}"
BASE_MODEL="${BASE_MODEL:-$MODELS_DIR/Qwen3.5-4B}"
SWIFT_BIN="${SWIFT_BIN:-swift}"
mkdir -p "$(dirname "${LOG_FILE:-$PROJECT_ROOT/outputs/train.log}")"
cd "$PROJECT_ROOT" || exit 1
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export MASTER_PORT="${MASTER_PORT:-31615}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATASET="${DATASET:-$PROJECT_ROOT/training_data/dpo_30k_configB.jsonl}"
OUTPUT_DIR="${OLD_DPO_OUTPUT_DIR:-$PROJECT_ROOT/outputs/old_30k_dpo_lr1e4}"
LOG_FILE="${LOG_FILE:-$OUTPUT_DIR/train.log}"
mkdir -p "$OUTPUT_DIR" "$(dirname "$LOG_FILE")"
"$SWIFT_BIN" rlhf \
  --rlhf_type dpo \
  --model "$BASE_MODEL" \
  --dataset "$DATASET" \
  --attn_impl flash_attn \
  --tuner_type lora --lora_rank 8 --lora_alpha 32 --lora_dropout 0.05 --target_modules all-linear \
  --torch_dtype bfloat16 --bf16 true \
  --freeze_llm false --freeze_vit true --freeze_aligner true \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 4 \
  --learning_rate 1e-4 --beta 0.1 --loss_type sigmoid --label_smoothing 0 \
  --max_length 32768 --truncation_strategy right \
  --gradient_checkpointing true \
  --logging_steps 1 \
  --save_strategy steps --save_steps 156 --save_total_limit 20 --save_only_model true \
  --dataset_num_proc 8 --dataloader_num_workers 4 \
  --seed 42 \
  --output_dir "$OUTPUT_DIR" \
  > "$LOG_FILE" 2>&1
rc=$?
echo "$rc"
exit "$rc"
