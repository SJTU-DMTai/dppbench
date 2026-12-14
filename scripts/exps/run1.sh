#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

DATA_DIR="${DATA_DIR:-/mnt/sdb/dengjiale/dppbench/data}"
DELIVERY="${DELIVERY:-/mnt/sdb/jiaqinyi/ckpts/pretrained_delivery_20261102_relocated}"
QWEN3="${QWEN3:-/mnt/sdb/dengjiale/dppbench/llm_ckpt/Qwen3-8B}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/sdb/jiaqinyi/dppbench/output/exps1_12_1}"
LOG_ROOT="${LOG_ROOT:-logs/exp1_12_1_llm}"
PYTHON="${PYTHON:-python}"

export DPPBENCH_YELP_SIDE_TABLE_SCOPE=full
export DPPBENCH_SEARCH_SNAPSHOT_DIR=/mnt/sdb/jiaqinyi/dppbench/tmp/search_snapshots

command=("$PYTHON" -u scripts/exps/run_llm_all_tasks.py
  --methods CtxPipe \
  --gpus 1 \
  --seeds 43 44 \
  --data_dir "$DATA_DIR" \
  --qwen3_model_path "$QWEN3" \
  --pretrained_dir "$DELIVERY" \
  --flow_pretrained_dir "$DELIVERY" \
  --training_mode finetune \
  --finetune_frames 2000 \
  --finetune_epochs 2 \
  --task_memory_mb yelp=229376 \
  --tasks yelp \
  --append \
  --output_dir "$OUTPUT_ROOT/exp1_1_cost_effectiveness" \
  --log_dir "$LOG_ROOT" \
  "$@")

for arg in "$@"; do
  if [[ "$arg" == --dry_run ]]; then
    exec "${command[@]}"
  fi
done

mkdir -p "$LOG_ROOT"
"${command[@]}" 2>&1 | tee -a "$LOG_ROOT/launcher.log"
