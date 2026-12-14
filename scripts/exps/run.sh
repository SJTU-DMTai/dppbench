  #!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

DATA_DIR="${DATA_DIR:-/mnt/sdb/dengjiale/dppbench/data}"
QWEN3="${QWEN3:-/mnt/sdb/dengjiale/dppbench/llm_ckpt/Qwen3-8B}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/sdb/jiaqinyi/dppbench/output/exps1_12_9}"
LOG_ROOT="${LOG_ROOT:-logs/exp1_12_9_llmautodp}"
PYTHON="${PYTHON:-python}"

export DPPBENCH_YELP_SIDE_TABLE_SCOPE=full
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DPPBENCH_SEARCH_SNAPSHOT_DIR=/mnt/sdb/jiaqinyi/dppbench/tmp/search_snapshots

command=(
  "$PYTHON" -u scripts/exps/run_llm_all_tasks.py
  --methods LLM-AutoDP-Adapted
  --llm-quantization fp8
  --gpus 0
  --seeds 42 43 44
  --data_dir "$DATA_DIR"
  --qwen3_model_path "$QWEN3"
  --max_pipeline_len 10
  --max_evaluations 1000
  --max_llm_calls 100
  --task_memory_mb yelp=229376 
  --small_n 3000
  --append
  --output_dir "$OUTPUT_ROOT/exp1_1_cost_effectiveness"
  --log_dir "$LOG_ROOT"
  "$@"
)

for arg in "$@"; do
  if [[ "$arg" == --dry_run ]]; then
    exec "${command[@]}"
  fi
done

"$PYTHON" -c 'from xgrammar.contrib.hf import LogitsProcessor'
mkdir -p "$LOG_ROOT"
"${command[@]}" 2>&1 | tee -a "$LOG_ROOT/launcher_llmautodp.log"