#!/bin/bash
# Submit with account/qos flags at invocation time, for example:
# sbatch --account=aanastasopoulos scripts/s21_run_probe_shard.sbatch
#
# Override runtime params with env vars, for example:
# sbatch --account=aanastasopoulos \
#   --export=ALL,PROVIDER=openai,MODEL=gpt-4.1-mini,RUN_ID=partb_203_1,TASKS=translation_to_en,translation_from_en,polywrite,SHARD_COUNT=8,SHARD_INDEX=0,MAX_CONCURRENCY=16 \
#   scripts/s21_run_probe_shard.sbatch

#SBATCH --job-name=babel_probe
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/%x-%j.out

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}}"

cd "$REPO_ROOT"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

export HF_HOME="${HF_HOME:-/scratch/$USER/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PROVIDER="${PROVIDER:-openai}"
MODEL="${MODEL:-gpt-4.1-mini}"
RUN_ID="${RUN_ID:-translated_inventory_run}"
LANGUAGE_MODE="${LANGUAGE_MODE:-translated_inventory}"
TASKS="${TASKS:-translation_to_en,translation_from_en,short_story,teacher_conversation,code_generation,polywrite,lang_id,language_self_report}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
MAX_TOKENS="${MAX_TOKENS:-512}"
TEMPERATURE="${TEMPERATURE:-0}"
SHARD_COUNT="${SHARD_COUNT:-1}"
SHARD_INDEX="${SHARD_INDEX:-0}"
RESUME="${RESUME:-1}"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
POLYWRITE_SAMPLE_CSV="${POLYWRITE_SAMPLE_CSV:-}"

cmd=(
  "$PYTHON_BIN" scripts/s03_run_probe.py
  --provider "$PROVIDER"
  --model "$MODEL"
  --language-mode "$LANGUAGE_MODE"
  --tasks "$TASKS"
  --run-id "$RUN_ID"
  --max-concurrency "$MAX_CONCURRENCY"
  --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE"
  --shard-count "$SHARD_COUNT"
  --shard-index "$SHARD_INDEX"
)

if [[ "$RESUME" == "1" ]]; then
  cmd+=(--resume)
fi

if [[ "$PROVIDER" == "huggingface" ]]; then
  cmd+=(
    --hf-cache-dir "${HF_CACHE_DIR:-$HF_HOME}"
    --hf-offload-dir "${HF_OFFLOAD_DIR:-$HF_HOME/offload}"
  )
  if [[ "${HF_LOAD_IN_8BIT:-0}" == "1" ]]; then
    cmd+=(--hf-load-in-8bit)
  fi
  if [[ "${HF_ENABLE_CPU_OFFLOAD:-0}" == "1" ]]; then
    cmd+=(--hf-enable-cpu-offload)
  fi
  if [[ -n "${HF_GPU_MAX_MEMORY:-}" ]]; then
    cmd+=(--hf-gpu-max-memory "$HF_GPU_MAX_MEMORY")
  fi
  if [[ -n "${HF_CPU_MAX_MEMORY:-}" ]]; then
    cmd+=(--hf-cpu-max-memory "$HF_CPU_MAX_MEMORY")
  fi
fi

if [[ -n "$POLYWRITE_SAMPLE_CSV" ]]; then
  cmd+=(--polywrite-sample-csv "$POLYWRITE_SAMPLE_CSV")
fi

printf 'Running command:\n%s\n' "${cmd[*]}"
"${cmd[@]}"
