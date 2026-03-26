#!/bin/bash
#SBATCH --job-name=babel_nllb33b_templates
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/%x-%j.out

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  REPO_ROOT="$SLURM_SUBMIT_DIR"
else
  REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
fi

cd "$REPO_ROOT"

export HF_HOME="${HF_HOME:-/scratch/$USER/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TEMPLATES_PATH="${TEMPLATES_PATH:-prompts/templates.yaml}"
MODEL_ID="${MODEL_ID:-facebook/nllb-200-3.3B}"
LIMIT_LANGUAGES="${LIMIT_LANGUAGES:-0}"
BATCH_SIZE="${BATCH_SIZE:-5}"
SAVE_EVERY="${SAVE_EVERY:-10}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
FORCE_REGENERATE="${FORCE_REGENERATE:-1}"

cmd=(
  "$PYTHON_BIN" scripts/generate_translated_templates.py
  --templates-path "$TEMPLATES_PATH"
  --local-model "$MODEL_ID"
  --cache-dir "$HF_HOME"
  --device cuda
  --batch-size "$BATCH_SIZE"
  --save-every "$SAVE_EVERY"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --attn-implementation "$ATTN_IMPL"
  --allow-model-download
)

if [[ "$FORCE_REGENERATE" == "1" ]]; then
  cmd+=(--force)
fi

if [[ "$LIMIT_LANGUAGES" != "0" ]]; then
  cmd+=(--limit-languages "$LIMIT_LANGUAGES")
fi

printf 'Running command:\n%s\n' "${cmd[*]}"
"${cmd[@]}"
