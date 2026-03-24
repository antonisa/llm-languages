#!/bin/bash
#SBATCH --job-name=babel_template_qe
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/%x-%j.out

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$REPO_ROOT"
mkdir -p slurm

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
export HUGGINGFACEHUB_API_TOKEN="${HUGGINGFACEHUB_API_TOKEN:-${HF_TOKEN:-}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
LEGACY_TEMPLATES="${LEGACY_TEMPLATES:-prompts/archive/templates_nllb600m_legacy_20260323.yaml}"
CURRENT_TEMPLATES="${CURRENT_TEMPLATES:-prompts/templates.yaml}"
OUT_DIR="${OUT_DIR:-results/analysis/template_translation_qe}"
MODEL_ID="${MODEL_ID:-Unbabel/wmt22-cometkiwi-da}"
LIMIT_LANGUAGES="${LIMIT_LANGUAGES:-0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
ALLOW_MODEL_DOWNLOAD="${ALLOW_MODEL_DOWNLOAD:-1}"

cmd=(
  "$PYTHON_BIN" scripts/score_template_translations_cometkiwi.py
  --legacy-templates "$LEGACY_TEMPLATES"
  --current-templates "$CURRENT_TEMPLATES"
  --out-dir "$OUT_DIR"
  --model "$MODEL_ID"
  --batch-size "$BATCH_SIZE"
  --gpus 1
  --cache-dir "$HF_HOME"
)

if [[ "$ALLOW_MODEL_DOWNLOAD" == "1" ]]; then
  cmd+=(--allow-model-download)
fi

if [[ "$LIMIT_LANGUAGES" != "0" ]]; then
  cmd+=(--limit-languages "$LIMIT_LANGUAGES")
fi

printf 'Running command:\n%s\n' "${cmd[*]}"
"${cmd[@]}"
