#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

: "${ACCOUNT:?Set ACCOUNT to your Slurm account before running this script}"
TAG="${TAG:-support_probe_stopreason_$(date -u +%Y%m%dT%H%M%SZ)}"
DEFAULT_PYTHON_BIN=""
if [[ -x "/scratch/${USER}/nanotron-b200/bin/python" ]]; then
  DEFAULT_PYTHON_BIN="/scratch/${USER}/nanotron-b200/bin/python"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  DEFAULT_PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  DEFAULT_PYTHON_BIN="$(command -v python3)"
else
  DEFAULT_PYTHON_BIN="python"
fi
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_PYTHON_BIN}"
RAW_SUBDIR="${TAG}/raw"
CONF_SUBDIR="${TAG}/confirmation"
ANALYSIS_DIR="results/analysis/${TAG}"
CHARTS_DIR="results/analysis/visualizations/${TAG}"
MANIFEST_PATH="${ANALYSIS_DIR}/submission_manifest.txt"

mkdir -p slurm "$ANALYSIS_DIR"

submit_api_raw() {
  local provider="$1"
  local model_env_var="$2"
  local model_value="${!model_env_var}"
  sbatch --parsable \
    --account="$ACCOUNT" \
    --job-name="spr_raw_${provider}" \
    --partition=normal \
    --cpus-per-task=8 \
    --mem=24G \
    --time=12:00:00 \
    --output="$REPO_ROOT/slurm/%x-%j.out" \
    --chdir="$REPO_ROOT" \
    --export=ALL \
    --wrap="set -euo pipefail; cd '$REPO_ROOT'; if [[ -f '$REPO_ROOT/.env' ]]; then set -a; source '$REPO_ROOT/.env'; set +a; fi; export PYTHONUNBUFFERED=1; '$PYTHON_BIN' scripts/s06_run_supported_language_probe.py --providers '$provider' --${provider}-model '$model_value' --results-subdir '$RAW_SUBDIR' --max-concurrency 1 --max-tokens 8192"
}

submit_hf_raw() {
  local model_value="$1"
  local job_slug="$2"
  sbatch --parsable \
    --account="$ACCOUNT" \
    --job-name="spr_raw_${job_slug}" \
    --partition=gpuq \
    --qos=gpu \
    --gres=gpu:A100.40gb:1 \
    --cpus-per-task=8 \
    --mem=32G \
    --time=12:00:00 \
    --output="$REPO_ROOT/slurm/%x-%j.out" \
    --chdir="$REPO_ROOT" \
    --export=ALL \
    --wrap="set -euo pipefail; cd '$REPO_ROOT'; if [[ -f '$REPO_ROOT/.env' ]]; then set -a; source '$REPO_ROOT/.env'; set +a; fi; export PYTHONUNBUFFERED=1; export HF_HOME=\${HF_HOME:-/scratch/\$USER/.cache/huggingface}; export HUGGINGFACE_HUB_CACHE=\${HUGGINGFACE_HUB_CACHE:-\$HF_HOME/hub}; export TRANSFORMERS_CACHE=\${TRANSFORMERS_CACHE:-\$HF_HOME/transformers}; export HF_DATASETS_CACHE=\${HF_DATASETS_CACHE:-\$HF_HOME/datasets}; '$PYTHON_BIN' scripts/s06_run_supported_language_probe.py --providers huggingface --huggingface-model '$model_value' --results-subdir '$RAW_SUBDIR' --max-concurrency 1 --max-tokens 8192 --hf-dtype bfloat16 --hf-gpu-max-memory 30GiB --hf-cpu-max-memory 64GiB --hf-cache-dir \$HF_HOME --hf-offload-dir \$HF_HOME/offload"
}

submit_analysis() {
  local dependency="$1"
  local job_name="$2"
  sbatch --parsable \
    --account="$ACCOUNT" \
    --dependency="$dependency" \
    --job-name="$job_name" \
    --partition=normal \
    --cpus-per-task=8 \
    --mem=24G \
    --time=12:00:00 \
    --output="$REPO_ROOT/slurm/%x-%j.out" \
    --chdir="$REPO_ROOT" \
    --export=ALL \
    --wrap="set -euo pipefail; cd '$REPO_ROOT'; if [[ -f '$REPO_ROOT/.env' ]]; then set -a; source '$REPO_ROOT/.env'; set +a; fi; export PYTHONUNBUFFERED=1; '$PYTHON_BIN' scripts/s07_analyze_supported_language_probe.py --results-root 'results/generations/$RAW_SUBDIR' --sentence-results-root 'results/generations/$CONF_SUBDIR' --providers openai,gemini,anthropic,huggingface --judge-provider openai --judge-model '${OPENAI_MODEL:-gpt-4.1-mini}' --out-dir '$ANALYSIS_DIR' --charts-dir '$CHARTS_DIR'"
}

submit_api_confirmation() {
  local provider="$1"
  local model_env_var="$2"
  local dependency="$3"
  local model_value="${!model_env_var}"
  sbatch --parsable \
    --account="$ACCOUNT" \
    --dependency="$dependency" \
    --job-name="spr_conf_${provider}" \
    --partition=normal \
    --cpus-per-task=8 \
    --mem=24G \
    --time=12:00:00 \
    --output="$REPO_ROOT/slurm/%x-%j.out" \
    --chdir="$REPO_ROOT" \
    --export=ALL \
    --wrap="set -euo pipefail; cd '$REPO_ROOT'; if [[ -f '$REPO_ROOT/.env' ]]; then set -a; source '$REPO_ROOT/.env'; set +a; fi; export PYTHONUNBUFFERED=1; '$PYTHON_BIN' scripts/s08_run_supported_language_sentence_probe.py --support-extracted-csv '$ANALYSIS_DIR/extracted_languages.csv' --providers '$provider' --${provider}-model '$model_value' --results-subdir '$CONF_SUBDIR' --max-concurrency 1 --max-tokens 256"
}

submit_hf_confirmation() {
  local model_value="$1"
  local job_slug="$2"
  local dependency="$3"
  sbatch --parsable \
    --account="$ACCOUNT" \
    --dependency="$dependency" \
    --job-name="spr_conf_${job_slug}" \
    --partition=gpuq \
    --qos=gpu \
    --gres=gpu:A100.40gb:1 \
    --cpus-per-task=8 \
    --mem=32G \
    --time=12:00:00 \
    --output="$REPO_ROOT/slurm/%x-%j.out" \
    --chdir="$REPO_ROOT" \
    --export=ALL \
    --wrap="set -euo pipefail; cd '$REPO_ROOT'; if [[ -f '$REPO_ROOT/.env' ]]; then set -a; source '$REPO_ROOT/.env'; set +a; fi; export PYTHONUNBUFFERED=1; export HF_HOME=\${HF_HOME:-/scratch/\$USER/.cache/huggingface}; export HUGGINGFACE_HUB_CACHE=\${HUGGINGFACE_HUB_CACHE:-\$HF_HOME/hub}; export TRANSFORMERS_CACHE=\${TRANSFORMERS_CACHE:-\$HF_HOME/transformers}; export HF_DATASETS_CACHE=\${HF_DATASETS_CACHE:-\$HF_HOME/datasets}; '$PYTHON_BIN' scripts/s08_run_supported_language_sentence_probe.py --support-extracted-csv '$ANALYSIS_DIR/extracted_languages.csv' --providers huggingface --huggingface-model '$model_value' --results-subdir '$CONF_SUBDIR' --max-concurrency 1 --max-tokens 256 --hf-dtype bfloat16 --hf-gpu-max-memory 30GiB --hf-cpu-max-memory 64GiB --hf-cache-dir \$HF_HOME --hf-offload-dir \$HF_HOME/offload"
}

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

RAW_OPENAI_JOB="$(submit_api_raw openai OPENAI_MODEL)"
RAW_GEMINI_JOB="$(submit_api_raw gemini GEMINI_MODEL)"
RAW_ANTHROPIC_JOB="$(submit_api_raw anthropic ANTHROPIC_MODEL)"
RAW_LLAMA_JOB="$(submit_hf_raw "${LLAMA_SUPPORT_MODEL:-meta-llama/Llama-3.2-1B-Instruct}" llama)"
RAW_QWEN_JOB="$(submit_hf_raw "${QWEN_SUPPORT_MODEL:-Qwen/Qwen2.5-3B-Instruct}" qwen)"

RAW_DEP="afterok:${RAW_OPENAI_JOB}:${RAW_GEMINI_JOB}:${RAW_ANTHROPIC_JOB}:${RAW_LLAMA_JOB}:${RAW_QWEN_JOB}"
RAW_ANALYSIS_JOB="$(submit_analysis "$RAW_DEP" spr_analyze_raw)"

CONF_OPENAI_JOB="$(submit_api_confirmation openai OPENAI_MODEL "afterok:${RAW_ANALYSIS_JOB}")"
CONF_GEMINI_JOB="$(submit_api_confirmation gemini GEMINI_MODEL "afterok:${RAW_ANALYSIS_JOB}")"
CONF_ANTHROPIC_JOB="$(submit_api_confirmation anthropic ANTHROPIC_MODEL "afterok:${RAW_ANALYSIS_JOB}")"
CONF_LLAMA_JOB="$(submit_hf_confirmation "${LLAMA_SUPPORT_MODEL:-meta-llama/Llama-3.2-1B-Instruct}" llama "afterok:${RAW_ANALYSIS_JOB}")"
CONF_QWEN_JOB="$(submit_hf_confirmation "${QWEN_SUPPORT_MODEL:-Qwen/Qwen2.5-3B-Instruct}" qwen "afterok:${RAW_ANALYSIS_JOB}")"

CONF_DEP="afterok:${CONF_OPENAI_JOB}:${CONF_GEMINI_JOB}:${CONF_ANTHROPIC_JOB}:${CONF_LLAMA_JOB}:${CONF_QWEN_JOB}"
FINAL_ANALYSIS_JOB="$(submit_analysis "$CONF_DEP" spr_analyze_final)"

cat > "$MANIFEST_PATH" <<EOF
tag=$TAG
raw_results_subdir=results/generations/$RAW_SUBDIR
confirmation_results_subdir=results/generations/$CONF_SUBDIR
analysis_dir=$ANALYSIS_DIR
charts_dir=$CHARTS_DIR
raw_openai_job=$RAW_OPENAI_JOB
raw_gemini_job=$RAW_GEMINI_JOB
raw_anthropic_job=$RAW_ANTHROPIC_JOB
raw_llama_job=$RAW_LLAMA_JOB
raw_qwen_job=$RAW_QWEN_JOB
raw_analysis_job=$RAW_ANALYSIS_JOB
confirmation_openai_job=$CONF_OPENAI_JOB
confirmation_gemini_job=$CONF_GEMINI_JOB
confirmation_anthropic_job=$CONF_ANTHROPIC_JOB
confirmation_llama_job=$CONF_LLAMA_JOB
confirmation_qwen_job=$CONF_QWEN_JOB
final_analysis_job=$FINAL_ANALYSIS_JOB
EOF

printf 'Submitted support-probe stop-reason rerun.\nManifest: %s\n' "$MANIFEST_PATH"
