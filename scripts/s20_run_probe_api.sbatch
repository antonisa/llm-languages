#!/bin/bash
# Submit with account at invocation time, for example:
# sbatch --account=aanastasopoulos scripts/s20_run_probe_api.sbatch

#SBATCH --job-name=babel_probe_api
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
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

PROVIDER="${PROVIDER:-openai}"
MODEL="${MODEL:-gpt-4.1-mini}"
RUN_ID="${RUN_ID:-translated_inventory_run}"
LANGUAGE_MODE="${LANGUAGE_MODE:-translated_inventory}"
TASKS="${TASKS:-translation_to_en,translation_from_en,short_story,teacher_conversation,code_generation,polywrite,lang_id,language_self_report}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-16}"
MAX_TOKENS="${MAX_TOKENS:-512}"
TEMPERATURE="${TEMPERATURE:-0}"
SHARD_COUNT="${SHARD_COUNT:-1}"
SHARD_INDEX="${SHARD_INDEX:-0}"
RESUME="${RESUME:-1}"
ANTHROPIC_MAX_CALLS_PER_MINUTE="${ANTHROPIC_MAX_CALLS_PER_MINUTE:-}"
COHERE_MAX_CALLS_PER_MINUTE="${COHERE_MAX_CALLS_PER_MINUTE:-}"
GEMINI_MAX_CALLS_PER_MINUTE="${GEMINI_MAX_CALLS_PER_MINUTE:-}"
REUSE_GENERATIONS="${REUSE_GENERATIONS:-}"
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

if [[ -n "$ANTHROPIC_MAX_CALLS_PER_MINUTE" ]]; then
  cmd+=(--anthropic-max-calls-per-minute "$ANTHROPIC_MAX_CALLS_PER_MINUTE")
fi

if [[ -n "$COHERE_MAX_CALLS_PER_MINUTE" ]]; then
  cmd+=(--cohere-max-calls-per-minute "$COHERE_MAX_CALLS_PER_MINUTE")
fi

if [[ -n "$GEMINI_MAX_CALLS_PER_MINUTE" ]]; then
  cmd+=(--gemini-max-calls-per-minute "$GEMINI_MAX_CALLS_PER_MINUTE")
fi

if [[ -n "$REUSE_GENERATIONS" ]]; then
  cmd+=(--reuse-generations "$REUSE_GENERATIONS")
fi

if [[ -n "$POLYWRITE_SAMPLE_CSV" ]]; then
  cmd+=(--polywrite-sample-csv "$POLYWRITE_SAMPLE_CSV")
fi

printf 'Running command:\n%s\n' "${cmd[*]}"
"${cmd[@]}"
