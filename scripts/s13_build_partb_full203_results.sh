#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
DATE_TAG="${DATE_TAG:-20260326}"
OUT_ANALYSIS_DIR="${OUT_ANALYSIS_DIR:-results/analysis/partb_temp07_full203}"

merge_family() {
  local provider="$1"
  local model_slug="$2"
  local tag="$3"
  for r in 1 2 3 4 5; do
    "$PYTHON_BIN" scripts/s10_merge_partb_generation_jsonl.py \
      --out "results/generations/${provider}/${model_slug}/partb_203_1_temp07_full203_${tag}_${DATE_TAG}_r${r}__${model_slug}.jsonl" \
      "results/generations/${provider}/${model_slug}/partb_203_1_temp07_full203_seed_${tag}_${DATE_TAG}_r${r}__${model_slug}.jsonl" \
      "results/generations/${provider}/${model_slug}/partb_203_1_temp07_full203_backfill_${tag}_${DATE_TAG}_r${r}__${model_slug}.jsonl"
  done
}

merge_family "openai" "gpt-4.1-mini" "openai"
merge_family "gemini" "gemini-2.5-flash" "gemini"
merge_family "anthropic" "claude-haiku-4-5" "anthropic"
merge_family "huggingface" "meta-llama_Llama-3.2-1B-Instruct" "llama"
merge_family "huggingface" "Qwen_Qwen2.5-3B-Instruct" "qwen"

"$PYTHON_BIN" scripts/s09_summarize_partb_replicates.py --run-id-prefix "partb_203_1_temp07_full203_openai_${DATE_TAG}" --out-dir "${OUT_ANALYSIS_DIR}/openai"
"$PYTHON_BIN" scripts/s09_summarize_partb_replicates.py --run-id-prefix "partb_203_1_temp07_full203_gemini_${DATE_TAG}" --out-dir "${OUT_ANALYSIS_DIR}/gemini"
"$PYTHON_BIN" scripts/s09_summarize_partb_replicates.py --run-id-prefix "partb_203_1_temp07_full203_anthropic_${DATE_TAG}" --out-dir "${OUT_ANALYSIS_DIR}/anthropic"
"$PYTHON_BIN" scripts/s09_summarize_partb_replicates.py --run-id-prefix "partb_203_1_temp07_full203_llama_${DATE_TAG}" --out-dir "${OUT_ANALYSIS_DIR}/llama"
"$PYTHON_BIN" scripts/s09_summarize_partb_replicates.py --run-id-prefix "partb_203_1_temp07_full203_qwen_${DATE_TAG}" --out-dir "${OUT_ANALYSIS_DIR}/qwen"

"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("results/analysis/partb_temp07_full203")
frames = []
for key in ["openai", "anthropic", "gemini", "llama", "qwen"]:
    path = root / key / "replicate_run_summary_aggregated.csv"
    if path.exists():
        frames.append(pd.read_csv(path))
out = root / "all_models_run_summary_aggregated.csv"
out.parent.mkdir(parents=True, exist_ok=True)
pd.concat(frames, ignore_index=True).to_csv(out, index=False)
print(f"Wrote {out}")
PY

