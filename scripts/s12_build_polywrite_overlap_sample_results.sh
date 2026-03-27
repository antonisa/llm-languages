#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
DATE_TAG="${DATE_TAG:-20260326}"
OUT_ANALYSIS_DIR="${OUT_ANALYSIS_DIR:-results/analysis/polywrite_overlap_sample_500}"

"$PYTHON_BIN" scripts/s09_summarize_partb_replicates.py --run-id-prefix "polywrite500_temp07_openai_${DATE_TAG}" --out-dir "${OUT_ANALYSIS_DIR}/openai"
"$PYTHON_BIN" scripts/s09_summarize_partb_replicates.py --run-id-prefix "polywrite500_temp07_gemini_${DATE_TAG}" --out-dir "${OUT_ANALYSIS_DIR}/gemini"
"$PYTHON_BIN" scripts/s09_summarize_partb_replicates.py --run-id-prefix "polywrite500_temp07_anthropic_${DATE_TAG}" --out-dir "${OUT_ANALYSIS_DIR}/anthropic"
"$PYTHON_BIN" scripts/s09_summarize_partb_replicates.py --run-id-prefix "polywrite500_temp07_llama_${DATE_TAG}" --out-dir "${OUT_ANALYSIS_DIR}/llama"
"$PYTHON_BIN" scripts/s09_summarize_partb_replicates.py --run-id-prefix "polywrite500_temp07_qwen_${DATE_TAG}" --out-dir "${OUT_ANALYSIS_DIR}/qwen"

"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("results/analysis/polywrite_overlap_sample_500")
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
