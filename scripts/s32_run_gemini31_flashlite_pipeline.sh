#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

set -a
source .env
set +a

: "${GEMINI_API_KEY:?GEMINI_API_KEY must be set in .env}"
: "${GEMINI_API_KEY_ALT:?GEMINI_API_KEY_ALT must be exported for this pipeline}"

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
MODEL="gemini-3.1-flash-lite-preview"
MODEL_SLUG="gemini-3.1-flash-lite-preview"
MODEL_LABEL="Gemini 3.1 Flash-Lite"
RPM="${GEMINI_FLASHLITE_RPM:-12}"
PARTB_MAX_TOKENS="${GEMINI_FLASHLITE_PARTB_MAX_TOKENS:-2048}"
POLY_MAX_TOKENS="${GEMINI_FLASHLITE_POLY_MAX_TOKENS:-2048}"

PARTB_TEMPLATE="$REPO_ROOT/results/generations/figure2_partb_full203_effective/gemini/gemini-2.5-flash/partb_temp07_full203_effective_r1__gemini-2.5-flash.jsonl"
PARTB_ROOT="$REPO_ROOT/results/generations/figure2_partb_full203_effective"
PARTB_PREFIX="partb_temp07_full203_gemini31flashlite_20260328"
PARTB_ANALYSIS="$REPO_ROOT/results/analysis/figure2_partb_gemini31flashlite"

POLY_TEMPLATE="$REPO_ROOT/results/generations/figure3_4_polywrite_translated_effective/gemini/gemini-2.5-flash/polywrite500_temp07_gemini_20260326_r1__gemini-2.5-flash.jsonl"
POLY_ROOT="$REPO_ROOT/results/generations/figure3_4_polywrite_translated_effective"
POLY_PREFIX="polywrite500_temp07_gemini31flashlite_20260328"
POLY_ANALYSIS="$REPO_ROOT/results/analysis/figure3_4_polywrite_gemini31flashlite"
POLY_SAMPLE_CSV="$REPO_ROOT/results/analysis/figure3_4_polywrite_gemini31pro/polywrite_overlap_sample_500.csv"

FIG1_ANALYSIS="$REPO_ROOT/results/analysis/figure1_support_probe_gemini31flashlite"
FIG1_VIS="$REPO_ROOT/results/analysis/visualizations/figure1_support_probe_gemini31flashlite"

count_jobs() {
  local template_jsonl="$1"
  local tasks="$2"
  "$PYTHON_BIN" - "$template_jsonl" "$tasks" <<'PY'
import json
import sys
from pathlib import Path

template = Path(sys.argv[1])
tasks = {t.strip() for t in sys.argv[2].split(",") if t.strip()}
seen = set()
count = 0
for line in template.open():
    line = line.strip()
    if not line:
        continue
    row = json.loads(line)
    task_id = str(row.get("task_id") or "").strip()
    item_id = str(row.get("item_id") or "").strip()
    if tasks and task_id not in tasks:
        continue
    if not task_id or not item_id:
        continue
    key = (task_id, item_id)
    if key in seen:
        continue
    seen.add(key)
    count += 1
print(count)
PY
}

jsonl_stats() {
  local path="$1"
  "$PYTHON_BIN" - "$path" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
rows = 0
errors = 0
nonstop = 0
if path.exists():
    for line in path.open():
        line = line.strip()
        if not line:
            continue
        rows += 1
        row = json.loads(line)
        if row.get("error"):
            errors += 1
        if str(row.get("provider_finish_reason") or "").strip().upper() != "STOP":
            nonstop += 1
print(f"{rows} {errors} {nonstop}")
PY
}

run_clean_replay() {
  local api_key="$1"
  local template_jsonl="$2"
  local tasks="$3"
  local generations_root="$4"
  local seed_run_id="$5"
  local final_run_id="$6"
  local max_tokens="$7"
  local expected="$8"

  local seed_path="$generations_root/gemini/$MODEL_SLUG/${seed_run_id}__${MODEL_SLUG}.jsonl"
  local final_path="$generations_root/gemini/$MODEL_SLUG/${final_run_id}__${MODEL_SLUG}.jsonl"

  GEMINI_API_KEY="$api_key" "$PYTHON_BIN" scripts/s31_replay_effective_jsonl.py \
    --template-jsonl "$template_jsonl" \
    --provider gemini \
    --model "$MODEL" \
    --run-id "$seed_run_id" \
    --generations-root "$generations_root" \
    --tasks "$tasks" \
    --max-concurrency 1 \
    --gemini-max-calls-per-minute "$RPM" \
    --max-tokens "$max_tokens" \
    --require-stop-finish

  GEMINI_API_KEY="$api_key" "$PYTHON_BIN" scripts/s31_replay_effective_jsonl.py \
    --template-jsonl "$template_jsonl" \
    --provider gemini \
    --model "$MODEL" \
    --run-id "$final_run_id" \
    --generations-root "$generations_root" \
    --tasks "$tasks" \
    --max-concurrency 1 \
    --gemini-max-calls-per-minute "$RPM" \
    --max-tokens "$max_tokens" \
    --require-stop-finish \
    --reuse-generations "$seed_path"

  local attempt
  for attempt in 1 2 3; do
    read -r rows errors nonstop <<<"$(jsonl_stats "$final_path")"
    echo "[$final_run_id] attempt=$attempt rows=$rows errors=$errors nonstop=$nonstop expected=$expected"
    if [[ "$rows" -eq "$expected" && "$errors" -eq 0 && "$nonstop" -eq 0 ]]; then
      return 0
    fi
    GEMINI_API_KEY="$api_key" "$PYTHON_BIN" scripts/s31_replay_effective_jsonl.py \
      --template-jsonl "$template_jsonl" \
      --provider gemini \
      --model "$MODEL" \
      --run-id "$final_run_id" \
      --generations-root "$generations_root" \
      --tasks "$tasks" \
      --max-concurrency 1 \
      --gemini-max-calls-per-minute "$RPM" \
      --max-tokens "$max_tokens" \
      --require-stop-finish \
      --resume
  done

  read -r rows errors nonstop <<<"$(jsonl_stats "$final_path")"
  echo "[$final_run_id] final rows=$rows errors=$errors nonstop=$nonstop expected=$expected"
  [[ "$rows" -eq "$expected" && "$errors" -eq 0 && "$nonstop" -eq 0 ]]
}

run_partb_group() {
  local api_key="$1"
  shift
  local reps=("$@")
  local expected
  expected="$(count_jobs "$PARTB_TEMPLATE" "")"
  for rep in "${reps[@]}"; do
    run_clean_replay \
      "$api_key" \
      "$PARTB_TEMPLATE" \
      "" \
      "$PARTB_ROOT" \
      "${PARTB_PREFIX}_${rep}_seed" \
      "${PARTB_PREFIX}_${rep}" \
      "$PARTB_MAX_TOKENS" \
      "$expected"
  done
}

run_poly_group() {
  local api_key="$1"
  shift
  local reps=("$@")
  local expected
  expected="$(count_jobs "$POLY_TEMPLATE" "polywrite_translated")"
  for rep in "${reps[@]}"; do
    run_clean_replay \
      "$api_key" \
      "$POLY_TEMPLATE" \
      "polywrite_translated" \
      "$POLY_ROOT" \
      "${POLY_PREFIX}_${rep}_seed" \
      "${POLY_PREFIX}_${rep}" \
      "$POLY_MAX_TOKENS" \
      "$expected"
  done
}

echo "Starting Flash-Lite Part B runs"
run_partb_group "$GEMINI_API_KEY" r1 r3 r5 &
pid_a=$!
run_partb_group "$GEMINI_API_KEY_ALT" r2 r4 &
pid_b=$!
wait "$pid_a"
wait "$pid_b"

echo "Summarizing Flash-Lite Part B"
"$PYTHON_BIN" scripts/s09_summarize_partb_replicates.py \
  --results-root "$PARTB_ROOT" \
  --out-dir "$PARTB_ANALYSIS" \
  --run-id-prefix "$PARTB_PREFIX" \
  --support-probe-extracted-csv "$FIG1_ANALYSIS/extracted_languages.csv" \
  --support-probe-summary-csv "$FIG1_ANALYSIS/model_summary.csv"

"$PYTHON_BIN" scripts/s27_update_figure2_maverick_row.py \
  --summary-csv "$PARTB_ANALYSIS/replicate_run_summary_aggregated.csv" \
  --task-metrics-csv "$PARTB_ANALYSIS/replicate_task_metrics.csv" \
  --model-key gemini \
  --provider gemini \
  --model-slug "$MODEL_SLUG" \
  --model-label "$MODEL_LABEL"

echo "Building Figure 1 support summaries"
"$PYTHON_BIN" scripts/s17_plot_support_probe_consistency.py \
  --prompt-csv "$FIG1_ANALYSIS/prompt_level_metrics.csv" \
  --extracted-csv "$FIG1_ANALYSIS/extracted_languages.csv" \
  --providers gemini \
  --out-summary-csv "$FIG1_ANALYSIS/three_models_consistency_summary.csv" \
  --out-comparison-summary-csv "$FIG1_ANALYSIS/three_models_consistency_summary_raw_vs_langid_confirmed.csv" \
  --charts-dir "$FIG1_VIS"

"$PYTHON_BIN" scripts/s30_update_figure1_support_rows.py \
  --prompt-csv "$FIG1_ANALYSIS/prompt_level_metrics.csv" \
  --summary-csv "$FIG1_ANALYSIS/three_models_consistency_summary_raw_vs_langid_confirmed.csv" \
  --figure2-csv "$REPO_ROOT/results/inputs/figure2_partb_main_takeaways_input.csv" \
  --model-key gemini \
  --provider gemini \
  --model-slug "$MODEL_SLUG"

echo "Starting Flash-Lite PolyWrite runs"
run_poly_group "$GEMINI_API_KEY" r1 r3 r5 &
pid_c=$!
run_poly_group "$GEMINI_API_KEY_ALT" r2 r4 &
pid_d=$!
wait "$pid_c"
wait "$pid_d"

echo "Summarizing Flash-Lite PolyWrite"
"$PYTHON_BIN" scripts/s18_plot_polywrite_long_tail.py \
  --results-root "$POLY_ROOT" \
  --summary-csv "$POLY_ANALYSIS/polywrite_long_tail_summary.csv" \
  --taxonomy-map-csv "$POLY_ANALYSIS/polywrite_language_taxonomy_classes.csv" \
  --effective-runs-dir "$POLY_ANALYSIS/_tmp_effective_runs" \
  --task-ids polywrite_translated \
  --run-prefixes "gemini:${POLY_PREFIX}" \
  --main-figure "$POLY_ANALYSIS/figure3_polywrite_long_tail_main_flashlite.png" \
  --slopegraph-figure "$POLY_ANALYSIS/figure4_polywrite_taxonomy_slopegraph_flashlite.png" \
  --bump-figure "$POLY_ANALYSIS/polywrite_bump_chart_flashlite.png" \
  --heatmap-figure "$POLY_ANALYSIS/polywrite_heatmap_flashlite.png" \
  --scatter-figure "$POLY_ANALYSIS/polywrite_scatter_flashlite.png"

"$PYTHON_BIN" scripts/s29_update_figure34_maverick_rows.py \
  --summary-csv "$POLY_ANALYSIS/polywrite_long_tail_summary.csv" \
  --taxonomy-csv "$POLY_ANALYSIS/polywrite_language_taxonomy_classes.csv" \
  --model-key gemini \
  --provider gemini \
  --model-slug "$MODEL_SLUG" \
  --model-label "$MODEL_LABEL"

echo "Rendering canonical figures"
"$PYTHON_BIN" scripts/s19_render_preserved_figures_from_inputs.py

echo "Flash-Lite pipeline completed"
