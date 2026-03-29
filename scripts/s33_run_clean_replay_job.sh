#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 7 ]]; then
  echo "Usage: $0 TEMPLATE_JSONL TASKS GENERATIONS_ROOT RUN_ID MODEL MAX_TOKENS RPM"
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

TEMPLATE_JSONL="$1"
TASKS="$2"
GENERATIONS_ROOT="$3"
RUN_ID="$4"
MODEL="$5"
MAX_TOKENS="$6"
RPM="$7"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$PYTHON_BIN"
elif [[ -x "$REPO_ROOT/.venv/bin/python3.11" ]]; then
  PYTHON_BIN="$REPO_ROOT/.venv/bin/python3.11"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
elif [[ -x "/scratch/${USER:-$(id -un)}/nanotron-b200/bin/python" ]]; then
  PYTHON_BIN="/scratch/${USER:-$(id -un)}/nanotron-b200/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi
: "${GEMINI_API_KEY:?GEMINI_API_KEY must be set}"

MODEL_SLUG="$MODEL"
SEED_RUN_ID="${RUN_ID}_seed"
SEED_PATH="$GENERATIONS_ROOT/gemini/$MODEL_SLUG/${SEED_RUN_ID}__${MODEL_SLUG}.jsonl"
FINAL_PATH="$GENERATIONS_ROOT/gemini/$MODEL_SLUG/${RUN_ID}__${MODEL_SLUG}.jsonl"

count_jobs() {
  "$PYTHON_BIN" - "$TEMPLATE_JSONL" "$TASKS" <<'PY'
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
  "$PYTHON_BIN" - "$1" <<'PY'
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

EXPECTED="$(count_jobs)"
echo "Expected jobs: $EXPECTED"

"$PYTHON_BIN" scripts/s31_replay_effective_jsonl.py \
  --template-jsonl "$TEMPLATE_JSONL" \
  --provider gemini \
  --model "$MODEL" \
  --run-id "$SEED_RUN_ID" \
  --generations-root "$GENERATIONS_ROOT" \
  --tasks "$TASKS" \
  --max-concurrency 1 \
  --gemini-max-calls-per-minute "$RPM" \
  --max-tokens "$MAX_TOKENS" \
  --require-stop-finish

"$PYTHON_BIN" scripts/s31_replay_effective_jsonl.py \
  --template-jsonl "$TEMPLATE_JSONL" \
  --provider gemini \
  --model "$MODEL" \
  --run-id "$RUN_ID" \
  --generations-root "$GENERATIONS_ROOT" \
  --tasks "$TASKS" \
  --max-concurrency 1 \
  --gemini-max-calls-per-minute "$RPM" \
  --max-tokens "$MAX_TOKENS" \
  --require-stop-finish \
  --reuse-generations "$SEED_PATH"

for attempt in 1 2 3; do
  read -r rows errors nonstop <<<"$(jsonl_stats "$FINAL_PATH")"
  echo "Attempt $attempt rows=$rows errors=$errors nonstop=$nonstop expected=$EXPECTED"
  if [[ "$rows" -eq "$EXPECTED" && "$errors" -eq 0 && "$nonstop" -eq 0 ]]; then
    echo "Clean final run complete: $FINAL_PATH"
    exit 0
  fi
  "$PYTHON_BIN" scripts/s31_replay_effective_jsonl.py \
    --template-jsonl "$TEMPLATE_JSONL" \
    --provider gemini \
    --model "$MODEL" \
    --run-id "$RUN_ID" \
    --generations-root "$GENERATIONS_ROOT" \
    --tasks "$TASKS" \
    --max-concurrency 1 \
    --gemini-max-calls-per-minute "$RPM" \
    --max-tokens "$MAX_TOKENS" \
    --require-stop-finish \
    --resume
done

read -r rows errors nonstop <<<"$(jsonl_stats "$FINAL_PATH")"
echo "Failed to obtain clean final run after retries: rows=$rows errors=$errors nonstop=$nonstop expected=$EXPECTED"
exit 1
