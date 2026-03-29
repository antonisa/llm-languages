#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  set -a
  source "$REPO_ROOT/.env"
  set +a
fi

if [[ -x "$REPO_ROOT/.venv/bin/python3.11" ]]; then
  PY="$REPO_ROOT/.venv/bin/python3.11"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/.venv/bin/python"
elif [[ -x "/scratch/${USER:-$(id -un)}/nanotron-b200/bin/python" ]]; then
  PY="/scratch/${USER:-$(id -un)}/nanotron-b200/bin/python"
else
  PY="$(command -v python3)"
fi

TEMPLATE="results/generations/figure2_partb_full203_effective/gemini/gemini-2.5-flash/partb_temp07_full203_effective_r1__gemini-2.5-flash.jsonl"
ROOT="results/generations/figure2_partb_full203_effective"
MODEL="gemini-3.1-flash-lite-preview"
RUN="${RUN_ID:-partb_temp07_full203_gemini31flashliteE_20260328_r1}"
RPM="${GEMINI_RPM:-30}"
FINAL_PATH="$ROOT/gemini/$MODEL/${RUN}__${MODEL}.jsonl"
TASKS="${TASKS:-short_story,short_story_translated,teacher_conversation,teacher_conversation_translated,translation_from_en,translation_from_en_translated,translation_to_en,translation_to_en_translated,code_generation,code_generation_translated}"
EXPECTED_ROWS="${EXPECTED_ROWS:-1015}"

"$PY" scripts/s31_replay_effective_jsonl.py \
  --template-jsonl "$TEMPLATE" \
  --provider gemini \
  --model "$MODEL" \
  --run-id "$RUN" \
  --generations-root "$ROOT" \
  --tasks "$TASKS" \
  --max-concurrency 1 \
  --gemini-max-calls-per-minute "$RPM" \
  --max-tokens 2048 \
  --require-stop-finish

for attempt in 1 2 3; do
  STATS="$("$PY" - "$FINAL_PATH" <<'PY'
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
        row = json.loads(line)
        rows += 1
        errors += 1 if row.get("error") else 0
        nonstop += 1 if str(row.get("provider_finish_reason") or "").upper() != "STOP" else 0
print(rows, errors, nonstop)
PY
)"
  echo "cleanup_attempt_${attempt} ${STATS}"
  set -- $STATS
  if [[ "$1" -eq "$EXPECTED_ROWS" && "$2" -eq 0 && "$3" -eq 0 ]]; then
    echo "Clean run complete: $FINAL_PATH"
    exit 0
  fi
  "$PY" scripts/s31_replay_effective_jsonl.py \
    --template-jsonl "$TEMPLATE" \
    --provider gemini \
    --model "$MODEL" \
    --run-id "$RUN" \
    --generations-root "$ROOT" \
    --tasks "$TASKS" \
    --max-concurrency 1 \
    --gemini-max-calls-per-minute "$RPM" \
    --max-tokens 2048 \
    --require-stop-finish \
    --resume
done

echo "Failed to obtain clean remaining-task replicate: $FINAL_PATH"
exit 1
