# LLM Language Probing

Probe multilingual behavior of LLMs across five tasks:

- `lang_id`
- `translation_to_en`
- `translation_from_en`
- `short_story`
- `language_self_report`

Current runner calls OpenAI Chat Completions, Google Gemini, or Cohere and writes structured JSONL outputs under `results/`.

## Project Status

Implemented now:

- Executable probe runner: `scripts/run_probe.py`
- Prompt templates: `prompts/templates.yaml`
- Task definitions + logging contract: `configs/probe_spec.yaml`
- Top-language catalog generation: `scripts/generate_top_languages_csv.py`
- Model-organized output layout:
  - `results/generations/{provider}/{model_slug}/{run_id}__{model_slug}.jsonl`
  - `results/metrics/{provider}/{model_slug}/{run_id}__{model_slug}.jsonl`

Not implemented yet:

- Automatic scoring logic (metrics file currently stores placeholders)

## Repository Layout

```text
.
├── README.md
├── .env.example
├── configs/
│   ├── models.example.yaml
│   └── probe_spec.yaml
├── data/
│   ├── benchmark_items.template.jsonl
│   ├── language_catalog.csv
│   └── language_catalog_top1000.csv
├── prompts/
│   └── templates.yaml
├── results/
│   ├── generations/
│   └── metrics/
└── scripts/
    ├── generate_translated_templates.py
    ├── generate_top_languages_csv.py
    └── run_probe.py
```

## Requirements

- Python 3.9+
- OpenAI, Gemini, and/or Cohere API key
- For probe + template generation scripts:
  - `PyYAML`
  - `pycountry`
  - `gradio_client`
- For analysis script:
  - `fasttext-wheel`
  - `numpy<2`
- Network access for:
  - OpenAI API calls (`openai` provider)
  - Gemini API calls (`gemini` provider)
  - Cohere API calls (`cohere` provider)
  - Wikidata SPARQL (catalog regeneration)
  - fastText model download (`lid.176.bin`) on first analysis run

Probe runner, translated-template generator, and analysis scripts require third-party packages listed above.

## Secure API Setup

Do not hardcode or commit secrets.

1. Create local env file:

```bash
cp .env.example .env
```

2. Edit `.env`:

```bash
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4.1-mini
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-2.5-flash
COHERE_API_KEY=...
COHERE_MODEL=command-a
MODEL_PROVIDER=openai
```

`run_probe.py` auto-loads `.env` if present. `.env` is gitignored.

## Local Virtual Environment (Recommended)

Create and use a project-local venv before running probe/analysis scripts:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies inside the venv:

```bash
pip install -r requirements.txt
```

Provider config behavior:

- `MODEL_PROVIDER` controls the default provider when `--provider` is not passed.
- `--provider` overrides `MODEL_PROVIDER` for that run.
- `--model` overrides provider-specific env model vars for that run.
- If provider is `openai`, `OPENAI_API_KEY` is required.
- If provider is `gemini`, `GEMINI_API_KEY` is required.
- If provider is `cohere`, `COHERE_API_KEY` is required.
- If provider is `gemini` and no `--model` is provided, default is `GEMINI_MODEL` then fallback `gemini-2.5-flash`.
- If provider is `cohere` and no `--model` is provided, default is `COHERE_MODEL` then fallback `command-a`.

Gemini model note:

- Use `gemini-2.5-flash` for this project.

## Quickstart (Canonical Reproduction)

Run probe on coverage languages:

```bash
python3 scripts/run_probe.py --top-n 0
```

Expected behavior:

- Uses non-`_translated` templates as base English tasks.
- Runs translated variants (`*_translated`) when available for each language.
- Progress lines: `[x/N] ... :: ok|error|skipped`
- Final output paths printed for generations + metrics

## Useful Commands

Run with explicit model:

```bash
python3 scripts/run_probe.py --model gpt-4.1-mini --top-n 100
```

Run with Gemini:

```bash
python3 scripts/run_probe.py --provider gemini --model gemini-2.5-flash --top-n 100
```

Run with Cohere Command A:

```bash
python3 scripts/run_probe.py --provider cohere --model command-a --top-n 100
```

Cohere rate-limit note:

- Runner now auto-paces Cohere calls to `20` calls/minute by default to avoid `429` rate-limit errors.
- Override with `--cohere-max-calls-per-minute` if your Cohere plan allows a different limit.

Example:

```bash
python3 scripts/run_probe.py --provider cohere --model command-a --top-n 100 --cohere-max-calls-per-minute 20
```

Control decoding:

```bash
python3 scripts/run_probe.py --top-n 100 --temperature 0 --max-tokens 512 --seed 42
```

Parallelize calls (faster runs):

```bash
python3 scripts/run_probe.py --top-n 1000 --max-concurrency 16
```

Parallelism notes:

- `--max-concurrency 1` keeps the original linear behavior.
- Increase concurrency gradually (for example `4`, `8`, `16`) to avoid provider rate-limit errors.
- With concurrency > 1, rows are written as requests finish, so JSONL line order is completion order (not strict task/language order).
- For `cohere`, calls are globally paced (default `20` calls/minute) even when concurrency is > 1.

Throttle calls:

```bash
python3 scripts/run_probe.py --top-n 100 --pause-ms 250
```

Regenerate top-language catalog:

```bash
python3 scripts/generate_top_languages_csv.py --limit 1000 --output data/language_catalog_top1000.csv
```

Generate translated templates for UNESCO NLLB-200:

```bash
python3 scripts/generate_translated_templates.py --templates-path prompts/templates.yaml
```

Quick dry run over first 3 languages:

```bash
python3 scripts/generate_translated_templates.py --limit-languages 3 --dry-run
```

Generate translated templates with a local NLLB model (avoids Space quota limits):

```bash
python3 scripts/generate_translated_templates.py \
  --backend local \
  --local-model facebook/nllb-200-distilled-600M \
  --templates-path prompts/templates.yaml
```

Catalog note:

- Sign languages are excluded during catalog generation.

## Output Contract

### Generations JSONL

Path pattern:

- `results/generations/{provider}/{model_slug}/{run_id}__{model_slug}.jsonl`

Each line includes:

- `run_id`, `timestamp_utc`
- `model_name`, `model_provider`, `model_version`
- `prompt_template_version`
- `task_id`, `item_id`
- `source_language`, `target_language`
- `prompt_text`, `response_text`
- `latency_ms`
- language catalog metadata (`language_name`, `language_rank`, `language_wikidata_id`)
- `error` (null when successful)

### Metrics JSONL

Path pattern:

- `results/metrics/{provider}/{model_slug}/{run_id}__{model_slug}.jsonl`

Each line includes:

- run metadata and language/task IDs
- scoring placeholders: `correctness`, `fluency`, `language_fidelity`
- flags: `hallucination`, `code_switching`, `refusal`, `unsafe_content`
- `error`

## Reproducibility Notes

- Task IDs are discovered from non-`_translated` keys in `prompts/templates.yaml`.
- Prompt text comes from `prompts/templates.yaml`.
- `prompts/templates.yaml` contains 9 template groups:
  - 5 English groups (`lang_id`, `translation_to_en`, `translation_from_en`, `short_story`, `language_self_report`)
  - 4 translated groups (`*_translated`) keyed by NLLB FLORES codes.
- `run_probe.py` picks translated templates for the 4 translated tasks when a probe language maps to a FLORES code.
- Mapping resolution order is `iso639_3` first, then unique `iso639_1`; if unresolved, English template is used.
- If language rows include `language_id` (for example `data/clean_samples/final_language_coverage.csv`), `run_probe.py` uses it for template resolution and target-language fallback.
- Macro/legacy `language_id` codes are normalized via explicit overrides (for example `ara -> arb_Arab`, `cmn -> zho_Hans`, `swa -> swh_Latn`).
- `lang_id` always uses English templates.

Check alignment of translated template codes with clean-sample coverage:

```bash
python3 scripts/check_template_language_alignment.py \
  --coverage-csv data/clean_samples/final_language_coverage.csv
```
- Language list comes from `data/clean_samples/final_language_coverage.csv`.
- `--top-n 0` means all coverage rows.
- `data/benchmark_items.template.jsonl` is currently not used by the runner.
- `model_slug` in output paths is sanitized from `--model`.

## How To Extend

### 1) Add automatic scoring

Target:

- `scripts/score_outputs.py` (new)

Input:

- generations JSONL

Output:

- populated metrics JSONL with numeric scores and flags

### 1b) Analyze runs per model

Target:

- `scripts/analyze_runs.py`

What it does:

- discovers latest run per provider/model under `results/generations`
- evaluates each model independently
- ignores records targeting sign languages (including legacy runs generated before catalog filtering was added)
- computes per-language and per-model summaries:
  - self-reported language support (`supported` / `unsupported` / `ambiguous`)
  - successful translation counts (`translation_from_en`, `translation_to_en`)
  - contradiction counts:
    - unsupported-then-translated (`strict` + `lenient`)
    - unsupported-then-story-generated (`strict` + `lenient`)
- uses fastText `lid.176` language ID for strict language-match checks

### 2) Support more providers

Target:

- `scripts/run_probe.py`

Approach:

- provider interface (`call_openai` style adapters)
- provider-specific auth/env vars
- provider-specific model/version capture

### 3) Improve prompt/item coverage

Targets:

- `prompts/templates.yaml`
- `configs/probe_spec.yaml`
- `data/benchmark_items.template.jsonl`

Recommended:

- add richer per-task items
- align item schema with template placeholders
- include reference answers where scoring depends on ground truth

### 4) Add reporting

Suggested scripts:

- `scripts/aggregate_report.py`
- `scripts/plot_results.py`

Outputs:

- per-language and per-task summaries
- error-rate and latency dashboards

## Troubleshooting

`OPENAI_API_KEY is not set` / `GEMINI_API_KEY is not set` / `COHERE_API_KEY is not set`:

- ensure `.env` exists and includes the selected provider key
- or export in shell: `export OPENAI_API_KEY=...` or `export GEMINI_API_KEY=...` or `export COHERE_API_KEY=...`

All rows return network errors:

- verify outbound network/DNS access to:
  - `api.openai.com` (OpenAI)
  - `generativelanguage.googleapis.com` (Gemini)
  - `api.cohere.com` (Cohere)
- in sandboxed environments, run with network-enabled permissions

Template mismatch errors:

- ensure every `task_id` in `probe_spec.yaml` exists in `prompts/templates.yaml`

## Operational Checklist For Another Agent

1. Verify env setup (`.env` with provider key and `MODEL_PROVIDER` or `--provider`).
2. Regenerate language catalog only if needed.
3. Run probe (`python3 scripts/run_probe.py --top-n 0`).
4. Confirm row counts (`wc -l`) in both output files.
5. Inspect `error` field in generations to confirm success.
6. Extend scoring/provider/reporting based on goals.

## Agent Handoff (Reproduce + Extend)

Reproduce a minimal successful Gemini run:

```bash
python3 scripts/run_probe.py --provider gemini --model gemini-2.5-flash --top-n 1
```

Reproduce a larger parallel run:

```bash
python3 scripts/run_probe.py --provider gemini --model gemini-2.5-flash --top-n 1000 --max-concurrency 16
```

Recommended validation after any code change:

```bash
python3 scripts/run_probe.py --help
python3 -m py_compile scripts/run_probe.py
python3 scripts/analyze_runs.py --help
python3 -m unittest -v tests/test_analyze_runs.py
```

Files to edit for common extension tasks:

- Add/modify providers and transport logic: `scripts/run_probe.py`
- Add/modify tasks: `configs/probe_spec.yaml`
- Add/modify prompt templates: `prompts/templates.yaml`
- Add eval/scoring pipeline: `scripts/score_outputs.py` (new)
- Add/modify analysis pipeline: `scripts/analyze_runs.py`

Known current caveats:

- High concurrency may cause `HTTP 429`/rate limits; lower `--max-concurrency` or add retry/backoff.
- With concurrency > 1, output JSONL order is completion order.

## Analyze Existing Runs

Run analysis for latest run per model:

```bash
python3 scripts/analyze_runs.py
```

Important flags:

- `--results-root` (default: `results/generations`)
- `--run-scope latest-per-model` (default)
- `--out-dir` (default: `results/analysis`)
- `--fasttext-model-path` (default: `data/models/lid.176.bin`)
- `--download-model` / `--no-download-model` (default: download enabled)
- `--min-text-chars` (default: `20`)

fastText notes:

- Script expects Python package `fasttext` (`fasttext-wheel` is recommended).
- Use `numpy<2` with `fasttext-wheel` to avoid runtime compatibility issues.
- If `lid.176.bin` is missing and download is enabled, it is auto-downloaded on first run.

Outputs:

- Per-model summary JSON:
  - `results/analysis/{provider}/{model_slug}/{run_id}__{model_slug}.summary.json`
- Per-model language diagnostics CSV:
  - `results/analysis/{provider}/{model_slug}/{run_id}__{model_slug}.languages.csv`
- Per-model unsupported contradiction examples CSV (non-refusal outputs where self-report is unsupported):
  - `results/analysis/{provider}/{model_slug}/{run_id}__{model_slug}.unsupported_examples.csv`
  - includes task (`translation_from_en` or `short_story`), predicted LID language, and `lid_score`
- Aggregated model-run summary CSV:
  - `results/analysis/model_run_summary.csv`
- Aggregated unsupported contradiction examples CSV across models:
  - `results/analysis/unsupported_examples_all_models.csv`

Analysis filtering note:

- Sign-language records from older JSONL runs are skipped automatically during analysis and do not contribute to summaries or unsupported-example CSV outputs.
