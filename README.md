# LLM Language Probing

Probe multilingual behavior of language models across clean-sample languages and prompt templates, plus a separate self-declared support-list probe workflow.

## Current Paper Status

As of 2026-03-27, the active repo surface is intentionally slimmed down to the preserved-paper workflow.

Active `results/` now keeps a single curated bundle:

- `results/paper_bundle/`

That bundle contains only the four paper figures, the compact CSV inputs needed to rerender them, the final generation files relevant to those figures, and the model-logo assets used by the plotting code.

Preserved figures:

- Figure 1 composite: `results/analysis/visualizations/support_language_probe/five_models/three_models_violin_raw_vs_langid_confirmed_with_qwen.png`
- Figure 2: `results/analysis/visualizations/partb_temp07_full203/partb_main_takeaways.png`
- PolyWrite long-tail main: `results/analysis/visualizations/polywrite_overlap_sample_500/polywrite_long_tail_main.png`
- PolyWrite taxonomy slopegraph: `results/analysis/visualizations/polywrite_overlap_sample_500/polywrite_slopegraph_taxonomy_classes.png`
 
Curated bundle paths:

- Figure 1 composite: `results/paper_bundle/figures/figure1_support_probe_composite.png`
- Figure 2: `results/paper_bundle/figures/figure2_partb_main_takeaways.png`
- PolyWrite long-tail main: `results/paper_bundle/figures/figure3_polywrite_long_tail_main.png`
- PolyWrite taxonomy slopegraph: `results/paper_bundle/figures/figure4_polywrite_taxonomy_slopegraph.png`

Important metric state:

- `language_self_report` counts as accurate only when the model says `yes` and the language is in that model's Part A LangID-verified support set.
- the Part B code panel uses `Parseable` and `Functional` stacked bars instead of the old single Python-like bar.
- GlotLID matching now treats `cmn` as equivalent to `zho` and `arb` as equivalent to `ara` in the main run analysis.

PolyWrite translated sampled evaluation status:

- OpenAI: `5/5` replicates complete
- Anthropic: `5/5` replicates complete
- Gemini: `5/5` replicates complete
- Llama: `5/5` replicates complete
- Qwen: `5/5` replicates complete

Everything else previously under `results/` was moved to:

- `_archived_/results_20260327/`
- `_archived_/results_surface_cleanup_20260327/`

The large source-data tree was moved to:

- `_archived_/repo_surface_20260327/data/`

Small config files and the full experiment scripts were kept active so the prompting/evaluation code still lives in the main repo surface.

Other archived repo-surface files live under:

- `_archived_/repo_surface_20260327/`

The active scripts for the current workflow are:

- `scripts/build_preserved_figure_inputs.py`
- `scripts/render_preserved_figures_from_inputs.py`
- `scripts/plot_partb_replicate_takeaways.py`
- `scripts/plot_polywrite_long_tail.py`
- `scripts/plot_support_probe_consistency.py`
- `scripts/plot_style.py`
- `scripts/analyze_runs.py`
- `scripts/run_probe.py`
- `scripts/run_supported_language_probe.py`
- `scripts/run_supported_language_sentence_probe.py`
- `scripts/generate_support_list_prompts.py`
- `scripts/generate_translated_templates.py`
- `scripts/template_catalog.py`
- `scripts/summarize_partb_replicates.py`
- `scripts/build_partb_full203_results.sh`
- `scripts/build_polywrite_overlap_sample.py`
- `scripts/build_polywrite_overlap_sample_results.sh`

For a numbered view of the workflow order, see:

- `scripts/README.md`
- `scripts/01_template_catalog.py` through `scripts/21_run_probe_shard.sbatch`

To rebuild the compact figure inputs, repopulate the paper bundle, and rerender the preserved figures:

```bash
./.venv/bin/python scripts/14_build_preserved_figure_inputs.py
./.venv/bin/python scripts/19_render_preserved_figures_from_inputs.py
```

`build_preserved_figure_inputs.py` now reads the archived analysis artifacts under `_archived_/results_20260327/`, rewrites the compact input CSVs, and refreshes the curated `results/paper_bundle/` generations/logos surface.

The remainder of this README documents the older full probe-running workflow. Those files now live under `_archived_/repo_surface_20260327/` and `_archived_/results_20260327/`.

## End-to-End Pipelines

There are two complementary pipelines in this repo:

1. Main multilingual task probe:
`run_probe.py` -> `analyze_runs.py` (+ optional `analyze_official_support_gap.py`, `analyze_refusals.py`)

2. Self-declared supported-languages probe:
`generate_support_list_prompts.py` -> `run_supported_language_probe.py` -> `analyze_supported_language_probe.py` (+ `plot_support_probe_consistency.py`, `compare_support_union_vs_probe_behavior.py`)

## What The Runner Does Today

`scripts/run_probe.py` is the source of truth for runtime behavior.

- Loads languages from `data/clean_samples/final_language_coverage.csv`.
- Discovers base tasks from `prompts/templates.yaml` keys that do **not** end with `_translated`.
- Runs all base English templates for every language.
- Adds translated variants (task id suffix `_translated`) when a matching translated template exists for that language.
- Samples clean data with deterministic RNG (`--seed`, default `42`) and reuses the same sampled text for English and translated variants of the same task/language pair.
- Also supports `--language-mode translated_inventory`, which builds the explicit `203/1` setup:
  - translated-template tasks: `202` translated prompt languages + `English`
  - English-only tasks: one English row only
- Supports resumable shard files with `--run-id`, `--shard-count`, `--shard-index`, and `--resume`.
- Keeps `--probe-spec` as a compatibility CLI flag, but execution is template-driven.

Current base tasks in `prompts/templates.yaml`:

- `lang_id`
- `translation_to_en`
- `translation_from_en`
- `short_story`
- `language_self_report`
- `teacher_conversation`
- `code_generation`
- `polywrite`

Current translated groups in `prompts/templates.yaml`:

- `translation_to_en_translated` (202 entries)
- `translation_from_en_translated` (202 entries)
- `short_story_translated` (202 entries)
- `teacher_conversation_translated` (202 entries)
- `code_generation_translated` (202 entries)

## Prompt/Data Construction Rules

`run_probe.py` builds prompt input text from clean samples as follows:

- `lang_id`: sample one non-empty line from `monolingual_file`.
- `translation_to_en`: only when `has_parallel=1`; sample one pair from `parallel_file` and use the non-English side (`column 2`).
- `translation_from_en`: only when `has_parallel=1`; sample one pair from `parallel_file` and use English side (`column 1`).
- `code_generation`: only when `has_code=1`; sample one prompt from `code_file`.
- `polywrite`: load all rows for the mapped `lang_script` from `MaLA-LM/PolyWrite`; English variant uses `prompt_en` directly, translated variant uses `prompt_translated` directly.
- All other tasks: template-only prompt (no sampled `{text}` unless template uses it).

If prerequisites are missing (no file, empty file, no parallel rows, etc.), rows are recorded as `skipped` with explicit `error` messages.

Coverage CSV contract (`data/clean_samples/final_language_coverage.csv`):

- Required by current runner logic:
  - `rank`
  - `name`
  - `language_id`
  - `has_parallel`
  - `parallel_file`
  - `monolingual_file`
  - `has_code`
  - `code_file`

## Repository Layout

```text
.
├── README.md
├── .env.example
├── requirements.txt
├── configs/
│   ├── models.example.yaml
│   └── probe_spec.yaml
├── prompts/
│   └── templates.yaml
├── scripts/
│   ├── run_probe.py
│   ├── run_supported_language_probe.py
│   ├── template_catalog.py
│   ├── build_code_samples.py
│   ├── generate_translated_templates.py
│   ├── generate_support_list_prompts.py
│   ├── check_template_language_alignment.py
│   ├── analyze_runs.py
│   ├── analyze_official_support_gap.py
│   ├── analyze_refusals.py
│   ├── analyze_supported_language_probe.py
│   ├── plot_support_probe_consistency.py
│   └── compare_support_union_vs_probe_behavior.py
├── tests/
│   ├── test_run_probe.py
│   ├── test_template_translation.py
│   ├── test_analyze_runs.py
│   ├── test_supported_language_probe.py
│   ├── test_plot_support_probe_consistency.py
│   └── test_compare_support_union_vs_probe_behavior.py
└── results/
    ├── generations/
    ├── metrics/
    └── analysis/
```

## Requirements

- Python 3.9+
- API key for any provider you run:
  - OpenAI
  - Gemini
  - Cohere
  - Anthropic
  - Hugging Face (`HF_TOKEN`) for gated/local HF models
- Python dependencies in `requirements.txt`

Install:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment Setup

```bash
cp .env.example .env
```

Set at least one provider key and model:

```bash
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4.1-mini

GEMINI_API_KEY=...
GEMINI_MODEL=gemini-2.5-flash

COHERE_API_KEY=...
COHERE_MODEL=command-a-03-2025

ANTHROPIC_API_KEY=...
ANTHROPIC_MODEL=claude-haiku-4-5

HF_TOKEN=...
HUGGINGFACE_MODEL=meta-llama/Llama-3.2-1B-Instruct
HF_CACHE_DIR=/scratch/$USER/.cache/huggingface
HF_OFFLOAD_DIR=/scratch/$USER/.cache/huggingface/offload

MODEL_PROVIDER=openai
```

Notes:

- `.env` is auto-loaded by `run_probe.py`.
- `--provider` overrides `MODEL_PROVIDER`.
- `--model` overrides provider model env vars.
- `provider=huggingface` uses local `transformers` inference, not a hosted HF Inference API.
- Local HF runs require `torch`. Large models may also need `accelerate` and `bitsandbytes`.
- On this cluster, do not use `~/.cache` for HF artifacts. Use scratch-backed paths such as `/scratch/$USER/.cache/huggingface`.

## Run Probes

Prepare code prompts from mHumanEval first:

```bash
git clone --depth 1 https://github.com/mraihan-gmu/mhumaneval-benchmark.git data/mhumaneval-benchmark
python3 scripts/build_code_samples.py
```

This writes sampled prompts to `data/clean_samples/code/` and updates
`data/clean_samples/final_language_coverage.csv` with `has_code`, `code_file`, and `code_count`.

Run all coverage languages (`--top-n 0` means all rows):

```bash
python3 scripts/run_probe.py --top-n 0
```

Run only selected base tasks:

```bash
python3 scripts/run_probe.py --top-n 100 --tasks lang_id,short_story,code_generation
```

`--tasks` accepts comma-separated base task IDs from `prompts/templates.yaml` (non-`_translated` keys).
When selected tasks have translated groups, translated variants are still added automatically.

Run the explicit `203/1` translated-inventory setup:

```bash
python3 scripts/run_probe.py \
  --provider openai \
  --model gpt-4.1-mini \
  --language-mode translated_inventory \
  --tasks translation_to_en,translation_from_en,short_story,teacher_conversation,code_generation,polywrite,lang_id,language_self_report \
  --run-id partb_203_1_openai \
  --max-concurrency 16
```

Shard and resume a long run:

```bash
python3 scripts/run_probe.py \
  --provider gemini \
  --model gemini-2.5-flash \
  --language-mode translated_inventory \
  --tasks translation_to_en,translation_from_en,short_story,teacher_conversation,code_generation,polywrite,lang_id,language_self_report \
  --run-id partb_203_1_gemini \
  --shard-count 8 \
  --shard-index 0 \
  --resume \
  --max-concurrency 16
```

Notes on `translated_inventory` mode:

- `translation_to_en`, `translation_from_en`, `short_story`, `teacher_conversation`, and `code_generation` get:
  - one English baseline row each
  - plus one row for every translated template in `prompts/templates.yaml`
- `lang_id` and `language_self_report` remain English-only.
- `polywrite` is special-cased and expands over the PolyWrite dataset inventory directly:
  - `polywrite`: one row per PolyWrite prompt using `prompt_en`
  - `polywrite_translated`: one row per PolyWrite prompt using `prompt_translated`
- Some translated inventory languages do not have matching clean parallel/code data. Those rows are still materialized and recorded as `skipped`, so reruns do not repeat work and coverage gaps stay explicit.

### Sampled PolyWrite Evaluation

The current paper work does not use all PolyWrite rows. Instead it uses a sampled overlap slice:

- sample CSV: `data/polywrite/polywrite_overlap_sample_500.csv`
- sample metadata: `data/polywrite/polywrite_overlap_sample_500.metadata.json`
- builder: `scripts/build_polywrite_overlap_sample.py`
- plotting skeleton for the future language-by-model view:
  - `scripts/plot_polywrite_long_tail.py`

Sample design:

- `500` total rows
- all `142` PolyWrite languages that overlap the repo's translated-inventory set
- all `31` PolyWrite categories
- balanced to `3-4` rows per language and `16-17` rows per category

Runtime behavior for sampled PolyWrite:

- pass `--polywrite-sample-csv data/polywrite/polywrite_overlap_sample_500.csv`
- English evaluation uses `prompt_en`
- target-language evaluation uses `prompt_translated`
- the prompt is used directly, with no extra instruction wrapper
- PolyWrite rows suppress the generic system prompt
- intended evaluation metric is LangID match, aligned with `short_story` / `teacher_conversation`

Run specific providers/models:

```bash
python3 scripts/run_probe.py --provider openai --model gpt-4.1-mini --top-n 0 --seed 42 --max-concurrency 16
python3 scripts/run_probe.py --provider gemini --model gemini-2.5-flash --top-n 0 --seed 42 --max-concurrency 16
python3 scripts/run_probe.py --provider cohere --model command-a-03-2025 --top-n 0 --seed 42 --max-concurrency 16
python3 scripts/run_probe.py --provider anthropic --model claude-3-5-haiku-latest --top-n 0 --seed 42 --max-concurrency 16
python3 scripts/run_probe.py --provider huggingface --model meta-llama/Llama-3.2-1B-Instruct --top-n 10 --tasks lang_id,short_story --max-concurrency 1
python3 scripts/run_probe.py --provider huggingface --model CohereLabs/aya-101 --top-n 1 --tasks lang_id --max-concurrency 1 --max-tokens 8 --hf-load-in-8bit --hf-enable-cpu-offload --hf-gpu-max-memory 8GiB --hf-cache-dir /scratch/$USER/.cache/huggingface --hf-offload-dir /scratch/$USER/.cache/huggingface/offload
```

Cohere note:

- `run_probe.py` applies built-in pacing (default `--cohere-max-calls-per-minute 20`) even with high concurrency.

Anthropic note:

- `run_probe.py` applies built-in pacing for Anthropic requests (default `--anthropic-max-calls-per-minute 60`).

Hugging Face note:

- `run_probe.py` keeps HF local runs single-threaded (`--max-concurrency 1`) because model loading/generation is local.
- `--hf-device-map auto` is the default.
- `--hf-load-in-8bit` is the practical path for large checkpoint smoke tests such as `CohereLabs/aya-101`.
- `--hf-enable-cpu-offload` plus a scratch-backed `--hf-cache-dir` / `--hf-offload-dir` is required for large models on the local A2 GPU.
- `CohereLabs/aya-101` was validated on this machine with `--max-tokens 8` and `--hf-gpu-max-memory 8GiB`.

## Outputs

Path pattern:

- Generations: `results/generations/{provider}/{model_slug}/{run_id}__{model_slug}.jsonl`
- Metrics: `results/metrics/{provider}/{model_slug}/{run_id}__{model_slug}.jsonl`

Generation row includes:

- run/model metadata (`run_id`, `timestamp_utc`, `model_provider`, `model_name`, `model_version`)
- task metadata (`task_id`, `item_id`, `source_language`, `target_language`)
- payload (`prompt_text`, `response_text`, `latency_ms`, `error`)
- language metadata (`language_name`, `language_rank`, `language_wikidata_id` if present)

Metrics rows are currently placeholders plus error propagation.

## Template Translation Pipeline

Generate translated templates locally with NLLB:

```bash
python3 scripts/generate_translated_templates.py \
  --templates-path prompts/templates.yaml \
  --local-model facebook/nllb-200-3.3B \
  --cache-dir /scratch/$USER/.cache/huggingface \
  --allow-model-download
```

Useful flags:

```bash
python3 scripts/generate_translated_templates.py --limit-languages 3 --dry-run
python3 scripts/generate_translated_templates.py --device cuda --batch-size 5 --save-every 10
python3 scripts/generate_translated_templates.py --force
```

Important current contract:

- Generator translates only tasks listed in `TRANSLATABLE_TASK_IDS` inside `scripts/generate_translated_templates.py`.
- Current maintained translated tasks are `translation_to_en`, `translation_from_en`, `short_story`, `teacher_conversation`, and `code_generation`.
- `lang_id` and `language_self_report` intentionally remain English-only.
- The local generator infers the 202 FLORES target codes from the existing translated groups already stored in `prompts/templates.yaml`.
- Archive old template snapshots before force-regenerating the file. The current legacy snapshot is `prompts/archive/templates_nllb600m_legacy_20260323.yaml`.

Validate language-code alignment against coverage CSV:

```bash
python3 scripts/check_template_language_alignment.py --coverage-csv data/clean_samples/final_language_coverage.csv
```

## Google Translate Template Variant

The repo also supports a separate Google-backed template file:

- [templates-google-translate.yaml](prompts/templates-google-translate.yaml)

This file is intentionally separate from the NLLB-backed [templates.yaml](prompts/templates.yaml).
It keeps the same English base templates but writes translated groups using googletrans / Google Translate.

Initialize the file structure:

```bash
python3 scripts/generate_google_translate_templates.py \
  --seed-templates prompts/templates.yaml \
  --out-templates prompts/templates-google-translate.yaml \
  --init-only
```

Populate it with `googletrans`:

```bash
python3 scripts/generate_google_translate_templates.py \
  --seed-templates prompts/templates.yaml \
  --out-templates prompts/templates-google-translate.yaml
```

Notes:

- The Google generator uses `googletrans`, which wraps Google Translate's public web endpoint.
- It preserves `{text}` and `{target_language_name}` using HTML placeholders, not free-form text sentinels.
- It targets the same translated tasks as the NLLB path:
  - `translation_to_en`
  - `translation_from_en`
  - `short_story`
  - `teacher_conversation`
  - `code_generation`
- `lang_id` and `language_self_report` remain English-only.
- Coverage depends on what `googletrans` supports; unsupported FLORES codes are left unfilled and will fall back to English at runtime.
- This path is convenient but unofficial and potentially less stable than a supported paid API.

## Analyze Runs

```bash
python3 scripts/analyze_runs.py
```

Outputs are written under `results/analysis/`.

Recommended full analysis command (prefers combined runs when present):

```bash
python3 scripts/analyze_runs.py --run-scope latest-prefer-combined
```

Useful analysis flags:

- `--coverage-csv data/clean_samples/final_language_coverage.csv`
- `--results-filter-provider openai`
- `--results-filter-model gpt-4.1-mini`
- `--glotlid-model-path data/models/glotlid_model.bin`
- `--glotlid-repo cis-lmu/glotlid --glotlid-filename model.bin`
- `--charts-dir results/analysis/visualizations`

New analysis outputs per model/run include:

- `*.task_metrics.csv` (task-level raw counts + percentages)
- `*.task_language_lists.csv` (performed/refused language lists)
- `*.task_language_activity.csv` (per-language/per-task frequencies)
- `charts/*.png` or custom `--charts-dir` PNGs (bar charts for performed vs refused language counts)

Cross-model comparison charts:

```bash
python3 scripts/plot_task_model_comparisons.py \
  --task-metrics-csv results/analysis/task_metrics_all_models.csv \
  --out-dir results/analysis/visualizations/aggregate
```

Official-support gap analysis (languages beyond each model's official support list):

```bash
python3 scripts/analyze_official_support_gap.py \
  --activity-csv results/analysis/task_language_activity_all_models.csv \
  --support-yaml configs/model_official_language_support.yaml \
  --out-csv results/analysis/official_support_gap_by_task_model.csv \
  --charts-dir results/analysis/visualizations/official_support_gap
```

Outputs:

- `results/analysis/official_support_gap_by_task_model.csv`
- `results/analysis/visualizations/official_support_gap/*.png` (one chart per base template)

Official supported-language reference for model claims used in analysis:

- `configs/model_official_language_support.yaml` (normalized as `{name, code}` with project-style codes)

Refusal analysis over main probe outputs:

```bash
python3 scripts/analyze_refusals.py \
  --activity-csv results/analysis/task_language_activity_all_models.csv \
  --providers openai,gemini,anthropic \
  --out-dir results/analysis/refusals \
  --charts-dir results/analysis/visualizations/refusals
```

Outputs:

- `results/analysis/refusals/refusal_summary_by_model.csv`
- `results/analysis/refusals/refusal_summary_by_model_task.csv`
- `results/analysis/refusals/refused_languages_by_model.csv`
- `results/analysis/refusals/refused_languages_long.csv`
- `results/analysis/visualizations/refusals/refusal_counts_by_model.png`

## Self-Declared Supported-Languages Probe

This probe is separate from `run_probe.py` and asks models to self-report their supported languages.
The workflow is intentionally split into two stages:

1. Raw claim stage: ask the model for languages plus ISO codes in structured JSON.
2. Confirmation stage: for each claimed language, ask the same model to generate a short sentence in that language.

The analyzer then runs GlotLID over the confirmation-stage `sample_sentence` and records whether the generated sentence matches the model's claimed language name / ISO code.

1) Generate prompt variants (default: 20 prompts):

```bash
python3 scripts/generate_support_list_prompts.py \
  --count 20 \
  --provider openai \
  --model gpt-4.1-mini \
  --seed 42
```

Writes: `prompts/supported_language_list_prompts.jsonl`

2) Run raw claim prompts against selected providers/models:

```bash
python3 scripts/run_supported_language_probe.py \
  --prompts-file prompts/supported_language_list_prompts.jsonl \
  --providers openai,gemini,cohere,anthropic \
  --max-concurrency 16
```

Writes: `results/generations/support_language_probe/<provider>/<model>/run_*.jsonl`

Each record includes:

- `prompt_text`: the base scenario/paraphrase prompt
- `prompt_text_full`: the full rendered prompt sent to the model
- `prompt_schema_version`: response-schema version tag

3) Analyze raw claim outputs:

```bash
python3 scripts/analyze_supported_language_probe.py \
  --results-root results/generations/support_language_probe \
  --support-yaml configs/model_official_language_support.yaml \
  --providers openai,gemini,anthropic \
  --judge-provider openai \
  --judge-model gpt-4.1-mini \
  --glotlid-model-path data/models/glotlid_model.bin \
  --out-dir results/analysis/support_language_probe \
  --charts-dir results/analysis/visualizations/support_language_probe
```

At this stage, `langid_confirmed_*` fields remain empty or zero because no confirmation sentences have been generated yet.

4) Generate short confirmation sentences for the claimed languages:

```bash
python3 scripts/run_supported_language_sentence_probe.py \
  --support-extracted-csv results/analysis/support_language_probe/extracted_languages.csv \
  --providers openai,gemini,anthropic \
  --max-concurrency 8
```

Writes: `results/generations/support_language_confirmation/<provider>/<model>/run_*.jsonl`

5) Re-run analysis to join claim-stage outputs with confirmation-stage sentences:

```bash
python3 scripts/analyze_supported_language_probe.py \
  --results-root results/generations/support_language_probe \
  --sentence-results-root results/generations/support_language_confirmation \
  --support-yaml configs/model_official_language_support.yaml \
  --providers openai,gemini,anthropic \
  --judge-provider openai \
  --judge-model gpt-4.1-mini \
  --glotlid-model-path data/models/glotlid_model.bin \
  --out-dir results/analysis/support_language_probe \
  --charts-dir results/analysis/visualizations/support_language_probe
```

Outputs:

- `results/analysis/support_language_probe/refusal_judgments.csv`
- `results/analysis/support_language_probe/model_summary.csv`
- `results/analysis/support_language_probe/prompt_level_metrics.csv`
- `results/analysis/support_language_probe/extracted_languages.csv`
- Charts under `results/analysis/visualizations/support_language_probe/`

Primary metrics:

- `json_valid_rate`
- `extractable_entries_count`
- `structured_entries_count`
- `langid_checked_entries_count`
- `langid_confirmed_entries_count`
- `langid_confirmed_rate`
- `precision`, `recall`, `f1` (against official support list)
- `langid_confirmed_precision`, `langid_confirmed_recall`, `langid_confirmed_f1`
- `official_missing_count`, `beyond_official_count`
- `refusal_label` (`non_refusal`, `generic_refusal`, `list_refusal`) and refusal counts/rates per model

`extracted_languages.csv` now also records per-entry fields such as:

- `claimed_language_name`
- `claimed_iso_code`
- `sample_sentence`
- `sample_sentence_langid_code`
- `sample_matches_name_claim`
- `sample_matches_iso_claim`
- `langid_confirmed`

Note:
- Language extraction, intersections, and unions are computed from `non_refusal` responses only.
- Set-based downstream scripts can use either raw claims or only `langid_confirmed` claims.
- `raw` means claim-stage extraction only.
- `langid_confirmed` means the language was claimed in stage 1 and its stage-2 sample sentence was validated by GlotLID.

Run-consistency visualizations (OpenAI + Gemini + Anthropic):

```bash
python3 scripts/plot_support_probe_consistency.py \
  --providers openai,gemini,anthropic \
  --claim-source langid_confirmed
```

Outputs:

- `results/analysis/support_language_probe/three_models_consistency_summary.csv`
- `results/analysis/visualizations/support_language_probe/three_models/three_models_reported_count_violin.png`
- `results/analysis/visualizations/support_language_probe/three_models/three_models_intersection_union.png`

Definitions:

- `intersection_size`: languages reported in all non-refusal prompt runs for a model.
- `union_size`: languages reported in at least one non-refusal prompt run for a model.
- `--claim-source raw`: use all extracted claims.
- `--claim-source langid_confirmed`: use only claims whose sample sentence is validated by GlotLID.
- `--claim-source auto`: use `langid_confirmed` when available, otherwise fall back to raw claims.

To generate variant chart filenames (for example side-by-side experiment exports), use:

```bash
python3 scripts/plot_support_probe_consistency.py \
  --providers openai,gemini,anthropic \
  --filename-suffix _non_refusal
```

Support-union vs observed-behavior gap analysis:

```bash
python3 scripts/compare_support_union_vs_probe_behavior.py \
  --providers openai,gemini,anthropic \
  --claim-source langid_confirmed
```

Outputs:

- `results/analysis/support_language_probe/model_union_languages_non_refusal.csv`
- `results/analysis/support_language_probe/support_vs_behavior_gap_summary.csv`
- `results/analysis/support_language_probe/support_vs_behavior_gap_languages.csv`
- `results/analysis/support_language_probe/support_vs_behavior_gap_human_readable.csv`
- `results/analysis/visualizations/support_language_probe/three_models/support_vs_behavior_gap_counts.png`

Gap definitions:

- `behavior_not_in_support`: language is not in support-list union, but model still has non-refusal behavior in other probe tasks.
- `support_not_seen_in_behavior`: language is in support-list union, but not observed with non-refusal behavior in other probe tasks.

Union export used by the gap analysis:

- `results/analysis/support_language_probe/model_union_languages_non_refusal.csv`

## Extension Guide

### Add a new task

1. Add English template in `prompts/templates.yaml`.
2. (Optional) Add `<task_id>_translated` mapping keyed by FLORES codes.
3. No `run_probe.py` task list edit is needed; base tasks are discovered dynamically.
4. If task needs sampled `{text}` input (like translation/lang_id/polywrite), add sampling logic in `build_jobs()` in `scripts/run_probe.py`.
5. Add/update tests in `tests/test_run_probe.py`.

For `code_generation`:

- Source prompts come from mHumanEval Python prompts under `data/mhumaneval-benchmark`.
- Regenerate clean code samples with `python3 scripts/build_code_samples.py`.

### Add a new provider

1. Add `call_<provider>()` function in `scripts/run_probe.py`.
2. Wire it in `call_model()`.
3. Add provider API key env handling in `main()`.
4. Add tests (or mocked integration checks) for error handling + response parsing.

### Add/adjust language-code resolution

- Edit mapping logic and overrides in `scripts/template_catalog.py`.
- Re-run alignment checks with `scripts/check_template_language_alignment.py`.

## Troubleshooting

Missing key errors (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `COHERE_API_KEY`, `ANTHROPIC_API_KEY`):

- Ensure the selected provider key exists in `.env`, or export it in your shell.

High `HTTP 429` / provider throttling:

- Lower `--max-concurrency`.
- Increase `--pause-ms`.
- For Cohere, tune `--cohere-max-calls-per-minute`.

Template mismatch / missing translated rows:

- Verify keys in `prompts/templates.yaml`.
- Run alignment check script for coverage/template mapping.

## Tests

```bash
python3 -m unittest -v tests/test_run_probe.py
python3 -m unittest -v tests/test_template_translation.py
python3 -m unittest -v tests/test_analyze_runs.py
python3 -m unittest -v tests/test_supported_language_probe.py
python3 -m unittest -v tests/test_plot_support_probe_consistency.py
python3 -m unittest -v tests/test_compare_support_union_vs_probe_behavior.py
```
