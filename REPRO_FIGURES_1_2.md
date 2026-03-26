# Figure 1 / Figure 2 Repro Scope

This repo has been trimmed to keep the material needed to reproduce:

- Figure 1: `results/analysis/visualizations/support_language_probe/five_models/three_models_violin_raw_vs_langid_confirmed_with_qwen.png`
- Figure 2: `results/analysis/visualizations/partb_temp07_full203/partb_main_takeaways.png`

## Kept

- Core runtime/config:
  - `README.md`
  - `requirements.txt`
  - `configs/`
  - `prompts/templates.yaml`
  - `prompts/supported_language_list_prompts.jsonl`
- Data needed by the two pipelines:
  - `data/clean_samples/`
  - `data/mhumaneval-benchmark/`
  - `data/models/`
- Figure 1 scripts:
  - `scripts/generate_support_list_prompts.py`
  - `scripts/run_supported_language_probe.py`
  - `scripts/run_supported_language_sentence_probe.py`
  - `scripts/analyze_supported_language_probe.py`
  - `scripts/plot_support_probe_consistency.py`
  - `scripts/plot_style.py`
- Figure 2 scripts:
  - `scripts/run_probe.py`
  - `scripts/analyze_runs.py`
  - `scripts/summarize_partb_replicates.py`
  - `scripts/build_partb_full203_results.sh`
  - `scripts/merge_partb_generation_jsonl.py`
  - `scripts/plot_partb_replicate_takeaways.py`
  - `scripts/template_catalog.py`
  - `scripts/generate_translated_templates.py`
  - `scripts/run_probe_api.sbatch`
  - `scripts/run_probe_shard.sbatch`
- Slurm wrappers used for the two figure pipelines:
  - `slurm/qwen_parta_pipeline.sh`
  - `slurm/qwen_parta_finish.sh`
  - `slurm/submit_partb_temp07_replicates.sh`
  - `slurm/submit_partb_full203_backfills.sh`
- Result artifacts kept for repro without rerunning unrelated experiments:
  - `results/generations/support_language_probe/`
  - `results/generations/support_language_confirmation/`
  - `results/generations/*/*partb_203_1_temp07_full203*`
  - `results/analysis/support_language_probe/`
  - `results/analysis/partb_temp07_full203/`
  - `results/analysis/visualizations/support_language_probe/`
  - `results/analysis/visualizations/partb_temp07_full203/`
  - `results/model-logos/`

## Archived

Anything outside the Figure 1 / Figure 2 repro surface was moved under `_archived_/`, preserving relative paths.

## Main Commands

Figure 1:

```bash
python3 scripts/analyze_supported_language_probe.py \
  --results-root results/generations/support_language_probe \
  --sentence-results-root results/generations/support_language_confirmation \
  --providers openai,gemini,anthropic,huggingface \
  --out-dir results/analysis/support_language_probe \
  --charts-dir results/analysis/visualizations/support_language_probe

python3 scripts/plot_support_probe_consistency.py \
  --providers openai,gemini,anthropic,huggingface \
  --out-summary-csv results/analysis/support_language_probe/five_models_consistency_summary.csv \
  --out-comparison-summary-csv results/analysis/support_language_probe/five_models_consistency_summary_raw_vs_langid_confirmed.csv \
  --charts-dir results/analysis/visualizations/support_language_probe/five_models \
  --filename-suffix _with_qwen
```

Figure 2:

```bash
PYTHON_BIN=./.venv/bin/python bash scripts/build_partb_full203_results.sh

./.venv/bin/python scripts/plot_partb_replicate_takeaways.py \
  --all-models-csv results/analysis/partb_temp07_full203/all_models_run_summary_aggregated.csv \
  --analysis-root results/analysis/partb_temp07_full203 \
  --out-dir results/analysis/visualizations/partb_temp07_full203 \
  --gemini-repaired-csv /tmp/does_not_exist_g.csv \
  --anthropic-repaired-csv /tmp/does_not_exist_a.csv \
  --no-repair-overrides
```
