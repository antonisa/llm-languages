# LLM Language Probing

This repo contains the trimmed workflow that leads to the current paper figures.

The active surface keeps:

- probing scripts needed to generate the final runs
- analysis and plotting scripts needed to rebuild the final figures
- the compact result inputs, final curated generations, and logos used by those figures

Older results, bulky intermediate analysis, and unused workflow surface were moved under:

- `_archived_/results_20260327/`
- `_archived_/results_surface_cleanup_20260327/`
- `_archived_/repo_surface_20260327/`

## Current Figures

The active figure set is:

- `results/figures/figure1_support_probe_composite.png`
- `results/figures/figure2_partb_main_takeaways.png`
- `results/figures/figure3_polywrite_long_tail_main.png`
- `results/figures/figure4_polywrite_taxonomy_slopegraph.png`

The compact inputs used to rerender them are:

- `results/inputs/figure1_support_violin_input.csv`
- `results/inputs/figure1_support_awareness_stack_input.csv`
- `results/inputs/figure2_partb_main_takeaways_input.csv`
- `results/inputs/figure3_polywrite_long_tail_main_input.csv`
- `results/inputs/figure4_polywrite_taxonomy_slopegraph_input.csv`

The curated final generations kept for inspection are:

- `results/generations/figure1_support_probe/raw/`
- `results/generations/figure1_support_probe/confirmation/`
- `results/generations/figure2_partb_full203_effective/`
- `results/generations/figure3_4_polywrite_translated_effective/`

Model logos used by the plots live in:

- `results/logos/`

## Rebuild The Preserved Figures

Rebuild the compact inputs from archived source analysis:

```bash
./.venv/bin/python scripts/s14_build_preserved_figure_inputs.py
```

Rerender all active figures from the compact inputs:

```bash
./.venv/bin/python scripts/s19_render_preserved_figures_from_inputs.py
```

`s14_build_preserved_figure_inputs.py` reads the archived source analysis from `_archived_/results_20260327/` and refreshes the active `results/` surface.

## Active Workflow Scripts

The numbered `scripts/` layout is the only active script surface.

### Prompt and probe generation

- `scripts/s01_template_catalog.py`
- `scripts/s02_generate_translated_templates.py`
- `scripts/s03_run_probe.py`
- `scripts/s05_generate_support_list_prompts.py`
- `scripts/s06_run_supported_language_probe.py`
- `scripts/s08_run_supported_language_sentence_probe.py`
- `scripts/s20_run_probe_api.sbatch`
- `scripts/s21_run_probe_shard.sbatch`

### Analysis and aggregation

- `scripts/s04_analyze_runs.py`
- `scripts/s07_analyze_supported_language_probe.py`
- `scripts/s09_summarize_partb_replicates.py`
- `scripts/s10_merge_partb_generation_jsonl.py`
- `scripts/s11_build_polywrite_overlap_sample.py`
- `scripts/s12_build_polywrite_overlap_sample_results.sh`
- `scripts/s13_build_partb_full203_results.sh`
- `scripts/s14_build_preserved_figure_inputs.py`

### Plotting

- `scripts/s15_plot_style.py`
- `scripts/s16_plot_partb_replicate_takeaways.py`
- `scripts/s17_plot_support_probe_consistency.py`
- `scripts/s18_plot_polywrite_long_tail.py`
- `scripts/s19_render_preserved_figures_from_inputs.py`

## Active Configs

Only the configs still relevant to the current workflow remain active:

- `configs/probe_spec.yaml`
- `configs/model_official_language_support.yaml`

Unused legacy config surface was archived.

## Data Surface

The clean-sample coverage files were flattened to `data/`:

- `data/final_language_coverage.csv`
- `data/language_coverage.csv`
- `data/code/`
- `data/monolingual/`
- `data/parallel/`

Large source-data trees and older recreated data remain archived.

## Metric Notes

- Part A LangID confirmation uses GlotLID.
- Part B `language_self_report` counts as accurate only when the model says `yes` and the language is in that model's Part A LangID-verified support set.
- Main run analysis normalizes `cmn -> zho` and `arb -> ara` for LangID matching.
- The Part B code panel uses stacked `Parseable` and `Functional` bars.
- The PolyWrite paper figures use the `polywrite_translated` setting.

## PolyWrite Status

For the final sampled PolyWrite translated evaluation:

- OpenAI: `5/5` replicates complete
- Anthropic: `5/5` replicates complete
- Gemini: `5/5` replicates complete
- Llama: `5/5` replicates complete
- Qwen: `5/5` replicates complete

## Environment

Install:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy env template:

```bash
cp .env.example .env
```

Provider/model env vars are read by `scripts/s03_run_probe.py`.

## Results Provenance

If you want to inspect the full underlying generations later, use:

- `results/generations/` for the curated active final files
- `_archived_/results_20260327/` for older analysis artifacts and broader result history

The active `results/` tree is intentionally small and paper-focused.
