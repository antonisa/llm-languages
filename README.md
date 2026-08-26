# LLM Language Probing

## Reproduce From Scratch

If you downloaded the anonymous repository and want a clean reproduction path, use this order.

1. Create a Python environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Create your local environment file:

```bash
cp .env.example .env
```

3. Fill in the provider keys you actually plan to use in `.env`.

Notes:

- You only need API keys if you want to rerun model generations.
- The repository already includes the curated `results/` tree used for the current figures.
- The multilingual code benchmark used for the code-generation panel is already included under `data/mhumaneval-benchmark/`.

4. To rerender the current canonical figures from the compact shipped inputs:

```bash
./.venv/bin/python scripts/s19_render_preserved_figures_from_inputs.py
```

The additional smaller-model comparison figures used in the paper appendix are
rebuilt from the shipped reanalysis with:

```bash
./.venv/bin/python scripts/s41_render_appendix_legacy_figures.py
```

5. To rebuild the compact figure-input CSVs from the archived baseline analysis and then rerender:

```bash
./.venv/bin/python scripts/s14_build_preserved_figure_inputs.py
./.venv/bin/python scripts/s19_render_preserved_figures_from_inputs.py
```

6. To rebuild the measurement audits added during rebuttal, run the following
on an allocated compute node (not a login node):

```bash
./.venv/bin/python scripts/s42_build_rebuttal_audits.py
```

This aggregates the checked-in COMETKiwi prompt scores and reruns GlotLID on
the ten local reference samples per language. Compact outputs are written to
`results/analysis/rebuttal_audits/`. To rescore all translated prompts from
scratch, install `unbabel-comet` in a GPU environment and run:

```bash
./.venv/bin/python scripts/s43_score_prompt_translations_cometkiwi.py \
  --gpus 1 --allow-model-download
```

7. To rerun generations yourself, set the provider/model fields in `.env` and use the active scripts in `scripts/`, especially:

- `scripts/s03_run_probe.py` for the multilingual task families
- `scripts/s06_run_supported_language_probe.py` for the support-list probe

Practical distinction:

- `results/inputs/` + `results/figures/` are enough to reproduce the paper-facing plots
- `results/generations/` + `results/analysis/` are the shipped experiment artifacts behind those plots
- provider API access is only needed if you want to regenerate or extend those artifacts

## Generation Paths Used For The Current Visualizations

If you want to manually inspect the generations behind the current canonical figures, start here.

Figure 1 row 1 support-probe generations:

- `results/generations/figure1_support_probe_gpt54/raw/`
- `results/generations/figure1_support_probe_gpt54/confirmation/`
- `results/generations/figure1_support_probe_opus46/raw/`
- `results/generations/figure1_support_probe_opus46/confirmation/`
- `results/generations/figure1_support_probe_gemini31flashlite/raw/`
- `results/generations/figure1_support_probe_gemini31flashlite/confirmation/`
- `results/generations/figure1_support_probe_maverick/raw/`
- `results/generations/figure1_support_probe_maverick/confirmation/`
- `results/generations/figure1_support_probe_qwen397b/raw/`
- `results/generations/figure1_support_probe_qwen397b/confirmation/`

Figure 1 row 2 and Figure 2 generations:

- `results/generations/figure2_partb_full203_effective/anthropic/claude-opus-4-6/`
- `results/generations/figure2_partb_full203_effective/gemini/gemini-3.1-flash-lite-preview/`
- `results/generations/figure2_partb_full203_effective/openai/gpt-5.4/`
- `results/generations/figure2_partb_maverick_effective/together/meta-llama_Llama-4-Maverick-17B-128E-Instruct-FP8/`
- `results/generations/figure2_partb_full203_effective/together/Qwen_Qwen3.5-397B-A17B/`

Figures 3 and 4 PolyWrite generations:

- `results/generations/figure3_4_polywrite_translated_effective/anthropic/claude-opus-4-6/`
- `results/generations/figure3_4_polywrite_translated_effective/gemini/gemini-3.1-flash-lite-preview/`
- `results/generations/figure3_4_polywrite_translated_effective/openai/gpt-5.4/`
- `results/generations/figure3_4_polywrite_translated_effective/together/meta-llama_Llama-4-Maverick-17B-128E-Instruct-FP8/`
- `results/generations/figure3_4_polywrite_translated_effective/together/Qwen_Qwen3.5-397B-A17B/`

Notes:

- Figure 1 row 2 is derived from the `lang_id` and `language_self_report` tasks in the Figure 2 run families above.
- The paper-facing rendered outputs are in `results/figures/`, and the compact plotting inputs are in `results/inputs/`.

This repo contains the trimmed workflow that leads to the current paper figures.

The active surface keeps:

- probing scripts needed to generate the kept runs
- analysis and plotting scripts needed to rebuild the figures
- the curated `results/` surface with canonical figure inputs, figures, and experiment-specific generations

Older results, bulky intermediate analysis, and unused workflow surface were moved under:

- `_archived_/results_20260327/`
- `_archived_/results_surface_cleanup_20260327/`
- `_archived_/repo_surface_20260327/`

## Current Canonical Figures

The current paper references these main figure assets:

- `results/figures/figure1_support_probe_composite.pdf`
- `results/figures/figure2_partb_main_takeaways.pdf`
- `results/figures/figure4_polywrite_taxonomy_slopegraph.pdf`

The paper appendix uses the smaller-model comparison PDFs under
`results/figures/appendix_additional_results_reanalysis/`. These are rendered
by `scripts/s41_render_appendix_legacy_figures.py` from the checked-in
`results/analysis/appendix_additional_results_reanalysis/` inputs.

The PNG files beside the main PDFs are repository previews.
`results/figures/figure3_polywrite_long_tail_main.pdf` and the appendix Figure
3 counterpart remain available as supplementary long-tail views.

The compact inputs used to rerender them are:

- `results/inputs/figure1_support_violin_input.csv`
- `results/inputs/figure1_support_awareness_stack_input.csv`
- `results/inputs/figure2_partb_main_takeaways_input.csv`
- `results/inputs/figure3_polywrite_long_tail_main_input.csv`
- `results/inputs/figure4_polywrite_taxonomy_slopegraph_input.csv`

These canonical figures now reflect the final replacement set with:

- `Llama 4 Maverick` replacing the old small Llama row
- `Qwen 3.5 397B` replacing the old small Qwen row

## Results Layout

`results/` is organized into:

- `results/figures/`
- `results/inputs/`
- `results/generations/`
- `results/analysis/`
- `results/logos/`

The kept generation families are:

- `results/generations/figure1_support_probe/`
- `results/generations/figure1_support_probe_gpt54/`
- `results/generations/figure1_support_probe_opus46/`
- `results/generations/figure1_support_probe_gemini31flashlite/`
- `results/generations/figure1_support_probe_stopreason/`
- `results/generations/figure1_support_probe_maverick/`
- `results/generations/figure1_support_probe_qwen397b/`
- `results/generations/figure1_partb_maverick_effective/`
- `results/generations/figure2_partb_full203_effective/`
- `results/generations/figure2_partb_maverick_effective/`
- `results/generations/figure3_4_polywrite_translated_effective/`

The kept experiment-specific analysis folders are:

- `results/analysis/figure1_support_probe_stopreason/`
- `results/analysis/figure1_support_probe_maverick/`
- `results/analysis/figure1_support_probe_qwen397b/`
- `results/analysis/figure1_partb_maverick/`
- `results/analysis/figure2_partb_maverick/`
- `results/analysis/figure2_partb_qwen397b/`
- `results/analysis/figure3_4_polywrite_maverick/`
- `results/analysis/figure3_4_polywrite_qwen397b/`

The Figure 1 stop-reason diagnostic visualization lives in:

- `results/analysis/visualizations/figure1_support_probe_stopreason/figure1_support_probe_composite_stopreason.png`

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

`s14_build_preserved_figure_inputs.py` reads the archived source analysis from `_archived_/results_20260327/` and refreshes the baseline compact `results/` surface. The kept experiment-specific reruns in `results/generations/` and `results/analysis/` are additive to that baseline.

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
- `scripts/s42_build_rebuttal_audits.py`
- `scripts/s43_score_prompt_translations_cometkiwi.py`

### Plotting

- `scripts/s15_plot_style.py`
- `scripts/s16_plot_partb_replicate_takeaways.py`
- `scripts/s17_plot_support_probe_consistency.py`
- `scripts/s18_plot_polywrite_long_tail.py`
- `scripts/s19_render_preserved_figures_from_inputs.py`
- `scripts/s41_render_appendix_legacy_figures.py`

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

If you want to inspect underlying generations later, use:

- `results/generations/` for the curated active experiment files
- `results/analysis/` for kept analysis summaries and diagnostics
- `_archived_/results_20260327/` for older analysis artifacts and broader result history

The active `results/` tree is intentionally compact and paper-focused.
