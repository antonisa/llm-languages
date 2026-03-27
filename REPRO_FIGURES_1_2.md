# Preserved Figure Repro

The active `results/` tree now keeps only:

- four paper figures
- the compact CSV inputs needed to rerender them
- model-logo assets used by the plots

Everything else from `results/` was moved to:

- `_archived_/results_20260327/`

Unused `configs/`, `data/`, and `scripts/` from the old full workflow were moved to:

- `_archived_/repo_surface_20260327/`

## Preserved Figures

- Figure 1 composite:
  - `results/analysis/visualizations/support_language_probe/five_models/three_models_violin_raw_vs_langid_confirmed_with_qwen.png`
- Figure 2:
  - `results/analysis/visualizations/partb_temp07_full203/partb_main_takeaways.png`
- PolyWrite long-tail main:
  - `results/analysis/visualizations/polywrite_overlap_sample_500/polywrite_long_tail_main.png`
- PolyWrite taxonomy slopegraph:
  - `results/analysis/visualizations/polywrite_overlap_sample_500/polywrite_slopegraph_taxonomy_classes.png`

## Preserved Inputs

- Figure 1 composite:
  - `results/analysis/support_language_probe/five_models/support_violin_plot_input.csv`
  - `results/analysis/support_language_probe/five_models/language_support_awareness_stack_input.csv`
- Figure 2:
  - `results/analysis/visualizations/partb_temp07_full203/partb_main_takeaways_input.csv`
- PolyWrite long-tail main:
  - `results/analysis/polywrite_overlap_sample_500/polywrite_long_tail_main_input.csv`
- PolyWrite taxonomy slopegraph:
  - `results/analysis/polywrite_overlap_sample_500/polywrite_slopegraph_taxonomy_classes_input.csv`

## Rebuild Commands

Regenerate the compact input CSVs:

```bash
./.venv/bin/python scripts/build_preserved_figure_inputs.py
```

That script now reads the archived source analysis files from `_archived_/results_20260327/`.

Rerender all four preserved figures from those inputs only:

```bash
./.venv/bin/python scripts/render_preserved_figures_from_inputs.py
```

## Kept Result Assets

- `results/model-logos/`

Those logo files are still in the active tree because the preserved figures use them directly.
