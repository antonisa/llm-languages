# Preserved Results

The active `results/` tree keeps only the paper figures and compact input CSVs that are meant to be committed.

Archived local snapshots are kept out of Git in:

- `_archived_/results_20260327/`
- `_archived_/repo_surface_20260327/`

Rebuild preserved inputs from the archived local analysis artifacts:

```bash
./.venv/bin/python scripts/build_preserved_figure_inputs.py
```

Rerender the preserved figures from those compact inputs:

```bash
./.venv/bin/python scripts/render_preserved_figures_from_inputs.py
```

Preserved figure outputs:

- `analysis/visualizations/partb_temp07_full203/partb_main_takeaways.png`
- `analysis/visualizations/polywrite_overlap_sample_500/polywrite_long_tail_main.png`
- `analysis/visualizations/polywrite_overlap_sample_500/polywrite_slopegraph_taxonomy_classes.png`
- `analysis/visualizations/support_language_probe/five_models/three_models_violin_raw_vs_langid_confirmed_with_qwen.png`

Preserved input CSVs:

- `analysis/visualizations/partb_temp07_full203/partb_main_takeaways_input.csv`
- `analysis/polywrite_overlap_sample_500/polywrite_long_tail_main_input.csv`
- `analysis/polywrite_overlap_sample_500/polywrite_slopegraph_taxonomy_classes_input.csv`
- `analysis/support_language_probe/five_models/support_violin_plot_input.csv`
- `analysis/support_language_probe/five_models/language_support_awareness_stack_input.csv`
