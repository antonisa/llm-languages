# Paper Bundle

This bundle keeps only the final figures, the compact input CSVs used to render them, the model logos needed by the plotting code, and the exact final generation files relevant to those figures.

## Figures

- `figures/figure1_support_probe_composite.png`
- `figures/figure2_partb_main_takeaways.png`
- `figures/figure3_polywrite_long_tail_main.png`
- `figures/figure4_polywrite_taxonomy_slopegraph.png`

## Inputs

- `inputs/figure1_support_violin_input.csv`
- `inputs/figure1_support_awareness_stack_input.csv`
- `inputs/figure2_partb_main_takeaways_input.csv`
- `inputs/figure3_polywrite_long_tail_main_input.csv`
- `inputs/figure4_polywrite_taxonomy_slopegraph_input.csv`

## Final generation files

- Figure 1 top row: `generations/figure1_support_probe/raw/` and `generations/figure1_support_probe/confirmation/`
- Figure 1 second row and Figure 2: `generations/figure2_partb_full203_effective/`
- Figure 3 and Figure 4: `generations/figure3_4_polywrite_translated_effective/`

Source analysis and older results remain in `_archived_/results_20260327/`.

Rebuild compact inputs and refresh this bundle with:

```bash
./.venv/bin/python scripts/s14_build_preserved_figure_inputs.py
./.venv/bin/python scripts/s19_render_preserved_figures_from_inputs.py
```
