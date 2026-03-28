# Results

This directory keeps the canonical paper figures, the compact input CSVs used to render them, the model logos needed by the plotting code, and the curated generations and analysis for the retained reruns.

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
- Figure 1 Maverick replacement: `generations/figure1_support_probe_maverick/raw/` and `generations/figure1_support_probe_maverick/confirmation/`
- Figure 1 Qwen 397B replacement: `generations/figure1_support_probe_qwen397b/raw/` and `generations/figure1_support_probe_qwen397b/confirmation/`
- Figure 1 stop-reason diagnostic rerun: `generations/figure1_support_probe_stopreason/raw/` and `generations/figure1_support_probe_stopreason/confirmation/`
- Figure 1 second-row Maverick rerun: `generations/figure1_partb_maverick_effective/`
- Figure 2 canonical runs: `generations/figure2_partb_full203_effective/`
- Figure 2 Maverick rerun: `generations/figure2_partb_maverick_effective/`
- Figures 3 and 4 canonical runs: `generations/figure3_4_polywrite_translated_effective/`

## Diagnostic analysis files

- Figure 1 stop-reason diagnostic summaries: `analysis/figure1_support_probe_stopreason/`
- Figure 1 stop-reason diagnostic figure: `analysis/visualizations/figure1_support_probe_stopreason/figure1_support_probe_composite_stopreason.png`
- Figure 1 Maverick summaries: `analysis/figure1_support_probe_maverick/`
- Figure 1 Qwen 397B summaries: `analysis/figure1_support_probe_qwen397b/`
- Figure 2 Maverick summaries: `analysis/figure2_partb_maverick/`
- Figure 2 Qwen 397B summaries: `analysis/figure2_partb_qwen397b/`
- Figures 3 and 4 Maverick summaries: `analysis/figure3_4_polywrite_maverick/`
- Figures 3 and 4 Qwen 397B summaries: `analysis/figure3_4_polywrite_qwen397b/`

Source analysis and older results remain in `_archived_/results_20260327/`.

Rebuild compact inputs and refresh this bundle with:

```bash
./.venv/bin/python scripts/s14_build_preserved_figure_inputs.py
./.venv/bin/python scripts/s19_render_preserved_figures_from_inputs.py
```
