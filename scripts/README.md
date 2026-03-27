# Script Order

The numbered files in this directory are workflow aliases.

They point to the same implementation files but make the intended order visible at a glance without breaking Python imports.

## Numbered workflow

- `01_template_catalog.py`
- `02_generate_translated_templates.py`
- `03_run_probe.py`
- `04_analyze_runs.py`
- `05_generate_support_list_prompts.py`
- `06_run_supported_language_probe.py`
- `07_analyze_supported_language_probe.py`
- `08_run_supported_language_sentence_probe.py`
- `09_summarize_partb_replicates.py`
- `10_merge_partb_generation_jsonl.py`
- `11_build_polywrite_overlap_sample.py`
- `12_build_polywrite_overlap_sample_results.sh`
- `13_build_partb_full203_results.sh`
- `14_build_preserved_figure_inputs.py`
- `15_plot_style.py`
- `16_plot_partb_replicate_takeaways.py`
- `17_plot_support_probe_consistency.py`
- `18_plot_polywrite_long_tail.py`
- `19_render_preserved_figures_from_inputs.py`
- `20_run_probe_api.sbatch`
- `21_run_probe_shard.sbatch`

## Current paper workflow

```bash
./.venv/bin/python scripts/14_build_preserved_figure_inputs.py
./.venv/bin/python scripts/19_render_preserved_figures_from_inputs.py
```

## Notes

- The unnumbered filenames remain the source of truth for imports and compatibility.
- The numbered files are symlink aliases for clean discovery, not separate implementations.
