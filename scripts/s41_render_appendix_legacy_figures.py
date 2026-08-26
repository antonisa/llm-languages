#!/usr/bin/env python3
"""Render appendix comparison figures for the additional smaller-model set."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scripts import s19_render_preserved_figures_from_inputs as render_preserved
    from scripts import s17_plot_support_probe_consistency as support_plot
    from scripts import s18_plot_polywrite_long_tail as poly_plot
except ImportError:  # pragma: no cover
    import s19_render_preserved_figures_from_inputs as render_preserved  # type: ignore
    import s17_plot_support_probe_consistency as support_plot  # type: ignore
    import s18_plot_polywrite_long_tail as poly_plot  # type: ignore


ROOT = Path(__file__).resolve().parents[1]
REANALYSIS = ROOT / "results" / "analysis" / "appendix_additional_results_reanalysis"
APPENDIX_FIGURES = ROOT / "results" / "figures" / "appendix_additional_results_reanalysis"

LEGACY_SUPPORT_PROMPTS = REANALYSIS / "support_language_probe" / "prompt_level_metrics.csv"
LEGACY_SUPPORT_SUMMARY = REANALYSIS / "support_language_probe" / "consistency_summary_raw_vs_langid_confirmed.csv"
LEGACY_PARTB_INPUT = REANALYSIS / "inputs" / "figure2_partb_main_takeaways_input.csv"
LEGACY_POLYWRITE_SUMMARY = REANALYSIS / "polywrite" / "polywrite_long_tail_summary.csv"
LEGACY_POLYWRITE_TAXONOMY = REANALYSIS / "polywrite" / "polywrite_language_taxonomy_classes.csv"

LEGACY_SUPPORT_FIG = APPENDIX_FIGURES / "appendix_legacy_figure1_support_probe_composite.pdf"
LEGACY_PARTB_FIG = APPENDIX_FIGURES / "appendix_legacy_figure2_partb_main_takeaways.pdf"
LEGACY_SLOPE_FIG = APPENDIX_FIGURES / "appendix_legacy_figure4_polywrite_taxonomy_slopegraph.pdf"

LEGACY_MODEL_LABELS = {
    "openai": "GPT-4.1 mini",
    "anthropic": "Claude Haiku 4.5",
    "gemini": "Gemini 2.5 Flash",
    "llama": "Llama 3.2 1B",
    "qwen": "Qwen 2.5 3B",
}


def legacy_short_model_name(label: str) -> str:
    label_l = label.lower()
    if "gpt-4.1-mini" in label_l or "openai/" in label_l:
        return "GPT-4.1 mini"
    if "claude" in label_l:
        return "Claude Haiku 4.5"
    if "gemini" in label_l:
        return "Gemini 2.5 Flash"
    if "llama" in label_l:
        return "Llama 3.2 1B"
    if "qwen" in label_l:
        return "Qwen 2.5 3B"
    return label.split("/", 1)[-1]


def build_support_violin_input() -> pd.DataFrame:
    prompt_df = pd.read_csv(LEGACY_SUPPORT_PROMPTS)
    summary_df = pd.read_csv(LEGACY_SUPPORT_SUMMARY)
    rows: list[dict[str, object]] = []
    for summary in summary_df.itertuples(index=False):
        run_prompt_df = prompt_df[
            (prompt_df["provider"] == summary.provider)
            & (prompt_df["model_slug"] == summary.model_slug)
            & (prompt_df["run_id"] == summary.run_id)
        ].copy()
        if summary.claim_source == "raw":
            count_series = pd.to_numeric(run_prompt_df["extractable_entries_count"], errors="coerce").fillna(0).astype(int)
        else:
            count_series = pd.to_numeric(run_prompt_df["langid_confirmed_unique_count"], errors="coerce").fillna(0).astype(int)
        run_prompt_df = run_prompt_df.assign(reported_language_count=count_series)
        for row in run_prompt_df[["prompt_id", "reported_language_count"]].itertuples(index=False):
            rows.append(
                {
                    "claim_source": summary.claim_source,
                    "provider": summary.provider,
                    "model_slug": summary.model_slug,
                    "run_id": summary.run_id,
                    "prompt_id": row.prompt_id,
                    "reported_language_count": row.reported_language_count,
                    "num_runs": summary.num_runs,
                    "non_refusal_runs_used": summary.non_refusal_runs_used,
                    "refusal_count": summary.refusal_count,
                    "generic_refusal_count": summary.generic_refusal_count,
                    "list_refusal_count": summary.list_refusal_count,
                    "intersection_size": summary.intersection_size,
                    "union_size": summary.union_size,
                    "stability_ratio": summary.stability_ratio,
                    "min_count": summary.min_count,
                    "median_count": summary.median_count,
                    "max_count": summary.max_count,
                    "mean_count": summary.mean_count,
                }
            )
    return pd.DataFrame(rows)


def build_support_stack_input() -> pd.DataFrame:
    fig2_df = pd.read_csv(LEGACY_PARTB_INPUT)
    rows: list[dict[str, object]] = []
    for _, row in fig2_df.iterrows():
        for task_id in ("lang_id", "language_self_report"):
            for outcome in ("correct", "incorrect", "refusal", "non_refusal"):
                rows.append(
                    {
                        "model_key": row["model_key"],
                        "task_id": task_id,
                        "outcome": outcome,
                        "mean": row[f"{task_id}_{outcome}_mean"],
                        "std": row[f"{task_id}_{outcome}_std"],
                    }
                )
    return pd.DataFrame(rows)


def build_polywrite_slope_input() -> pd.DataFrame:
    summary_df = pd.read_csv(LEGACY_POLYWRITE_SUMMARY)
    taxonomy_df = pd.read_csv(LEGACY_POLYWRITE_TAXONOMY)
    translated = summary_df[summary_df["task_id"] == "polywrite_translated"].copy()
    translated = translated.merge(
        taxonomy_df[["target_language", "language_name", "taxonomy_class"]],
        on=["target_language", "language_name"],
        how="left",
    )
    out = (
        translated.groupby(["model_key", "taxonomy_class"], dropna=False)
        .agg(
            language_count=("target_language", "nunique"),
            lid_match_rate_mean=("lid_match_rate_mean", "mean"),
            lid_match_rate_std=("lid_match_rate_std", "mean"),
            languages=("language_name", lambda vals: "; ".join(sorted(set(str(v) for v in vals)))),
        )
        .reset_index()
        .sort_values(["model_key", "taxonomy_class"])
        .reset_index(drop=True)
    )
    out["model_label"] = out["model_key"].map(LEGACY_MODEL_LABELS)
    return out


def main() -> int:
    original_support_short_name = support_plot.short_model_name
    original_poly_labels = poly_plot.MODEL_LABELS.copy()
    original_support_violin = render_preserved.SUPPORT_VIOLIN_INPUT_CSV
    original_support_stack = render_preserved.SUPPORT_STACK_INPUT_CSV
    original_support_fig = render_preserved.SUPPORT_FIGURE
    original_partb_input = render_preserved.PARTB_INPUT_CSV
    original_partb_fig = render_preserved.PARTB_FIGURE
    original_slope_input = render_preserved.POLYWRITE_SLOPE_INPUT_CSV
    original_slope_fig = render_preserved.POLYWRITE_SLOPE_FIGURE

    APPENDIX_FIGURES.mkdir(parents=True, exist_ok=True)

    try:
        support_plot.short_model_name = legacy_short_model_name
        poly_plot.MODEL_LABELS.update(LEGACY_MODEL_LABELS)

        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="") as handle:
            support_violin_tmp = Path(handle.name)
            build_support_violin_input().to_csv(handle, index=False)
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="") as handle:
            support_stack_tmp = Path(handle.name)
            build_support_stack_input().to_csv(handle, index=False)
        render_preserved.SUPPORT_VIOLIN_INPUT_CSV = support_violin_tmp
        render_preserved.SUPPORT_STACK_INPUT_CSV = support_stack_tmp
        render_preserved.SUPPORT_FIGURE = LEGACY_SUPPORT_FIG
        print(f"Wrote {render_preserved.render_support_composite()}")

        render_preserved.PARTB_INPUT_CSV = LEGACY_PARTB_INPUT
        render_preserved.PARTB_FIGURE = LEGACY_PARTB_FIG
        print(f"Wrote {render_preserved.render_partb()}")

        legacy_slope_df = build_polywrite_slope_input()
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="") as handle:
            legacy_slope_tmp = Path(handle.name)
            legacy_slope_df.to_csv(handle, index=False)
        render_preserved.POLYWRITE_SLOPE_INPUT_CSV = legacy_slope_tmp
        render_preserved.POLYWRITE_SLOPE_FIGURE = LEGACY_SLOPE_FIG
        print(f"Wrote {render_preserved.render_polywrite_slope(compact=False)}")
    finally:
        support_plot.short_model_name = original_support_short_name
        poly_plot.MODEL_LABELS = original_poly_labels
        render_preserved.SUPPORT_VIOLIN_INPUT_CSV = original_support_violin
        render_preserved.SUPPORT_STACK_INPUT_CSV = original_support_stack
        render_preserved.SUPPORT_FIGURE = original_support_fig
        render_preserved.PARTB_INPUT_CSV = original_partb_input
        render_preserved.PARTB_FIGURE = original_partb_fig
        render_preserved.POLYWRITE_SLOPE_INPUT_CSV = original_slope_input
        render_preserved.POLYWRITE_SLOPE_FIGURE = original_slope_fig

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
