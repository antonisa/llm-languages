#!/usr/bin/env python3
"""Build compact input CSVs for the preserved paper figures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_RESULTS = ROOT / "_archived_" / "results_20260327"

PARTB_REPAIRED_CSV = ARCHIVED_RESULTS / "analysis" / "visualizations" / "partb_temp07_full203" / "all_models_run_summary_repaired.csv"
PARTB_INPUT_CSV = ROOT / "results" / "analysis" / "visualizations" / "partb_temp07_full203" / "partb_main_takeaways_input.csv"

POLYWRITE_SUMMARY_CSV = ARCHIVED_RESULTS / "analysis" / "polywrite_overlap_sample_500" / "polywrite_long_tail_summary.csv"
POLYWRITE_TAXONOMY_CSV = ARCHIVED_RESULTS / "analysis" / "polywrite_overlap_sample_500" / "polywrite_language_taxonomy_classes.csv"
POLYWRITE_MAIN_INPUT_CSV = ROOT / "results" / "analysis" / "polywrite_overlap_sample_500" / "polywrite_long_tail_main_input.csv"
POLYWRITE_SLOPE_INPUT_CSV = ROOT / "results" / "analysis" / "polywrite_overlap_sample_500" / "polywrite_slopegraph_taxonomy_classes_input.csv"

SUPPORT_PROMPT_METRICS_CSV = ARCHIVED_RESULTS / "analysis" / "support_language_probe" / "prompt_level_metrics.csv"
SUPPORT_SUMMARY_CSV = ARCHIVED_RESULTS / "analysis" / "support_language_probe" / "five_models_consistency_summary_raw_vs_langid_confirmed.csv"
SUPPORT_VIOLIN_INPUT_CSV = ROOT / "results" / "analysis" / "support_language_probe" / "five_models" / "support_violin_plot_input.csv"
SUPPORT_STACK_INPUT_CSV = ROOT / "results" / "analysis" / "support_language_probe" / "five_models" / "language_support_awareness_stack_input.csv"


def build_partb_input() -> Path:
    df = pd.read_csv(PARTB_REPAIRED_CSV)
    PARTB_INPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PARTB_INPUT_CSV, index=False)
    return PARTB_INPUT_CSV


def build_polywrite_inputs() -> tuple[Path, Path]:
    summary = pd.read_csv(POLYWRITE_SUMMARY_CSV)
    taxonomy = pd.read_csv(POLYWRITE_TAXONOMY_CSV)

    translated = summary[summary["task_id"] == "polywrite_translated"].copy()
    translated = translated.merge(
        taxonomy[["target_language", "language_name", "taxonomy_name", "taxonomy_class"]],
        on=["target_language", "language_name"],
        how="left",
    )

    main_cols = [
        "model_key",
        "provider",
        "model_slug",
        "target_language",
        "language_name",
        "language_rank",
        "replicate_count",
        "lid_match_rate_mean",
        "lid_match_rate_std",
        "refusal_rate_mean",
        "refusal_rate_std",
    ]
    main_df = translated[main_cols].sort_values(["model_key", "language_rank", "target_language"]).reset_index(drop=True)
    POLYWRITE_MAIN_INPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    main_df.to_csv(POLYWRITE_MAIN_INPUT_CSV, index=False)

    class_df = (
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
    class_df.to_csv(POLYWRITE_SLOPE_INPUT_CSV, index=False)
    return POLYWRITE_MAIN_INPUT_CSV, POLYWRITE_SLOPE_INPUT_CSV


def build_support_inputs() -> tuple[Path, Path]:
    prompt_df = pd.read_csv(SUPPORT_PROMPT_METRICS_CSV)
    summary_df = pd.read_csv(SUPPORT_SUMMARY_CSV)
    partb_df = pd.read_csv(PARTB_INPUT_CSV)

    violin_rows: list[dict[str, object]] = []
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
        keep_cols = [
            "prompt_id",
            "reported_language_count",
        ]
        for row in run_prompt_df[keep_cols].itertuples(index=False):
            violin_rows.append(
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
    violin_df = pd.DataFrame(violin_rows)
    SUPPORT_VIOLIN_INPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    violin_df.to_csv(SUPPORT_VIOLIN_INPUT_CSV, index=False)

    stack_rows: list[dict[str, object]] = []
    for _, row in partb_df.iterrows():
        model_key = row["model_key"]
        for task_id in ("lang_id", "language_self_report"):
            for outcome in ("correct", "incorrect", "refusal", "non_refusal"):
                stack_rows.append(
                    {
                        "model_key": model_key,
                        "task_id": task_id,
                        "outcome": outcome,
                        "mean": row[f"{task_id}_{outcome}_mean"],
                        "std": row[f"{task_id}_{outcome}_std"],
                    }
                )
    stack_df = pd.DataFrame(stack_rows)
    stack_df.to_csv(SUPPORT_STACK_INPUT_CSV, index=False)
    return SUPPORT_VIOLIN_INPUT_CSV, SUPPORT_STACK_INPUT_CSV


def main() -> int:
    partb = build_partb_input()
    poly_main, poly_slope = build_polywrite_inputs()
    support_violin, support_stack = build_support_inputs()
    print(f"Wrote {partb}")
    print(f"Wrote {poly_main}")
    print(f"Wrote {poly_slope}")
    print(f"Wrote {support_violin}")
    print(f"Wrote {support_stack}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
