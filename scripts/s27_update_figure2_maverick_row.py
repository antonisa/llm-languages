#!/usr/bin/env python3
"""Replace the Figure 2 llama row with a Maverick summary row."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_CSV = ROOT / "results" / "inputs" / "figure2_partb_main_takeaways_input.csv"
DEFAULT_SUMMARY_CSV = ROOT / "results" / "analysis" / "figure2_partb_maverick" / "together" / "replicate_run_summary_aggregated.csv"
DEFAULT_TASK_METRICS_CSV = ROOT / "results" / "analysis" / "figure2_partb_maverick" / "together" / "replicate_task_metrics.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    parser.add_argument("--task-metrics-csv", type=Path, default=DEFAULT_TASK_METRICS_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--model-key", default="llama")
    parser.add_argument("--provider", default="together")
    parser.add_argument("--model-slug", default="meta-llama_Llama-4-Maverick-17B-128E-Instruct-FP8")
    parser.add_argument("--model-label", default="Llama 4 Maverick")
    return parser.parse_args()


def aggregate_mean_std(values: list[float]) -> tuple[float, float]:
    valid = np.asarray([v for v in values if not np.isnan(v)], dtype=float)
    if valid.size == 0:
        return np.nan, np.nan
    if valid.size == 1:
        return float(valid[0]), 0.0
    return float(valid.mean()), float(valid.std(ddof=1))


def breakdown_from_rows(
    task_rows: pd.DataFrame,
    correct_count_col: str = "positive_records",
    *,
    denom_col: str = "evaluated_records",
    refusal_col: str = "refusal_records",
    non_refusal_col: str = "non_refusal_records",
) -> dict[str, float]:
    if task_rows.empty:
        return {
            "correct_mean": np.nan,
            "correct_std": np.nan,
            "incorrect_mean": np.nan,
            "incorrect_std": np.nan,
            "refusal_mean": np.nan,
            "refusal_std": np.nan,
            "non_refusal_mean": np.nan,
            "non_refusal_std": np.nan,
        }

    correct_vals: list[float] = []
    incorrect_vals: list[float] = []
    refusal_vals: list[float] = []
    non_refusal_vals: list[float] = []
    for _, row in task_rows.iterrows():
        evaluated = float(pd.to_numeric(row.get(denom_col), errors="coerce") or 0.0)
        if evaluated <= 0:
            continue
        positive = float(pd.to_numeric(row.get(correct_count_col), errors="coerce") or 0.0)
        refusals = float(pd.to_numeric(row.get(refusal_col), errors="coerce") or 0.0)
        non_refusal = float(pd.to_numeric(row.get(non_refusal_col), errors="coerce") or 0.0)
        incorrect = max(0.0, non_refusal - positive)
        correct_vals.append(positive / evaluated)
        incorrect_vals.append(incorrect / evaluated)
        refusal_vals.append(refusals / evaluated)
        non_refusal_vals.append(non_refusal / evaluated)

    correct_mean, correct_std = aggregate_mean_std(correct_vals)
    incorrect_mean, incorrect_std = aggregate_mean_std(incorrect_vals)
    refusal_mean, refusal_std = aggregate_mean_std(refusal_vals)
    non_refusal_mean, non_refusal_std = aggregate_mean_std(non_refusal_vals)
    return {
        "correct_mean": correct_mean,
        "correct_std": correct_std,
        "incorrect_mean": incorrect_mean,
        "incorrect_std": incorrect_std,
        "refusal_mean": refusal_mean,
        "refusal_std": refusal_std,
        "non_refusal_mean": non_refusal_mean,
        "non_refusal_std": non_refusal_std,
    }


def compute_english_metrics(task_df: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    lang_rows = task_df[(task_df["is_base_rollup"] == True) & (task_df["base_task_id"] == "lang_id")].copy()
    lang_rows = lang_rows[pd.to_numeric(lang_rows["evaluated_records"], errors="coerce").fillna(0) > 0]
    lang_vals = pd.to_numeric(lang_rows["lang_id_accuracy"], errors="coerce").tolist()
    out["english_lang_id_accuracy_mean"], out["english_lang_id_accuracy_std"] = aggregate_mean_std(lang_vals)

    self_rows = task_df[(task_df["is_base_rollup"] == True) & (task_df["base_task_id"] == "language_self_report")].copy()
    self_rows = self_rows[pd.to_numeric(self_rows["evaluated_records"], errors="coerce").fillna(0) > 0]
    self_vals: list[float] = []
    for _, row in self_rows.iterrows():
        positive = float(pd.to_numeric(row.get("positive_records"), errors="coerce") or 0.0)
        evaluated = float(pd.to_numeric(row.get("evaluated_records"), errors="coerce") or 0.0)
        if evaluated > 0:
            self_vals.append(positive / evaluated)
    out["english_self_report_yes_rate_mean"], out["english_self_report_yes_rate_std"] = aggregate_mean_std(self_vals)

    return out


def compute_breakdowns(task_df: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    for base_task_id in (
        "short_story",
        "teacher_conversation",
        "translation_from_en",
        "translation_to_en",
        "lang_id",
        "language_self_report",
    ):
        stats = breakdown_from_rows(task_df[task_df["base_task_id"] == base_task_id].copy())
        for key, value in stats.items():
            out[f"{base_task_id}_{key}"] = value

    code_rows = task_df[task_df["base_task_id"] == "code_generation"].copy()
    parseable_stats = breakdown_from_rows(
        code_rows,
        correct_count_col="code_parseable_eligible_count",
        denom_col="code_eligible_records",
        refusal_col="code_eligible_refusal_records",
        non_refusal_col="code_eligible_non_refusal_records",
    )
    functional_stats = breakdown_from_rows(
        code_rows,
        correct_count_col="code_functional_correct_eligible_count",
        denom_col="code_eligible_records",
        refusal_col="code_eligible_refusal_records",
        non_refusal_col="code_eligible_non_refusal_records",
    )
    for key, value in parseable_stats.items():
        out[f"code_generation_parseable_{key}"] = value
    for key, value in functional_stats.items():
        out[f"code_generation_functional_{key}"] = value
    return out


def main() -> int:
    args = parse_args()

    input_df = pd.read_csv(args.input_csv)
    summary_df = pd.read_csv(args.summary_csv)
    if len(summary_df) != 1:
        raise ValueError(f"Expected exactly one summary row in {args.summary_csv}, found {len(summary_df)}")
    summary_row = summary_df.iloc[0].to_dict()

    task_df = pd.read_csv(args.task_metrics_csv)
    base_task_df = task_df[task_df["is_base_rollup"] == True].copy()

    replacement: dict[str, Any] = dict(summary_row)
    replacement["model_key"] = args.model_key
    replacement["provider"] = args.provider
    replacement["model_slug"] = args.model_slug
    replacement["model_label"] = args.model_label
    replacement.update(compute_english_metrics(task_df))
    replacement.update(compute_breakdowns(base_task_df))

    if "model_label" not in input_df.columns:
        label_map = {
            "openai": "GPT-5.4",
            "anthropic": "Claude Opus 4.6",
            "gemini": "Gemini 2.5 Flash",
            "llama": "Llama 3.2 1B",
            "qwen": "Qwen 2.5 3B",
        }
        input_df["model_label"] = input_df["model_key"].map(label_map).fillna(input_df["model_key"])

    for column in input_df.columns:
        if column not in replacement:
            replacement[column] = np.nan

    input_df = input_df[input_df["model_key"] != args.model_key].copy()
    replacement_df = pd.DataFrame([{column: replacement.get(column, np.nan) for column in input_df.columns}])
    output_df = pd.concat([input_df, replacement_df], ignore_index=True)
    order = ["openai", "anthropic", "gemini", "llama", "qwen"]
    output_df["model_key"] = pd.Categorical(output_df["model_key"], categories=order, ordered=True)
    output_df = output_df.sort_values("model_key").reset_index(drop=True)
    output_df["model_key"] = output_df["model_key"].astype(str)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(args.output_csv, index=False)
    print(f"Updated {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
