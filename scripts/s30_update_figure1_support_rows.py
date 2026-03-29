#!/usr/bin/env python3
"""Replace one model's Figure 1 rows from support-probe and Part B summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_CSV = ROOT / "results" / "analysis" / "figure1_support_probe_qwen397b" / "prompt_level_metrics.csv"
DEFAULT_SUMMARY_CSV = ROOT / "results" / "analysis" / "figure1_support_probe_qwen397b" / "three_models_consistency_summary_raw_vs_langid_confirmed.csv"
DEFAULT_VIOLIN_CSV = ROOT / "results" / "inputs" / "figure1_support_violin_input.csv"
DEFAULT_STACK_CSV = ROOT / "results" / "inputs" / "figure1_support_awareness_stack_input.csv"
DEFAULT_FIG2_CSV = ROOT / "results" / "inputs" / "figure2_partb_main_takeaways_input.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-csv", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--figure2-csv", type=Path, default=DEFAULT_FIG2_CSV)
    parser.add_argument("--violin-csv", type=Path, default=DEFAULT_VIOLIN_CSV)
    parser.add_argument("--stack-csv", type=Path, default=DEFAULT_STACK_CSV)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model-slug", required=True)
    return parser.parse_args()


MODEL_ORDER = ["openai", "anthropic", "gemini", "llama", "qwen"]


def infer_model_key(provider: str, model_slug: str) -> str:
    label = f"{provider}/{model_slug}".lower()
    if "openai/" in label or "gpt-" in label:
        return "openai"
    if "anthropic/" in label or "claude" in label:
        return "anthropic"
    if "gemini" in label:
        return "gemini"
    if "llama" in label:
        return "llama"
    if "qwen" in label:
        return "qwen"
    return label


def replace_violin_rows(args: argparse.Namespace) -> None:
    prompt_df = pd.read_csv(args.prompt_csv)
    summary_df = pd.read_csv(args.summary_csv)
    current_df = pd.read_csv(args.violin_csv)

    kept_rows = current_df[
        current_df.apply(lambda row: infer_model_key(str(row["provider"]), str(row["model_slug"])) != args.model_key, axis=1)
    ].copy()

    summary_df = summary_df[
        (summary_df["provider"] == args.provider)
        & (summary_df["model_slug"] == args.model_slug)
    ].copy()
    prompt_df = prompt_df[
        (prompt_df["provider"] == args.provider)
        & (prompt_df["model_slug"] == args.model_slug)
    ].copy()

    new_rows: list[dict[str, object]] = []
    for summary in summary_df.itertuples(index=False):
        run_prompt_df = prompt_df[prompt_df["run_id"] == summary.run_id].copy()
        if summary.claim_source == "raw":
            count_series = pd.to_numeric(run_prompt_df["extractable_entries_count"], errors="coerce").fillna(0).astype(int)
        else:
            count_series = pd.to_numeric(run_prompt_df["langid_confirmed_unique_count"], errors="coerce").fillna(0).astype(int)
        run_prompt_df = run_prompt_df.assign(reported_language_count=count_series)
        for row in run_prompt_df[["prompt_id", "reported_language_count"]].itertuples(index=False):
            new_rows.append(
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

    out = pd.concat([kept_rows, pd.DataFrame(new_rows)], ignore_index=True)
    out["_model_key"] = out.apply(lambda row: infer_model_key(str(row["provider"]), str(row["model_slug"])), axis=1)
    out["_claim_rank"] = out["claim_source"].map({"langid_confirmed": 0, "raw": 1}).fillna(9)
    out["_model_key"] = pd.Categorical(out["_model_key"], categories=MODEL_ORDER, ordered=True)
    out = out.sort_values(["_claim_rank", "_model_key", "provider", "model_slug", "prompt_id"]).drop(columns=["_claim_rank", "_model_key"])
    args.violin_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.violin_csv, index=False)


def replace_stack_rows(args: argparse.Namespace) -> None:
    fig2_df = pd.read_csv(args.figure2_csv)
    current_df = pd.read_csv(args.stack_csv)
    replacement_row = fig2_df[fig2_df["model_key"] == args.model_key]
    if replacement_row.empty:
        raise ValueError(f"No row with model_key={args.model_key} in {args.figure2_csv}")
    row = replacement_row.iloc[0]

    kept_rows = current_df[current_df["model_key"] != args.model_key].copy()
    stack_rows: list[dict[str, object]] = []
    for task_id in ("lang_id", "language_self_report"):
        for outcome in ("correct", "incorrect", "refusal", "non_refusal"):
            stack_rows.append(
                {
                    "model_key": args.model_key,
                    "task_id": task_id,
                    "outcome": outcome,
                    "mean": row[f"{task_id}_{outcome}_mean"],
                    "std": row[f"{task_id}_{outcome}_std"],
                }
            )
    out = pd.concat([kept_rows, pd.DataFrame(stack_rows)], ignore_index=True)
    out["_model_key"] = pd.Categorical(out["model_key"], categories=MODEL_ORDER, ordered=True)
    out["_task_rank"] = out["task_id"].map({"lang_id": 0, "language_self_report": 1}).fillna(9)
    out["_outcome_rank"] = out["outcome"].map({"correct": 0, "incorrect": 1, "refusal": 2, "non_refusal": 3}).fillna(9)
    out = out.sort_values(["_model_key", "_task_rank", "_outcome_rank"]).drop(columns=["_model_key", "_task_rank", "_outcome_rank"])
    args.stack_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.stack_csv, index=False)


def main() -> int:
    args = parse_args()
    replace_violin_rows(args)
    replace_stack_rows(args)
    print(f"Updated {args.violin_csv}")
    print(f"Updated {args.stack_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
