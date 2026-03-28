#!/usr/bin/env python3
"""Replace Figure 3/4 llama rows with Maverick PolyWrite summary rows."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY_CSV = ROOT / "results" / "analysis" / "figure3_4_polywrite_maverick" / "polywrite_long_tail_summary.csv"
DEFAULT_TAXONOMY_CSV = ROOT / "results" / "analysis" / "figure3_4_polywrite_maverick" / "polywrite_language_taxonomy_classes.csv"
DEFAULT_FIG3_INPUT = ROOT / "results" / "inputs" / "figure3_polywrite_long_tail_main_input.csv"
DEFAULT_FIG4_INPUT = ROOT / "results" / "inputs" / "figure4_polywrite_taxonomy_slopegraph_input.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    parser.add_argument("--taxonomy-csv", type=Path, default=DEFAULT_TAXONOMY_CSV)
    parser.add_argument("--figure3-input", type=Path, default=DEFAULT_FIG3_INPUT)
    parser.add_argument("--figure4-input", type=Path, default=DEFAULT_FIG4_INPUT)
    parser.add_argument("--model-key", default="llama")
    parser.add_argument("--provider", default="together")
    parser.add_argument("--model-slug", default="meta-llama_Llama-4-Maverick-17B-128E-Instruct-FP8")
    parser.add_argument("--model-label", default="Llama 4 Maverick")
    return parser.parse_args()


def replace_rows(df: pd.DataFrame, replacement: pd.DataFrame, model_key: str) -> pd.DataFrame:
    out = df[df["model_key"] != model_key].copy()
    out = pd.concat([out, replacement], ignore_index=True)
    order = ["openai", "anthropic", "gemini", "llama", "qwen"]
    out["model_key"] = pd.Categorical(out["model_key"], categories=order, ordered=True)
    sort_cols = [c for c in ["model_key", "language_rank", "target_language", "taxonomy_class"] if c in out.columns]
    out = out.sort_values(sort_cols).reset_index(drop=True)
    out["model_key"] = out["model_key"].astype(str)
    return out


def main() -> int:
    args = parse_args()

    summary = pd.read_csv(args.summary_csv)
    taxonomy = pd.read_csv(args.taxonomy_csv)

    translated = summary[
        (summary["task_id"] == "polywrite_translated")
        & (summary["model_key"] == args.model_key)
    ].copy()
    translated = translated.merge(
        taxonomy[["target_language", "language_name", "taxonomy_name", "taxonomy_class"]],
        on=["target_language", "language_name"],
        how="left",
    )

    fig3_cols = [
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
    fig3_replacement = translated[fig3_cols].copy()
    fig3_replacement["model_key"] = args.model_key
    fig3_replacement["provider"] = args.provider
    fig3_replacement["model_slug"] = args.model_slug
    fig3_replacement["model_label"] = args.model_label

    fig3_current = pd.read_csv(args.figure3_input)
    if "model_label" not in fig3_current.columns:
        fig3_current["model_label"] = fig3_current["model_key"].map(
            {
                "openai": "GPT-4.1 mini",
                "anthropic": "Claude Haiku 4.5",
                "gemini": "Gemini 2.5 Flash",
                "llama": "Llama 3.2 1B",
                "qwen": "Qwen 2.5 3B",
            }
        )
    for col in fig3_current.columns:
        if col not in fig3_replacement.columns:
            fig3_replacement[col] = pd.NA
    fig3_replacement = fig3_replacement[fig3_current.columns]
    fig3_out = replace_rows(fig3_current, fig3_replacement, args.model_key)
    args.figure3_input.parent.mkdir(parents=True, exist_ok=True)
    fig3_out.to_csv(args.figure3_input, index=False)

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
    class_df["model_key"] = args.model_key
    class_df["model_label"] = args.model_label

    fig4_current = pd.read_csv(args.figure4_input)
    if "model_label" not in fig4_current.columns:
        fig4_current["model_label"] = fig4_current["model_key"].map(
            {
                "openai": "GPT-4.1 mini",
                "anthropic": "Claude Haiku 4.5",
                "gemini": "Gemini 2.5 Flash",
                "llama": "Llama 3.2 1B",
                "qwen": "Qwen 2.5 3B",
            }
        )
    for col in fig4_current.columns:
        if col not in class_df.columns:
            class_df[col] = pd.NA
    class_df = class_df[fig4_current.columns]
    fig4_out = replace_rows(fig4_current, class_df, args.model_key)
    args.figure4_input.parent.mkdir(parents=True, exist_ok=True)
    fig4_out.to_csv(args.figure4_input, index=False)

    print(f"Updated {args.figure3_input}")
    print(f"Updated {args.figure4_input}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
