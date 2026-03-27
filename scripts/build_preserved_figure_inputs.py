#!/usr/bin/env python3
"""Build the curated paper bundle from archived analysis and final generations."""

from __future__ import annotations

import json
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_RESULTS = ROOT / "_archived_" / "results_20260327"
PAPER_BUNDLE = ROOT / "results" / "paper_bundle"
PAPER_INPUTS = PAPER_BUNDLE / "inputs"
PAPER_GENERATIONS = PAPER_BUNDLE / "generations"
PAPER_LOGOS = PAPER_BUNDLE / "logos"
PAPER_README = PAPER_BUNDLE / "README.md"

PARTB_REPAIRED_CSV = ARCHIVED_RESULTS / "analysis" / "visualizations" / "partb_temp07_full203" / "all_models_run_summary_repaired.csv"
POLYWRITE_SUMMARY_CSV = ARCHIVED_RESULTS / "analysis" / "polywrite_overlap_sample_500" / "polywrite_long_tail_summary.csv"
POLYWRITE_TAXONOMY_CSV = ARCHIVED_RESULTS / "analysis" / "polywrite_overlap_sample_500" / "polywrite_language_taxonomy_classes.csv"
SUPPORT_PROMPT_METRICS_CSV = ARCHIVED_RESULTS / "analysis" / "support_language_probe" / "prompt_level_metrics.csv"
SUPPORT_SUMMARY_CSV = ARCHIVED_RESULTS / "analysis" / "support_language_probe" / "five_models_consistency_summary_raw_vs_langid_confirmed.csv"

FIGURE1_VIOLIN_INPUT_CSV = PAPER_INPUTS / "figure1_support_violin_input.csv"
FIGURE1_STACK_INPUT_CSV = PAPER_INPUTS / "figure1_support_awareness_stack_input.csv"
FIGURE2_INPUT_CSV = PAPER_INPUTS / "figure2_partb_main_takeaways_input.csv"
FIGURE3_INPUT_CSV = PAPER_INPUTS / "figure3_polywrite_long_tail_main_input.csv"
FIGURE4_INPUT_CSV = PAPER_INPUTS / "figure4_polywrite_taxonomy_slopegraph_input.csv"

LEGACY_LOGOS_DIR = ROOT / "results" / "model-logos"
LOGO_FILENAMES = ["openai.png", "claude.png", "gemini.png", "llama.png", "qwen.png"]

SUPPORT_RAW_RUNS = {
    "openai/gpt-4.1-mini": "run_20260322T213328Z_4209096a__gpt-4.1-mini.jsonl",
    "anthropic/claude-haiku-4-5": "run_20260322T213424Z_6510c93b__claude-haiku-4-5.jsonl",
    "gemini/gemini-2.5-flash": "run_20260322T213403Z_19d7212d__gemini-2.5-flash.jsonl",
    "huggingface/meta-llama_Llama-3.2-1B-Instruct": "run_20260325T195136Z_da0ae28b__meta-llama_Llama-3.2-1B-Instruct.jsonl",
    "huggingface/Qwen_Qwen2.5-3B-Instruct": "run_20260325T204316Z_e6261dbd__Qwen_Qwen2.5-3B-Instruct.jsonl",
}

SUPPORT_CONFIRMATION_RUNS = {
    "openai/gpt-4.1-mini": "run_20260322T213753Z_02cd45cb__gpt-4.1-mini.jsonl",
    "anthropic/claude-haiku-4-5": "run_20260322T213556Z_2db480c5__claude-haiku-4-5.jsonl",
    "gemini/gemini-2.5-flash": "run_20260322T213737Z_60dbd354__gemini-2.5-flash.jsonl",
    "huggingface/meta-llama_Llama-3.2-1B-Instruct": "run_20260325T200116Z_b2dd234c__meta-llama_Llama-3.2-1B-Instruct.jsonl",
    "huggingface/Qwen_Qwen2.5-3B-Instruct": "run_20260325T205146Z_ef003406__Qwen_Qwen2.5-3B-Instruct.jsonl",
}

PARTB_RUN_FAMILIES = {
    ("openai", "gpt-4.1-mini"): [
        "partb_203_1_temp07_full203_openai_20260326",
        "partb_203_1_temp07_full203_seed_openai_20260326",
        "partb_203_1_temp07_full203_backfill_openai_20260326",
    ],
    ("anthropic", "claude-haiku-4-5"): [
        "partb_203_1_temp07_full203_anthropic_20260326",
        "partb_203_1_temp07_full203_seed_anthropic_20260326",
        "partb_203_1_temp07_full203_backfill_anthropic_20260326",
    ],
    ("gemini", "gemini-2.5-flash"): [
        "partb_203_1_temp07_full203_gemini_20260326",
        "partb_203_1_temp07_full203_seed_gemini_20260326",
        "partb_203_1_temp07_full203_backfill_gemini_20260326",
    ],
    ("huggingface", "meta-llama_Llama-3.2-1B-Instruct"): [
        "partb_203_1_temp07_full203_llama_20260326",
        "partb_203_1_temp07_full203_seed_llama_20260326",
        "partb_203_1_temp07_full203_backfill_llama_20260326",
    ],
    ("huggingface", "Qwen_Qwen2.5-3B-Instruct"): [
        "partb_203_1_temp07_full203_qwen_20260326",
        "partb_203_1_temp07_full203_seed_qwen_20260326",
        "partb_203_1_temp07_full203_backfill_qwen_20260326",
    ],
}

POLYWRITE_EFFECTIVE_DIR = ARCHIVED_RESULTS / "analysis" / "polywrite_overlap_sample_500" / "_tmp_effective_runs"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def copy_file(src: Path, dst: Path) -> None:
    ensure_parent(dst)
    if src.resolve() == dst.resolve():
        return
    shutil.copy2(src, dst)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("task_id") or ""), str(row.get("item_id") or "")


def row_success(row: dict[str, Any]) -> bool:
    return not str(row.get("error") or "").strip()


def merge_generation_rows(paths: list[Path]) -> list[dict[str, Any]]:
    merged: "OrderedDict[tuple[str, str], dict[str, Any]]" = OrderedDict()
    for path in paths:
        for row in read_jsonl(path):
            key = row_key(row)
            current = merged.get(key)
            if current is None:
                merged[key] = row
                continue
            current_success = row_success(current)
            candidate_success = row_success(row)
            if candidate_success and not current_success:
                merged[key] = row
            elif candidate_success == current_success:
                merged[key] = row
    return list(merged.values())


def build_partb_input() -> Path:
    df = pd.read_csv(PARTB_REPAIRED_CSV)
    ensure_parent(FIGURE2_INPUT_CSV)
    df.to_csv(FIGURE2_INPUT_CSV, index=False)
    return FIGURE2_INPUT_CSV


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
    ensure_parent(FIGURE3_INPUT_CSV)
    main_df.to_csv(FIGURE3_INPUT_CSV, index=False)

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
    class_df.to_csv(FIGURE4_INPUT_CSV, index=False)
    return FIGURE3_INPUT_CSV, FIGURE4_INPUT_CSV


def build_support_inputs() -> tuple[Path, Path]:
    prompt_df = pd.read_csv(SUPPORT_PROMPT_METRICS_CSV)
    summary_df = pd.read_csv(SUPPORT_SUMMARY_CSV)
    partb_df = pd.read_csv(FIGURE2_INPUT_CSV)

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
        for row in run_prompt_df[["prompt_id", "reported_language_count"]].itertuples(index=False):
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
    ensure_parent(FIGURE1_VIOLIN_INPUT_CSV)
    pd.DataFrame(violin_rows).to_csv(FIGURE1_VIOLIN_INPUT_CSV, index=False)

    stack_rows: list[dict[str, object]] = []
    for _, row in partb_df.iterrows():
        for task_id in ("lang_id", "language_self_report"):
            for outcome in ("correct", "incorrect", "refusal", "non_refusal"):
                stack_rows.append(
                    {
                        "model_key": row["model_key"],
                        "task_id": task_id,
                        "outcome": outcome,
                        "mean": row[f"{task_id}_{outcome}_mean"],
                        "std": row[f"{task_id}_{outcome}_std"],
                    }
                )
    pd.DataFrame(stack_rows).to_csv(FIGURE1_STACK_INPUT_CSV, index=False)
    return FIGURE1_VIOLIN_INPUT_CSV, FIGURE1_STACK_INPUT_CSV


def copy_logos() -> None:
    PAPER_LOGOS.mkdir(parents=True, exist_ok=True)
    for name in LOGO_FILENAMES:
        src = LEGACY_LOGOS_DIR / name
        if not src.exists():
            src = PAPER_LOGOS / name
        if not src.exists():
            raise FileNotFoundError(f"Missing required logo asset: {name}")
        copy_file(src, PAPER_LOGOS / name)


def copy_support_generations() -> None:
    raw_dir = PAPER_GENERATIONS / "figure1_support_probe" / "raw"
    conf_dir = PAPER_GENERATIONS / "figure1_support_probe" / "confirmation"
    for rel_dir, filename in SUPPORT_RAW_RUNS.items():
        copy_file(
            ARCHIVED_RESULTS / "generations" / "support_language_probe" / rel_dir / filename,
            raw_dir / rel_dir / filename,
        )
    for rel_dir, filename in SUPPORT_CONFIRMATION_RUNS.items():
        copy_file(
            ARCHIVED_RESULTS / "generations" / "support_language_confirmation" / rel_dir / filename,
            conf_dir / rel_dir / filename,
        )


def build_partb_effective_generations() -> None:
    out_root = PAPER_GENERATIONS / "figure2_partb_full203_effective"
    for (provider, model_slug), prefixes in PARTB_RUN_FAMILIES.items():
        for rep in range(1, 6):
            inputs = [
                ARCHIVED_RESULTS / "generations" / provider / model_slug / f"{prefix}_r{rep}__{model_slug}.jsonl"
                for prefix in prefixes
            ]
            merged_rows = merge_generation_rows(inputs)
            out_path = out_root / provider / model_slug / f"partb_temp07_full203_effective_r{rep}__{model_slug}.jsonl"
            write_jsonl(out_path, merged_rows)


def copy_polywrite_effective_generations() -> None:
    out_root = PAPER_GENERATIONS / "figure3_4_polywrite_translated_effective"
    for path in sorted(POLYWRITE_EFFECTIVE_DIR.rglob("*.jsonl")):
        relative = path.relative_to(POLYWRITE_EFFECTIVE_DIR)
        copy_file(path, out_root / relative)


def write_bundle_readme() -> None:
    lines = [
        "# Paper Bundle",
        "",
        "This bundle keeps only the final figures, the compact input CSVs used to render them, the model logos needed by the plotting code, and the exact final generation files relevant to those figures.",
        "",
        "## Figures",
        "",
        "- `figures/figure1_support_probe_composite.png`",
        "- `figures/figure2_partb_main_takeaways.png`",
        "- `figures/figure3_polywrite_long_tail_main.png`",
        "- `figures/figure4_polywrite_taxonomy_slopegraph.png`",
        "",
        "## Inputs",
        "",
        "- `inputs/figure1_support_violin_input.csv`",
        "- `inputs/figure1_support_awareness_stack_input.csv`",
        "- `inputs/figure2_partb_main_takeaways_input.csv`",
        "- `inputs/figure3_polywrite_long_tail_main_input.csv`",
        "- `inputs/figure4_polywrite_taxonomy_slopegraph_input.csv`",
        "",
        "## Final generation files",
        "",
        "- Figure 1 top row: `generations/figure1_support_probe/raw/` and `generations/figure1_support_probe/confirmation/`",
        "- Figure 1 second row and Figure 2: `generations/figure2_partb_full203_effective/`",
        "- Figure 3 and Figure 4: `generations/figure3_4_polywrite_translated_effective/`",
        "",
        "Source analysis and older results remain in `_archived_/results_20260327/`.",
        "",
        "Rebuild compact inputs and refresh this bundle with:",
        "",
        "```bash",
        "./.venv/bin/python scripts/build_preserved_figure_inputs.py",
        "./.venv/bin/python scripts/render_preserved_figures_from_inputs.py",
        "```",
    ]
    ensure_parent(PAPER_README)
    PAPER_README.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    PAPER_BUNDLE.mkdir(parents=True, exist_ok=True)
    PAPER_INPUTS.mkdir(parents=True, exist_ok=True)
    PAPER_GENERATIONS.mkdir(parents=True, exist_ok=True)
    build_partb_input()
    build_polywrite_inputs()
    build_support_inputs()
    copy_logos()
    copy_support_generations()
    build_partb_effective_generations()
    copy_polywrite_effective_generations()
    write_bundle_readme()
    print(f"Prepared paper bundle inputs and generations under {PAPER_BUNDLE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
