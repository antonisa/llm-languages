#!/usr/bin/env python3
"""Create run-consistency plots for support-language probe outputs."""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Patch
from PIL import Image
try:
    from scripts.s15_plot_style import apply_repo_plot_style
    from scripts import s16_plot_partb_replicate_takeaways as partb_plot
except ImportError:  # pragma: no cover
    from s15_plot_style import apply_repo_plot_style  # type: ignore
    import s16_plot_partb_replicate_takeaways as partb_plot  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "results"
LOGOS_DIR = RESULTS_ROOT / "logos"
DEFAULT_PROMPT_METRICS = ROOT / "results" / "analysis" / "support_language_probe" / "prompt_level_metrics.csv"
DEFAULT_EXTRACTED = ROOT / "results" / "analysis" / "support_language_probe" / "extracted_languages.csv"
DEFAULT_OUT_SUMMARY = ROOT / "results" / "analysis" / "support_language_probe" / "three_models_consistency_summary.csv"
DEFAULT_OUT_COMPARISON_SUMMARY = (
    ROOT / "results" / "analysis" / "support_language_probe" / "three_models_consistency_summary_raw_vs_langid_confirmed.csv"
)
DEFAULT_CHARTS_DIR = RESULTS_ROOT / "figures"
DEFAULT_PARTB_SUMMARY_CSV = ROOT / "results" / "analysis" / "visualizations" / "partb_temp07_full203" / "all_models_run_summary_repaired.csv"

RUN_TS_RE = re.compile(r"run_(\d{8}T\d{6}Z)_[0-9a-f]{8}")
MODEL_PLOT_ORDER = ["openai", "anthropic", "gemini", "llama", "qwen"]

apply_repo_plot_style(plt)
SAVEFIG_DPI = 600


def pdf_out(path: Path) -> Path:
    return path.with_suffix(".pdf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-csv", type=Path, default=DEFAULT_PROMPT_METRICS)
    parser.add_argument("--extracted-csv", type=Path, default=DEFAULT_EXTRACTED)
    parser.add_argument("--providers", default="openai,gemini,anthropic")
    parser.add_argument("--out-summary-csv", type=Path, default=DEFAULT_OUT_SUMMARY)
    parser.add_argument("--out-comparison-summary-csv", type=Path, default=DEFAULT_OUT_COMPARISON_SUMMARY)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    parser.add_argument("--expected-runs", type=int, default=20)
    parser.add_argument("--jitter-seed", type=int, default=42)
    parser.add_argument("--partb-summary-csv", type=Path, default=DEFAULT_PARTB_SUMMARY_CSV)
    parser.add_argument(
        "--claim-source",
        choices=["auto", "raw", "langid_confirmed"],
        default="auto",
        help="Which extracted-language rows count toward intersection/union.",
    )
    parser.add_argument("--filename-suffix", default="", help="Optional suffix appended before .pdf (e.g. _non_refusal).")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def logo_path_for_label(label: str) -> Path | None:
    label_l = label.lower()
    if "openai/" in label_l or "gpt-" in label_l:
        path = LOGOS_DIR / "openai.png"
    elif "anthropic/" in label_l or "claude" in label_l:
        path = LOGOS_DIR / "claude.png"
    elif "gemini/" in label_l or "gemini" in label_l:
        path = LOGOS_DIR / "gemini.png"
    elif "qwen" in label_l:
        path = LOGOS_DIR / "qwen.png"
    elif "llama" in label_l:
        path = LOGOS_DIR / "llama.png"
    else:
        return None
    return path if path.exists() else None


def model_plot_rank(label: str) -> tuple[int, str]:
    label_l = label.lower()
    for idx, token in enumerate(MODEL_PLOT_ORDER):
        if token in label_l:
            return (idx, label_l)
    return (len(MODEL_PLOT_ORDER), label_l)


def short_model_name(label: str) -> str:
    label_l = label.lower()
    if "maverick" in label_l:
        return "Llama 4 Maverick"
    if "gemini-3.1-flash-lite" in label_l or "3.1-flash-lite-preview" in label_l:
        return "Gemini 3.1 Flash-Lite"
    if "gemini-3.1-pro" in label_l or "3.1-pro-preview" in label_l:
        return "Gemini 3.1 Pro"
    if "qwen3.5-397b" in label_l or "397b-a17b" in label_l:
        return "Qwen 3.5 397B"
    if "gpt-5.4" in label_l:
        return "GPT-5.4"
    if "gpt-4.1-mini" in label_l or "openai/" in label_l:
        return "GPT-5.4"
    if "claude-opus-4-6" in label_l or "opus 4.6" in label_l:
        return "Claude Opus 4.6"
    if "claude" in label_l:
        return "Claude Haiku 4.5"
    if "gemini" in label_l:
        return "Gemini 2.5 Flash"
    if "llama" in label_l:
        return "Llama 3.2 1B"
    if "qwen" in label_l:
        return "Qwen 2.5 3B"
    return label.split("/", 1)[-1]


def add_model_logos(ax: Any, positions: list[float], labels: list[str], zoom: float = 0.042, y: float = -0.005) -> None:
    for pos, label in zip(positions, labels):
        logo_path = logo_path_for_label(label)
        if logo_path is None:
            continue
        image = Image.open(logo_path).convert("RGBA")
        image_box = OffsetImage(image, zoom=zoom)
        annotation = AnnotationBbox(
            image_box,
            (pos, y),
            xycoords=("data", "axes fraction"),
            frameon=False,
            box_alignment=(0.5, 1.0),
            annotation_clip=False,
        )
        ax.add_artist(annotation)


def add_model_name_boxes(ax: Any, positions: list[float], labels: list[str], y: float = -0.145) -> None:
    bbox_props = dict(
        facecolor="lightgrey",
        edgecolor="grey",
        alpha=0.75,
        boxstyle="round",
        pad=0.28,
    )
    for pos, label in zip(positions, labels):
        ax.text(
            pos,
            y,
            short_model_name(label),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=9,
            bbox=bbox_props,
            clip_on=False,
        )


def style_axes(ax: Any) -> None:
    ax.set_title("")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.3)
    ax.tick_params(axis="y", labelsize=12)
    ax.tick_params(axis="x", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def parse_run_sort_key(run_id: str) -> tuple[int, str]:
    m = RUN_TS_RE.search(run_id or "")
    if not m:
        return (0, run_id or "")
    ts = m.group(1)
    return (1, ts)


def choose_latest_error_free_judged_runs(prompt_rows: list[dict[str, str]], provider: str) -> list[tuple[str, str]]:
    provider_rows = [r for r in prompt_rows if (r.get("provider") or "").strip().lower() == provider]
    if not provider_rows:
        return []

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in provider_rows:
        key = ((row.get("model_slug") or "").strip(), (row.get("run_id") or "").strip())
        grouped[key].append(row)

    eligible_by_model: dict[str, tuple[str, str, tuple[int, str], int]] = {}
    for (model_slug, run_id), rows in grouped.items():
        if not model_slug or not run_id:
            continue
        if any((r.get("error") or "").strip() for r in rows):
            continue
        if any((r.get("refusal_label") or "").strip() not in {"non_refusal", "generic_refusal", "list_refusal"} for r in rows):
            continue
        candidate = (model_slug, run_id, parse_run_sort_key(run_id), len(rows))
        current = eligible_by_model.get(model_slug)
        if current is None or (candidate[3], candidate[2]) > (current[3], current[2]):
            eligible_by_model[model_slug] = candidate

    if not eligible_by_model:
        return []

    eligible = sorted(eligible_by_model.values(), key=lambda x: (x[0], x[2]), reverse=False)
    return [(model_slug, run_id) for model_slug, run_id, _, _ in eligible]


def include_extracted_row(row: dict[str, str], claim_source: str) -> bool:
    if claim_source == "raw":
        return True
    if claim_source == "langid_confirmed":
        return int(float((row.get("langid_confirmed") or "0").strip() or 0)) > 0
    if claim_source == "auto":
        if "langid_confirmed" not in row:
            return True
        return int(float((row.get("langid_confirmed") or "0").strip() or 0)) > 0
    raise ValueError(f"Unsupported claim_source: {claim_source}")


def compute_consistency(
    extracted_rows: list[dict[str, str]],
    prompt_rows: list[dict[str, str]],
    selections: list[tuple[str, str, str]],
    claim_source: str = "auto",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_prompt_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for provider, model_slug, run_id in selections:
        prompt_rows_for_run = [
            r
            for r in prompt_rows
            if (r.get("provider") or "").strip().lower() == provider
            and (r.get("model_slug") or "").strip() == model_slug
            and (r.get("run_id") or "").strip() == run_id
        ]

        total_runs = len(prompt_rows_for_run)
        non_refusal_prompt_ids = {
            (r.get("prompt_id") or "").strip()
            for r in prompt_rows_for_run
            if (r.get("refusal_label") or "").strip() == "non_refusal"
        }
        non_refusal_prompt_ids.discard("")

        refusal_count = sum(1 for r in prompt_rows_for_run if (r.get("refusal_label") or "").strip() in {"generic_refusal", "list_refusal"})
        generic_refusal_count = sum(1 for r in prompt_rows_for_run if (r.get("refusal_label") or "").strip() == "generic_refusal")
        list_refusal_count = sum(1 for r in prompt_rows_for_run if (r.get("refusal_label") or "").strip() == "list_refusal")

        by_prompt: dict[str, set[str]] = {pid: set() for pid in sorted(non_refusal_prompt_ids)}
        for row in extracted_rows:
            if (row.get("provider") or "").strip().lower() != provider:
                continue
            if (row.get("model_slug") or "").strip() != model_slug:
                continue
            if (row.get("run_id") or "").strip() != run_id:
                continue
            if not include_extracted_row(row, claim_source):
                continue
            prompt_id = (row.get("prompt_id") or "").strip()
            if prompt_id not in by_prompt:
                continue
            code = (row.get("language_code") or "").strip().lower()
            if code:
                by_prompt[prompt_id].add(code)

        prompt_ids = sorted(by_prompt.keys())

        for prompt_id in prompt_ids:
            codes = by_prompt[prompt_id]
            per_prompt_rows.append(
                {
                    "provider": provider,
                    "model_slug": model_slug,
                    "run_id": run_id,
                    "prompt_id": prompt_id,
                    "reported_language_count": len(codes),
                }
            )

        if prompt_ids:
            sets = [by_prompt[p] for p in prompt_ids]
            intersection = set(sets[0])
            union = set()
            for s in sets:
                intersection &= s
                union |= s
            counts = [len(by_prompt[p]) for p in prompt_ids]
            inter_n = len(intersection)
            union_n = len(union)
            min_count = min(counts)
            median_count = float(median(counts))
            max_count = max(counts)
            mean_count = round(float(mean(counts)), 6)
        else:
            inter_n = 0
            union_n = 0
            min_count = 0
            median_count = 0.0
            max_count = 0
            mean_count = 0.0

        summary_rows.append(
            {
                "provider": provider,
                "model_slug": model_slug,
                "run_id": run_id,
                "num_runs": total_runs,
                "non_refusal_runs_used": len(prompt_ids),
                "refusal_count": refusal_count,
                "generic_refusal_count": generic_refusal_count,
                "list_refusal_count": list_refusal_count,
                "intersection_size": inter_n,
                "union_size": union_n,
                "stability_ratio": round((inter_n / union_n), 6) if union_n else 0.0,
                "min_count": min_count,
                "median_count": median_count,
                "max_count": max_count,
                "mean_count": mean_count,
            }
        )

    return per_prompt_rows, summary_rows


def plot_violin(
    per_prompt_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    charts_dir: Path,
    jitter_seed: int,
    filename_suffix: str,
) -> Path:
    charts_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[int]] = defaultdict(list)
    for row in per_prompt_rows:
        label = f"{row['provider']}/{row['model_slug']}"
        grouped[label].append(int(row["reported_language_count"]))

    labels = sorted(grouped.keys(), key=model_plot_rank)
    data = [grouped[l] for l in labels]
    summary_by_label: dict[str, dict[str, Any]] = {
        f"{row['provider']}/{row['model_slug']}": row for row in summary_rows
    }

    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 2.2), 5.4))
    if data:
        parts = ax.violinplot(data, showmeans=True, showextrema=True, widths=0.8)
        for body in parts["bodies"]:
            body.set_alpha(0.45)

        rng = random.Random(jitter_seed)
        for i, vals in enumerate(data, start=1):
            xs = [i + (rng.random() - 0.5) * 0.18 for _ in vals]
            ax.scatter(xs, vals, s=18, alpha=0.75, color="#1f2937")

    # Per-model reference lines for set overlap scale.
    for i, label in enumerate(labels, start=1):
        row = summary_by_label.get(label)
        if not row:
            continue
        inter = float(row.get("intersection_size") or 0)
        union = float(row.get("union_size") or 0)
        x0, x1 = i - 0.34, i + 0.34
        ax.hlines(inter, x0, x1, colors="#2b8cbe", linewidth=2.0, zorder=4)
        ax.hlines(union, x0, x1, colors="#31a354", linewidth=2.0, zorder=4)
        ax.text(x1 + 0.02, inter, f"I={int(inter)}", color="#2b8cbe", fontsize=8, va="center")
        ax.text(x1 + 0.02, union, f"U={int(union)}", color="#31a354", fontsize=8, va="center")

    positions = list(range(1, len(labels) + 1))
    ax.set_xticks(positions)
    ax.set_xticklabels([""] * len(labels))
    ax.set_ylabel("Reported supportd-language count", fontsize=12)
    style_axes(ax)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#2b8cbe", lw=2, label="Intersection size"),
            Line2D([0], [0], color="#31a354", lw=2, label="Union size"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=True,
        fancybox=True,
        framealpha=0.9,
        edgecolor="black",
        fontsize=10,
    )
    add_model_logos(ax, positions, labels)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.27, top=0.84)

    out = pdf_out(charts_dir / f"three_models_reported_count_violin{filename_suffix}.pdf")
    fig.savefig(out, dpi=SAVEFIG_DPI)
    plt.close(fig)
    return out


def plot_intersection_union(summary_rows: list[dict[str, Any]], charts_dir: Path, filename_suffix: str) -> Path:
    charts_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(summary_rows, key=lambda r: model_plot_rank(f"{r['provider']}/{r['model_slug']}"))
    labels = [f"{r['provider']}/{r['model_slug']}" for r in rows]
    inter = [int(r["intersection_size"]) for r in rows]
    union = [int(r["union_size"]) for r in rows]

    x = list(range(len(labels)))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 2.2), 5.2))
    b1 = ax.bar([i - width / 2 for i in x], inter, width=width, label="Intersection (non-refusal runs)", color="#2b8cbe")
    b2 = ax.bar([i + width / 2 for i in x], union, width=width, label="Union (non-refusal runs)", color="#31a354")

    for bar in list(b1) + list(b2):
        h = int(bar.get_height())
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, str(h), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([""] * len(labels))
    ax.set_ylabel("Number of languages", fontsize=12)
    style_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True, fancybox=True, framealpha=0.9, edgecolor="black", fontsize=10)
    add_model_logos(ax, x, labels)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.27, top=0.84)

    out = pdf_out(charts_dir / f"three_models_intersection_union{filename_suffix}.pdf")
    fig.savefig(out, dpi=SAVEFIG_DPI)
    plt.close(fig)
    return out


def plot_claim_source_comparison(
    *,
    per_prompt_rows_raw: list[dict[str, Any]],
    summary_rows_raw: list[dict[str, Any]],
    per_prompt_rows_confirmed: list[dict[str, Any]],
    summary_rows_confirmed: list[dict[str, Any]],
    charts_dir: Path,
    jitter_seed: int,
    filename_suffix: str,
    partb_summary_csv: Path,
) -> Path:
    charts_dir.mkdir(parents=True, exist_ok=True)

    grouped_raw: dict[str, list[int]] = defaultdict(list)
    grouped_confirmed: dict[str, list[int]] = defaultdict(list)
    for row in per_prompt_rows_raw:
        grouped_raw[f"{row['provider']}/{row['model_slug']}"].append(int(row["reported_language_count"]))
    for row in per_prompt_rows_confirmed:
        grouped_confirmed[f"{row['provider']}/{row['model_slug']}"].append(int(row["reported_language_count"]))

    labels = sorted(set(grouped_raw) | set(grouped_confirmed), key=model_plot_rank)
    summary_raw_by_label = {f"{row['provider']}/{row['model_slug']}": row for row in summary_rows_raw}
    summary_confirmed_by_label = {f"{row['provider']}/{row['model_slug']}": row for row in summary_rows_confirmed}

    base_positions = list(range(1, len(labels) + 1))
    raw_positions = [p - 0.18 for p in base_positions]
    confirmed_positions = [p + 0.18 for p in base_positions]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(max(8.5, len(labels) * 2.45), 9.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.25, 0.95]},
    )
    ax = axes[0]

    raw_data = [grouped_raw.get(label, []) for label in labels]
    confirmed_data = [grouped_confirmed.get(label, []) for label in labels]

    if any(raw_data):
        raw_parts = ax.violinplot(raw_data, positions=raw_positions, showmeans=True, showextrema=True, widths=0.28)
        for body in raw_parts["bodies"]:
            body.set_facecolor("#94a3b8")
            body.set_edgecolor("#475569")
            body.set_alpha(0.45)
        rng = random.Random(jitter_seed)
        for pos, vals in zip(raw_positions, raw_data):
            xs = [pos + (rng.random() - 0.5) * 0.08 for _ in vals]
            ax.scatter(xs, vals, s=14, alpha=0.55, color="#475569")

    if any(confirmed_data):
        confirmed_parts = ax.violinplot(
            confirmed_data, positions=confirmed_positions, showmeans=True, showextrema=True, widths=0.28
        )
        for body in confirmed_parts["bodies"]:
            body.set_facecolor("#f59e0b")
            body.set_edgecolor("#b45309")
            body.set_alpha(0.4)
        rng = random.Random(jitter_seed + 1)
        for pos, vals in zip(confirmed_positions, confirmed_data):
            xs = [pos + (rng.random() - 0.5) * 0.08 for _ in vals]
            ax.scatter(xs, vals, s=14, alpha=0.55, color="#b45309")

    for pos, label in zip(raw_positions, labels):
        row = summary_raw_by_label.get(label)
        if not row:
            continue
        inter = float(row.get("intersection_size") or 0)
        union = float(row.get("union_size") or 0)
        x0, x1 = pos - 0.11, pos + 0.11
        ax.hlines(inter, x0, x1, colors="#2563eb", linewidth=1.8, zorder=5)
        ax.hlines(union, x0, x1, colors="#16a34a", linewidth=1.8, zorder=5)
        ax.text(pos, union + 1.3, f"U={int(union)}", color="#16a34a", fontsize=8, ha="center", va="bottom")
        ax.text(pos, inter - 1.3, f"I={int(inter)}", color="#2563eb", fontsize=8, ha="center", va="top")

    for pos, label in zip(confirmed_positions, labels):
        row = summary_confirmed_by_label.get(label)
        if not row:
            continue
        inter = float(row.get("intersection_size") or 0)
        union = float(row.get("union_size") or 0)
        x0, x1 = pos - 0.11, pos + 0.11
        ax.hlines(inter, x0, x1, colors="#1d4ed8", linewidth=2.2, zorder=5)
        ax.hlines(union, x0, x1, colors="#15803d", linewidth=2.2, zorder=5)
        ax.text(pos, union + 1.3, f"U={int(union)}", color="#15803d", fontsize=8, ha="center", va="bottom")
        ax.text(pos, inter - 1.3, f"I={int(inter)}", color="#1d4ed8", fontsize=8, ha="center", va="top")

    ax.set_xticks(base_positions)
    ax.set_xticklabels([""] * len(labels))
    ax.set_ylabel("Reported supportd-language count", fontsize=12)
    style_axes(ax)
    ax.legend(
        handles=[
            Patch(facecolor="#94a3b8", edgecolor="#475569", alpha=0.45, label="Raw"),
            Patch(facecolor="#f59e0b", edgecolor="#b45309", alpha=0.4, label="LangID verified"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.995),
        ncol=2,
        frameon=True,
        fancybox=True,
        framealpha=0.9,
        edgecolor="black",
        fontsize=10,
    )
    ax.set_xticklabels([""] * len(labels))

    if not partb_summary_csv.exists():
        raise FileNotFoundError(f"Missing Part B repaired summary CSV: {partb_summary_csv}")
    partb_df = pd.read_csv(partb_summary_csv)
    partb_df["model_key"] = pd.Categorical(partb_df["model_key"], categories=partb_plot.MODEL_ORDER, ordered=True)
    partb_df = partb_df.sort_values("model_key").reset_index(drop=True)
    partb_df = partb_df[partb_df["model_key"].isin(MODEL_PLOT_ORDER)].copy()

    ax2 = axes[1]
    partb_plot.style_axes(ax2)
    ax2.axhline(1.0, color="black", linewidth=0.6, linestyle="--", alpha=0.4, zorder=0)
    x = np.asarray(base_positions, dtype=float)
    task_offsets = [-0.12, 0.12]
    capsule_width = 0.13
    breakdown_colors = {
        "correct": "#5FAE78",
        "incorrect": "#C8553D",
        "refusal": "#E9C94B",
    }
    lang_vals = {
        "correct": partb_plot.breakdown_metric_values(partb_df, "lang_id", "correct"),
        "incorrect": partb_plot.breakdown_metric_values(partb_df, "lang_id", "incorrect"),
        "refusal": partb_plot.breakdown_metric_values(partb_df, "lang_id", "refusal"),
        "non_refusal": partb_plot.breakdown_metric_values(partb_df, "lang_id", "non_refusal"),
    }
    self_vals = {
        "correct": partb_plot.breakdown_metric_values(partb_df, "language_self_report", "correct"),
        "incorrect": partb_plot.breakdown_metric_values(partb_df, "language_self_report", "incorrect"),
        "refusal": partb_plot.breakdown_metric_values(partb_df, "language_self_report", "refusal"),
        "non_refusal": partb_plot.breakdown_metric_values(partb_df, "language_self_report", "non_refusal"),
    }
    partb_plot.panel_label(ax2, "Language Support Awareness", y=1.015)
    partb_plot.plot_capsule_stacks(
        ax2,
        x,
        {
            "Lang ID": lang_vals,
            "Self-Report": self_vals,
        },
        task_offsets=task_offsets,
        task_hatches=["oo", "////"],
        outcome_colors=breakdown_colors,
        capsule_width=capsule_width,
    )
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_ylim(-0.06, 1.06)
    task_handles = [
        Patch(facecolor="#ECECEC", edgecolor="#6E6E6E", linewidth=0.8, hatch="oo", label="Lang ID"),
        Patch(facecolor="#ECECEC", edgecolor="#6E6E6E", linewidth=0.8, hatch="////", label="Self-Report"),
    ]
    task_legend = ax2.legend(
        handles=task_handles,
        frameon=True,
        fancybox=True,
        framealpha=0.92,
        edgecolor="black",
        fontsize=8.1,
        loc="upper left",
        ncol=2,
        bbox_to_anchor=(0.0, 1.085),
    )
    ax2.add_artist(task_legend)
    outcome_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            color=breakdown_colors["correct"],
            markerfacecolor=breakdown_colors["correct"],
            markeredgecolor="black",
            markeredgewidth=1.0,
            markersize=6.8,
            label="Correct",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            color=breakdown_colors["incorrect"],
            markerfacecolor=breakdown_colors["incorrect"],
            markeredgecolor="black",
            markeredgewidth=1.0,
            markersize=6.8,
            label="Incorrect",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            color=breakdown_colors["refusal"],
            markerfacecolor=breakdown_colors["refusal"],
            markeredgecolor="black",
            markeredgewidth=1.0,
            markersize=6.8,
            label="Refusal",
        ),
    ]
    ax2.legend(
        handles=outcome_handles,
        frameon=True,
        fancybox=True,
        framealpha=0.92,
        edgecolor="black",
        fontsize=8.6,
        loc="upper right",
        ncol=3,
        bbox_to_anchor=(0.995, 1.085),
    )

    axes[-1].set_xticks(base_positions)
    axes[-1].set_xticklabels([""] * len(labels))
    add_model_logos(axes[-1], base_positions, labels)
    add_model_name_boxes(axes[-1], base_positions, labels, y=-0.225)
    fig.subplots_adjust(left=0.075, right=0.998, bottom=0.102, top=0.985, hspace=0.24)

    out = pdf_out(charts_dir / f"three_models_violin_raw_vs_langid_confirmed{filename_suffix}.pdf")
    fig.savefig(out, dpi=SAVEFIG_DPI)
    plt.close(fig)
    return out


def main() -> int:
    args = parse_args()

    if not args.prompt_csv.exists():
        print(f"Missing prompt-level CSV: {args.prompt_csv}")
        return 1
    if not args.extracted_csv.exists():
        print(f"Missing extracted-language CSV: {args.extracted_csv}")
        return 1

    providers = [p.strip().lower() for p in args.providers.split(",") if p.strip()]
    if not providers:
        print("No providers specified.")
        return 2

    prompt_rows = read_csv(args.prompt_csv)
    extracted_rows = read_csv(args.extracted_csv)

    selections: list[tuple[str, str, str]] = []
    for provider in providers:
        picked = choose_latest_error_free_judged_runs(prompt_rows, provider)
        if not picked:
            print(f"WARNING: No error-free + judged run found for provider '{provider}'. Skipping.")
            continue
        selections.extend((provider, model_slug, run_id) for model_slug, run_id in picked)

    if not selections:
        print("No eligible providers with error-free + judged runs.")
        return 3

    per_prompt_rows, summary_rows = compute_consistency(extracted_rows, prompt_rows, selections, claim_source=args.claim_source)
    if not summary_rows:
        print("No extracted language data found for selected runs.")
        return 4

    per_prompt_rows_raw, summary_rows_raw = compute_consistency(extracted_rows, prompt_rows, selections, claim_source="raw")
    per_prompt_rows_confirmed, summary_rows_confirmed = compute_consistency(
        extracted_rows, prompt_rows, selections, claim_source="langid_confirmed"
    )

    by_provider_model = {(str(r["provider"]), str(r["model_slug"])): r for r in summary_rows}
    for provider, model_slug, _run_id in selections:
        row = by_provider_model.get((provider, model_slug))
        if not row:
            print(f"WARNING: No summary row produced for provider '{provider}' model '{model_slug}'.")
            continue
        if int(row["num_runs"]) != args.expected_runs:
            print(
                f"WARNING: Provider '{provider}' model '{model_slug}' has {row['num_runs']} total runs "
                f"(expected {args.expected_runs})."
            )
        if int(row["intersection_size"]) > int(row["union_size"]):
            print(f"WARNING: intersection_size > union_size for provider '{provider}' model '{model_slug}' (data issue).")

    write_csv(args.out_summary_csv, sorted(summary_rows, key=lambda r: (str(r["provider"]), str(r["model_slug"]))))
    comparison_rows: list[dict[str, Any]] = []
    for claim_source, rows in [("raw", summary_rows_raw), ("langid_confirmed", summary_rows_confirmed)]:
        for row in rows:
            comparison_rows.append({"claim_source": claim_source, **row})
    write_csv(args.out_comparison_summary_csv, sorted(comparison_rows, key=lambda r: (str(r["provider"]), str(r["model_slug"]), str(r["claim_source"]))))

    violin_path = plot_violin(per_prompt_rows, summary_rows, args.charts_dir, args.jitter_seed, args.filename_suffix)
    inter_union_path = plot_intersection_union(summary_rows, args.charts_dir, args.filename_suffix)
    comparison_path = plot_claim_source_comparison(
        per_prompt_rows_raw=per_prompt_rows_raw,
        summary_rows_raw=summary_rows_raw,
        per_prompt_rows_confirmed=per_prompt_rows_confirmed,
        summary_rows_confirmed=summary_rows_confirmed,
        charts_dir=args.charts_dir,
        jitter_seed=args.jitter_seed,
        filename_suffix=args.filename_suffix,
        partb_summary_csv=args.partb_summary_csv,
    )

    print(f"Wrote summary CSV: {args.out_summary_csv}")
    print(f"Wrote comparison CSV: {args.out_comparison_summary_csv}")
    print(f"Wrote plot: {violin_path}")
    print(f"Wrote plot: {inter_union_path}")
    print(f"Wrote plot: {comparison_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
