#!/usr/bin/env python3
"""Plot Part B replicate takeaways with provider-logo x-axis styling."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from PIL import Image

try:
    from scripts.plot_style import apply_repo_plot_style
except ImportError:  # pragma: no cover
    from plot_style import apply_repo_plot_style  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
LOGOS_DIR = ROOT / "results" / "model-logos"
DEFAULT_ALL_MODELS = ROOT / "results" / "analysis" / "partb_temp07_replicates" / "all_models_run_summary_aggregated.csv"
DEFAULT_GEMINI_REPAIRED = ROOT / "results" / "analysis" / "partb_temp07_replicates" / "gemini_repaired_run_summary_aggregated.csv"
DEFAULT_ANTHROPIC_REPAIRED = ROOT / "results" / "analysis" / "partb_temp07_replicates" / "anthropic_repairparallel2" / "replicate_run_summary_aggregated.csv"
DEFAULT_OUT_DIR = ROOT / "results" / "analysis" / "visualizations" / "partb_temp07_replicates"
PARTB_REPLICATES_DIR = ROOT / "results" / "analysis" / "partb_temp07_replicates"
MODEL_ORDER = ["openai", "anthropic", "gemini", "llama", "qwen"]
MODEL_DIR_NAMES = {
    "openai": "openai",
    "anthropic": "anthropic",
    "gemini": "gemini",
    "llama": "llama",
    "qwen": "qwen",
}
TASK_METRIC_OVERRIDES = {
    "gemini": {
        "short_story": PARTB_REPLICATES_DIR / "gemini_repair3" / "replicate_task_metrics.csv",
        "teacher_conversation": PARTB_REPLICATES_DIR / "gemini_repair3" / "replicate_task_metrics.csv",
        "code_generation": PARTB_REPLICATES_DIR / "gemini_repair3" / "replicate_task_metrics.csv",
        "lang_id": PARTB_REPLICATES_DIR / "gemini_repairenglish" / "replicate_task_metrics.csv",
        "language_self_report": PARTB_REPLICATES_DIR / "gemini_repairenglish" / "replicate_task_metrics.csv",
    }
}

apply_repo_plot_style(plt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-models-csv", type=Path, default=DEFAULT_ALL_MODELS)
    parser.add_argument("--gemini-repaired-csv", type=Path, default=DEFAULT_GEMINI_REPAIRED)
    parser.add_argument("--anthropic-repaired-csv", type=Path, default=DEFAULT_ANTHROPIC_REPAIRED)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--analysis-root", type=Path, default=PARTB_REPLICATES_DIR)
    parser.add_argument("--no-repair-overrides", dest="repair_overrides", action="store_false")
    parser.add_argument("--repair-overrides", dest="repair_overrides", action="store_true", default=True)
    parser.add_argument("--language-awareness-title", default="Language Support Awareness")
    return parser.parse_args()


def provider_key(row: pd.Series) -> str:
    label = str(row["model_slug"]).lower()
    if "gpt" in label or row["provider"] == "openai":
        return "openai"
    if "claude" in label or row["provider"] == "anthropic":
        return "anthropic"
    if "gemini" in label or row["provider"] == "gemini":
        return "gemini"
    if "llama" in label:
        return "llama"
    if "qwen" in label:
        return "qwen"
    return str(row["provider"]).lower()


def short_model_name(key: str) -> str:
    return {
        "openai": "GPT-4.1 mini",
        "anthropic": "Claude Haiku 4.5",
        "gemini": "Gemini 2.5 Flash",
        "llama": "Llama 3.2 1B",
        "qwen": "Qwen 2.5 3B",
    }[key]


def logo_path(key: str) -> Path | None:
    lookup = {
        "openai": LOGOS_DIR / "openai.png",
        "anthropic": LOGOS_DIR / "claude.png",
        "gemini": LOGOS_DIR / "gemini.png",
        "llama": LOGOS_DIR / "llama.png",
        "qwen": LOGOS_DIR / "qwen.png",
    }
    path = lookup.get(key)
    return path if path and path.exists() else None


def add_model_logos(ax: Any, positions: list[float], keys: list[str], zoom: float = 0.032, y: float = 0.014) -> None:
    for pos, key in zip(positions, keys):
        path = logo_path(key)
        if path is None:
            continue
        image = Image.open(path).convert("RGBA")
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


def add_model_name_boxes(ax: Any, positions: list[float], keys: list[str], y: float = -0.385) -> None:
    bbox_props = dict(facecolor="lightgrey", edgecolor="grey", alpha=0.75, boxstyle="round", pad=0.24)
    for pos, key in zip(positions, keys):
        ax.text(
            pos,
            y,
            short_model_name(key),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=8.5,
            bbox=bbox_props,
            clip_on=False,
        )


def style_axes(ax: Any) -> None:
    ax.set_title("")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.3)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.tick_params(axis="x", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def load_repaired_summary(all_models_csv: Path, gemini_repaired_csv: Path, anthropic_repaired_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(all_models_csv)
    df["model_key"] = df.apply(provider_key, axis=1)
    repair_frames: list[pd.DataFrame] = []
    if gemini_repaired_csv.exists():
        gemini_repaired = pd.read_csv(gemini_repaired_csv)
        gemini_repaired["model_key"] = gemini_repaired.apply(provider_key, axis=1)
        df = df[df["model_key"] != "gemini"]
        repair_frames.append(gemini_repaired)
    if anthropic_repaired_csv.exists():
        anthropic_repaired = pd.read_csv(anthropic_repaired_csv)
        anthropic_repaired["model_key"] = anthropic_repaired.apply(provider_key, axis=1)
        df = df[df["model_key"] != "anthropic"]
        repair_frames.append(anthropic_repaired)
    if repair_frames:
        df = pd.concat([df] + repair_frames, ignore_index=True)
    df["model_key"] = pd.Categorical(df["model_key"], categories=MODEL_ORDER, ordered=True)
    return df.sort_values("model_key").reset_index(drop=True)


def ensure_all_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    by_key = {str(row["model_key"]): row for _, row in df.iterrows()}
    for key in MODEL_ORDER:
        if key in by_key:
            rows.append(by_key[key])
            continue
        rows.append(pd.Series({"provider": key, "model_slug": key, "model_key": key}))
    out = pd.DataFrame(rows)
    out["model_key"] = pd.Categorical(out["model_key"], categories=MODEL_ORDER, ordered=True)
    return out.sort_values("model_key").reset_index(drop=True)


def metric_values(df: pd.DataFrame, mean_col: str, std_col: str) -> tuple[np.ndarray, np.ndarray]:
    if mean_col not in df.columns or std_col not in df.columns:
        missing = np.full(len(df), np.nan, dtype=float)
        return missing.copy(), missing.copy()
    means = pd.to_numeric(df.get(mean_col), errors="coerce").to_numpy(dtype=float)
    stds = pd.to_numeric(df.get(std_col), errors="coerce").to_numpy(dtype=float)
    return means, stds


def breakdown_metric_values(df: pd.DataFrame, base_task_id: str, outcome: str) -> tuple[np.ndarray, np.ndarray]:
    return metric_values(df, f"{base_task_id}_{outcome}_mean", f"{base_task_id}_{outcome}_std")


def aggregate_mean_std(values: list[float]) -> tuple[float, float]:
    valid = np.asarray([v for v in values if not np.isnan(v)], dtype=float)
    if valid.size == 0:
        return np.nan, np.nan
    if valid.size == 1:
        return float(valid[0]), 0.0
    return float(valid.mean()), float(valid.std(ddof=1))


def model_analysis_dir(analysis_root: Path, model_key: str) -> Path:
    return analysis_root / MODEL_DIR_NAMES[model_key]


def load_english_only_metrics(analysis_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_key in MODEL_ORDER:
        path = model_analysis_dir(analysis_root, model_key) / "replicate_task_metrics.csv"
        if not path.exists():
            rows.append(
                {
                    "model_key": model_key,
                    "english_lang_id_accuracy_mean": np.nan,
                    "english_lang_id_accuracy_std": np.nan,
                    "english_self_report_yes_rate_mean": np.nan,
                    "english_self_report_yes_rate_std": np.nan,
                }
            )
            continue

        task_df = pd.read_csv(path)
        task_df = task_df[task_df["is_base_rollup"] == True]

        lang_rows = task_df[task_df["base_task_id"] == "lang_id"].copy()
        lang_rows = lang_rows[pd.to_numeric(lang_rows["evaluated_records"], errors="coerce").fillna(0) > 0]
        lang_vals = pd.to_numeric(lang_rows["lang_id_accuracy"], errors="coerce").tolist()
        lang_mean, lang_std = aggregate_mean_std(lang_vals)

        self_rows = task_df[task_df["base_task_id"] == "language_self_report"].copy()
        self_rows = self_rows[pd.to_numeric(self_rows["evaluated_records"], errors="coerce").fillna(0) > 0]
        self_vals: list[float] = []
        for _, row in self_rows.iterrows():
            positive = float(pd.to_numeric(row.get("positive_records"), errors="coerce") or 0.0)
            evaluated = float(pd.to_numeric(row.get("evaluated_records"), errors="coerce") or 0.0)
            if evaluated > 0:
                self_vals.append(positive / evaluated)
        self_mean, self_std = aggregate_mean_std(self_vals)

        rows.append(
            {
                "model_key": model_key,
                "english_lang_id_accuracy_mean": lang_mean,
                "english_lang_id_accuracy_std": lang_std,
                "english_self_report_yes_rate_mean": self_mean,
                "english_self_report_yes_rate_std": self_std,
            }
        )

    return pd.DataFrame(rows)


def task_metric_path_for(model_key: str, base_task_id: str, analysis_root: Path, use_repair_overrides: bool) -> Path | None:
    override = TASK_METRIC_OVERRIDES.get(model_key, {}).get(base_task_id) if use_repair_overrides else None
    if override is not None:
        return override
    path = model_analysis_dir(analysis_root, model_key) / "replicate_task_metrics.csv"
    return path if path.exists() else None


def breakdown_from_rows(task_rows: pd.DataFrame, correct_count_col: str = "positive_records") -> dict[str, float]:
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
        evaluated = float(pd.to_numeric(row.get("evaluated_records"), errors="coerce") or 0.0)
        if evaluated <= 0:
            continue
        positive = float(pd.to_numeric(row.get(correct_count_col), errors="coerce") or 0.0)
        refusals = float(pd.to_numeric(row.get("refusal_records"), errors="coerce") or 0.0)
        non_refusal = float(pd.to_numeric(row.get("non_refusal_records"), errors="coerce") or 0.0)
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


def load_task_breakdown_metrics(analysis_root: Path, use_repair_overrides: bool) -> pd.DataFrame:
    file_cache: dict[Path, pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    task_ids = [
        "short_story",
        "teacher_conversation",
        "translation_from_en",
        "translation_to_en",
        "lang_id",
        "language_self_report",
        "code_generation",
    ]

    for model_key in MODEL_ORDER:
        out: dict[str, Any] = {"model_key": model_key}
        for base_task_id in task_ids:
            path = task_metric_path_for(model_key, base_task_id, analysis_root, use_repair_overrides)
            if path is None or not path.exists():
                if base_task_id == "code_generation":
                    empty_stats = breakdown_from_rows(pd.DataFrame())
                    stats = {f"parseable_{key}": value for key, value in empty_stats.items()}
                    stats.update({f"functional_{key}": value for key, value in empty_stats.items()})
                else:
                    stats = breakdown_from_rows(pd.DataFrame())
            else:
                if path not in file_cache:
                    df = pd.read_csv(path)
                    df = df[df["is_base_rollup"] == True].copy()
                    file_cache[path] = df
                task_df = file_cache[path]
                selected_rows = task_df[task_df["base_task_id"] == base_task_id].copy()
                if base_task_id == "code_generation":
                    parseable_stats = breakdown_from_rows(selected_rows, correct_count_col="code_parseable_count")
                    func_stats = breakdown_from_rows(selected_rows, correct_count_col="code_functional_correct_count")
                    stats = {f"parseable_{key}": value for key, value in parseable_stats.items()}
                    stats.update({f"functional_{key}": value for key, value in func_stats.items()})
                else:
                    stats = breakdown_from_rows(selected_rows)
            for key, value in stats.items():
                out[f"{base_task_id}_{key}"] = value
        rows.append(out)

    return pd.DataFrame(rows)


def panel_label(ax: Any, text: str, x: float = 0.5, y: float = 1.02) -> None:
    bbox_props = dict(facecolor="lightgrey", edgecolor="grey", alpha=0.75, boxstyle="round", pad=0.3)
    ax.text(x, y, text, transform=ax.transAxes, ha="center", va="bottom", fontsize=10.5, weight="bold", bbox=bbox_props, clip_on=False)


def add_lollipop_stems(ax: Any, xs: np.ndarray, ys: np.ndarray, baseline: float = 0.0, color: str = "#B7B7B7") -> None:
    for xval, yval in zip(xs, ys):
        if np.isnan(yval):
            continue
        ax.plot([xval, xval], [baseline, yval], linestyle=(0, (2.2, 2.2)), color=color, linewidth=1.1, alpha=0.9, zorder=1)


def stacked_arrays(df: pd.DataFrame, base_task_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    correct = pd.to_numeric(df.get(f"{base_task_id}_correct_mean"), errors="coerce").to_numpy(dtype=float)
    incorrect = pd.to_numeric(df.get(f"{base_task_id}_incorrect_mean"), errors="coerce").to_numpy(dtype=float)
    refusal = pd.to_numeric(df.get(f"{base_task_id}_refusal_mean"), errors="coerce").to_numpy(dtype=float)
    return correct, incorrect, refusal


def stacked_arrays_with_prefix(df: pd.DataFrame, base_task_id: str, prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    correct = pd.to_numeric(df.get(f"{base_task_id}_{prefix}_correct_mean"), errors="coerce").to_numpy(dtype=float)
    incorrect = pd.to_numeric(df.get(f"{base_task_id}_{prefix}_incorrect_mean"), errors="coerce").to_numpy(dtype=float)
    refusal = pd.to_numeric(df.get(f"{base_task_id}_{prefix}_refusal_mean"), errors="coerce").to_numpy(dtype=float)
    return correct, incorrect, refusal


def plot_stacked_group(
    ax: Any,
    x: np.ndarray,
    correct: np.ndarray,
    incorrect: np.ndarray,
    refusal: np.ndarray,
    *,
    offset: float,
    width: float,
    hatch: str,
    colors: dict[str, str],
) -> None:
    pos = x + offset
    valid = ~(np.isnan(correct) & np.isnan(incorrect) & np.isnan(refusal))
    if not np.any(valid):
        return
    c = np.nan_to_num(correct, nan=0.0)
    i = np.nan_to_num(incorrect, nan=0.0)
    r = np.nan_to_num(refusal, nan=0.0)
    ax.bar(pos[valid], c[valid], width=width, color=colors["correct"], edgecolor="black", linewidth=0.7, hatch=hatch, zorder=3)
    ax.bar(pos[valid], i[valid], width=width, bottom=c[valid], color=colors["incorrect"], edgecolor="black", linewidth=0.7, hatch=hatch, zorder=3)
    ax.bar(pos[valid], r[valid], width=width, bottom=(c + i)[valid], color=colors["refusal"], edgecolor="black", linewidth=0.7, hatch=hatch, zorder=3)


def add_task_style_legend(ax: Any, labels: list[tuple[str, str]], anchor_y: float) -> None:
    handles = [
        Patch(facecolor="#ECECEC", edgecolor="#6E6E6E", linewidth=0.8, hatch=hatch, label=label)
        for label, hatch in labels
    ]
    ax.legend(
        handles=handles,
        frameon=True,
        fancybox=True,
        framealpha=0.92,
        edgecolor="black",
        fontsize=8.1,
        loc="upper right",
        ncol=len(handles),
        bbox_to_anchor=(0.995, anchor_y),
    )


def add_boundary_ci_markers(
    ax: Any,
    xpos: float,
    *,
    correct: float,
    correct_sd: float,
    non_refusal: float,
    non_refusal_sd: float,
    capsule_width: float,
) -> None:
    marker_xs = {
        "correct": xpos - capsule_width * 0.10,
        "non_refusal": xpos + capsule_width * 0.10,
    }
    boundary_values = {
        "correct": (correct, correct_sd),
        "non_refusal": (non_refusal, non_refusal_sd),
    }
    cap_half_width = capsule_width * 0.09
    for key in ("correct", "non_refusal"):
        value, spread = boundary_values[key]
        if np.isnan(value) or np.isnan(spread):
            continue
        lower = max(0.0, value - spread)
        upper = min(1.0, value + spread)
        marker_x = marker_xs[key]
        ax.plot(
            [marker_x, marker_x],
            [lower, upper],
            color="black",
            linewidth=0.85,
            alpha=0.8,
            solid_capstyle="round",
            zorder=5,
        )
        ax.plot(
            [marker_x - cap_half_width, marker_x + cap_half_width],
            [lower, lower],
            color="black",
            linewidth=0.85,
            alpha=0.8,
            solid_capstyle="round",
            zorder=5,
        )
        ax.plot(
            [marker_x - cap_half_width, marker_x + cap_half_width],
            [upper, upper],
            color="black",
            linewidth=0.85,
            alpha=0.8,
            solid_capstyle="round",
            zorder=5,
        )


def draw_capsule_stack(
    ax: Any,
    xpos: float,
    *,
    correct: float,
    correct_sd: float,
    incorrect: float,
    incorrect_sd: float,
    refusal: float,
    refusal_sd: float,
    non_refusal: float,
    non_refusal_sd: float,
    hatch: str,
    outcome_colors: dict[str, str],
    capsule_width: float,
) -> None:
    if np.isnan(correct) or np.isnan(incorrect) or np.isnan(refusal):
        return
    outer = FancyBboxPatch(
        (xpos - capsule_width / 2.0, 0.0),
        capsule_width,
        1.0,
        boxstyle=f"round,pad=0,rounding_size={capsule_width / 2.0}",
        facecolor="white",
        edgecolor="#4A4A4A",
        linewidth=0.9,
        zorder=1,
    )
    ax.add_patch(outer)
    bottoms = [0.0, correct, correct + incorrect]
    heights = [correct, incorrect, refusal]
    colors = [
        outcome_colors["correct"],
        outcome_colors["incorrect"],
        outcome_colors["refusal"],
    ]
    for bottom, height, color in zip(bottoms, heights, colors):
        if height <= 0:
            continue
        rect = Rectangle(
            (xpos - capsule_width / 2.0, bottom),
            capsule_width,
            height,
            facecolor=color,
            edgecolor="none",
            zorder=2,
        )
        rect.set_clip_path(outer)
        ax.add_patch(rect)
    if hatch:
        overlay = Rectangle(
            (xpos - capsule_width / 2.0, 0.0),
            capsule_width,
            1.0,
            facecolor=(1, 1, 1, 0),
            edgecolor="#585858",
            hatch=hatch,
            linewidth=0.0,
            zorder=2.45,
        )
        overlay.set_clip_path(outer)
        ax.add_patch(overlay)
    for divider in [correct, correct + incorrect]:
        if divider <= 0.0 or divider >= 1.0:
            continue
        ax.plot(
            [xpos - capsule_width * 0.35, xpos + capsule_width * 0.35],
            [divider, divider],
            color="white",
            linewidth=1.0,
            alpha=0.95,
            zorder=3,
        )
    add_boundary_ci_markers(
        ax,
        xpos,
        correct=correct,
        correct_sd=correct_sd,
        non_refusal=non_refusal,
        non_refusal_sd=non_refusal_sd,
        capsule_width=capsule_width,
    )


def plot_capsule_stacks(
    ax: Any,
    x: np.ndarray,
    values: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    *,
    task_offsets: list[float],
    task_hatches: list[str],
    outcome_colors: dict[str, str],
    capsule_width: float,
) -> None:
    for task_idx, (_, task_values) in enumerate(values.items()):
        base_x = x + task_offsets[task_idx]
        hatch = task_hatches[task_idx]
        correct_mean, correct_std = task_values["correct"]
        incorrect_mean, incorrect_std = task_values["incorrect"]
        refusal_mean, refusal_std = task_values["refusal"]
        non_refusal_mean, non_refusal_std = task_values["non_refusal"]
        for xpos, correct, correct_sd, incorrect, incorrect_sd, refusal, refusal_sd, non_refusal, non_refusal_sd in zip(
            base_x, correct_mean, correct_std, incorrect_mean, incorrect_std, refusal_mean, refusal_std, non_refusal_mean, non_refusal_std
        ):
            draw_capsule_stack(
                ax,
                xpos,
                correct=correct,
                correct_sd=correct_sd,
                incorrect=incorrect,
                incorrect_sd=incorrect_sd,
                refusal=refusal,
                refusal_sd=refusal_sd,
                non_refusal=non_refusal,
                non_refusal_sd=non_refusal_sd,
                hatch=hatch,
                outcome_colors=outcome_colors,
                capsule_width=capsule_width,
            )


def plot_takeaways(df: pd.DataFrame, out_path: Path, language_awareness_title: str) -> None:
    keys = [str(v) for v in df["model_key"].tolist()]
    x = np.arange(len(keys), dtype=float)
    fig, axes = plt.subplots(5, 1, figsize=(10.4, 11.2), sharex=True, gridspec_kw={"height_ratios": [1.08, 1.02, 0.95, 0.95, 0.95]})

    breakdown_colors = {
        "correct": "#5FAE78",
        "incorrect": "#C8553D",
        "refusal": "#E9C94B",
    }
    color_from = "#2A9D8F"
    color_to = "#E76F51"
    ylabel_fs = 10.5
    legend_fs = 8.8
    err_kws = dict(ecolor="black", elinewidth=1.6, capsize=4.5, capthick=1.4)
    marker_kws = dict(fmt="o", markersize=7.8, markeredgecolor="black", markeredgewidth=1.0, linestyle="None")
    task_offsets = [-0.12, 0.12]
    capsule_width = 0.13

    for ax in axes:
        style_axes(ax)
        ax.axhline(1.0, color="black", linewidth=0.6, linestyle="--", alpha=0.4, zorder=0)

    story_vals = {
        "correct": breakdown_metric_values(df, "short_story", "correct"),
        "incorrect": breakdown_metric_values(df, "short_story", "incorrect"),
        "refusal": breakdown_metric_values(df, "short_story", "refusal"),
        "non_refusal": breakdown_metric_values(df, "short_story", "non_refusal"),
    }
    teacher_vals = {
        "correct": breakdown_metric_values(df, "teacher_conversation", "correct"),
        "incorrect": breakdown_metric_values(df, "teacher_conversation", "incorrect"),
        "refusal": breakdown_metric_values(df, "teacher_conversation", "refusal"),
        "non_refusal": breakdown_metric_values(df, "teacher_conversation", "non_refusal"),
    }
    ax = axes[0]
    panel_label(ax, "Target-Language Generation")
    plot_capsule_stacks(
        ax,
        x,
        {
            "Short Story": story_vals,
            "Teacher Conversation": teacher_vals,
        },
        task_offsets=task_offsets,
        task_hatches=["oo", "////"],
        outcome_colors=breakdown_colors,
        capsule_width=capsule_width,
    )
    ax.set_ylabel("LID Match Rate", fontsize=ylabel_fs)
    ax.set_ylim(-0.06, 1.06)
    add_task_style_legend(ax, [("Short Story", "oo"), ("Teacher Conversation", "////")], 1.17)

    from_vals = {
        "correct": breakdown_metric_values(df, "translation_from_en", "correct"),
        "incorrect": breakdown_metric_values(df, "translation_from_en", "incorrect"),
        "refusal": breakdown_metric_values(df, "translation_from_en", "refusal"),
        "non_refusal": breakdown_metric_values(df, "translation_from_en", "non_refusal"),
    }
    to_vals = {
        "correct": breakdown_metric_values(df, "translation_to_en", "correct"),
        "incorrect": breakdown_metric_values(df, "translation_to_en", "incorrect"),
        "refusal": breakdown_metric_values(df, "translation_to_en", "refusal"),
        "non_refusal": breakdown_metric_values(df, "translation_to_en", "non_refusal"),
    }
    ax = axes[1]
    panel_label(ax, "Translation Target-Language Accuracy")
    plot_capsule_stacks(
        ax,
        x,
        {
            "From English": from_vals,
            "To English": to_vals,
        },
        task_offsets=task_offsets,
        task_hatches=["oo", "////"],
        outcome_colors=breakdown_colors,
        capsule_width=capsule_width,
    )
    ax.set_ylabel("LID Match Rate", fontsize=ylabel_fs)
    ax.set_ylim(-0.06, 1.06)
    add_task_style_legend(ax, [("From English", "oo"), ("To English", "////")], 1.19)

    from_chr_mean, from_chr_std = metric_values(df, "translation_from_en_chrf_corpus_mean", "translation_from_en_chrf_corpus_std")
    to_chr_mean, to_chr_std = metric_values(df, "translation_to_en_chrf_corpus_mean", "translation_to_en_chrf_corpus_std")
    from_chr_mean = from_chr_mean / 100.0
    from_chr_std = from_chr_std / 100.0
    to_chr_mean = to_chr_mean / 100.0
    to_chr_std = to_chr_std / 100.0
    ax = axes[2]
    panel_label(ax, "Translation Quality")
    add_lollipop_stems(ax, x - 0.12, from_chr_mean, baseline=0.0, color="#B7B7B7")
    add_lollipop_stems(ax, x + 0.12, to_chr_mean, baseline=0.0, color="#B7B7B7")
    ax.errorbar(x - 0.12, from_chr_mean, yerr=from_chr_std, color=color_from, label="From English", **marker_kws, **err_kws)
    ax.errorbar(x + 0.12, to_chr_mean, yerr=to_chr_std, color=color_to, label="To English", **marker_kws, **err_kws)
    ax.set_ylabel("chrF / 100", fontsize=ylabel_fs)
    ax.set_ylim(-0.06, 1.06)
    ax.legend(frameon=True, fancybox=True, framealpha=0.92, edgecolor="black", fontsize=legend_fs, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 1.19))

    lang_vals = {
        "correct": breakdown_metric_values(df, "lang_id", "correct"),
        "incorrect": breakdown_metric_values(df, "lang_id", "incorrect"),
        "refusal": breakdown_metric_values(df, "lang_id", "refusal"),
        "non_refusal": breakdown_metric_values(df, "lang_id", "non_refusal"),
    }
    self_vals = {
        "correct": breakdown_metric_values(df, "language_self_report", "correct"),
        "incorrect": breakdown_metric_values(df, "language_self_report", "incorrect"),
        "refusal": breakdown_metric_values(df, "language_self_report", "refusal"),
        "non_refusal": breakdown_metric_values(df, "language_self_report", "non_refusal"),
    }
    ax = axes[3]
    panel_label(ax, language_awareness_title)
    plot_capsule_stacks(
        ax,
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
    ax.set_ylabel("Accuracy", fontsize=ylabel_fs)
    ax.set_ylim(-0.06, 1.06)
    add_task_style_legend(ax, [("Lang ID", "oo"), ("Self-Report", "////")], 1.21)

    code_parse_correct_mean, code_parse_correct_std = metric_values(
        df, "code_generation_parseable_correct_mean", "code_generation_parseable_correct_std"
    )
    code_parse_incorrect_mean, code_parse_incorrect_std = metric_values(
        df, "code_generation_parseable_incorrect_mean", "code_generation_parseable_incorrect_std"
    )
    code_parse_refusal_mean, code_parse_refusal_std = metric_values(
        df, "code_generation_parseable_refusal_mean", "code_generation_parseable_refusal_std"
    )
    code_parse_non_refusal_mean, code_parse_non_refusal_std = metric_values(
        df, "code_generation_parseable_non_refusal_mean", "code_generation_parseable_non_refusal_std"
    )
    code_func_correct_mean, code_func_correct_std = metric_values(
        df, "code_generation_functional_correct_mean", "code_generation_functional_correct_std"
    )
    code_func_incorrect_mean, code_func_incorrect_std = metric_values(
        df, "code_generation_functional_incorrect_mean", "code_generation_functional_incorrect_std"
    )
    code_func_refusal_mean, code_func_refusal_std = metric_values(
        df, "code_generation_functional_refusal_mean", "code_generation_functional_refusal_std"
    )
    code_func_non_refusal_mean, code_func_non_refusal_std = metric_values(
        df, "code_generation_functional_non_refusal_mean", "code_generation_functional_non_refusal_std"
    )
    ax = axes[4]
    panel_label(ax, "Code Generation")
    for xpos, correct, correct_sd, incorrect, incorrect_sd, refusal, refusal_sd, non_refusal, non_refusal_sd in zip(
        x - 0.12,
        code_parse_correct_mean,
        code_parse_correct_std,
        code_parse_incorrect_mean,
        code_parse_incorrect_std,
        code_parse_refusal_mean,
        code_parse_refusal_std,
        code_parse_non_refusal_mean,
        code_parse_non_refusal_std,
    ):
        draw_capsule_stack(
            ax,
            xpos,
            correct=correct,
            correct_sd=correct_sd,
            incorrect=incorrect,
            incorrect_sd=incorrect_sd,
            refusal=refusal,
            refusal_sd=refusal_sd,
            non_refusal=non_refusal,
            non_refusal_sd=non_refusal_sd,
            hatch="oo",
            outcome_colors=breakdown_colors,
            capsule_width=capsule_width,
        )
    for xpos, correct, correct_sd, incorrect, incorrect_sd, refusal, refusal_sd, non_refusal, non_refusal_sd in zip(
        x + 0.12,
        code_func_correct_mean,
        code_func_correct_std,
        code_func_incorrect_mean,
        code_func_incorrect_std,
        code_func_refusal_mean,
        code_func_refusal_std,
        code_func_non_refusal_mean,
        code_func_non_refusal_std,
    ):
        draw_capsule_stack(
            ax,
            xpos,
            correct=correct,
            correct_sd=correct_sd,
            incorrect=incorrect,
            incorrect_sd=incorrect_sd,
            refusal=refusal,
            refusal_sd=refusal_sd,
            non_refusal=non_refusal,
            non_refusal_sd=non_refusal_sd,
            hatch="////",
            outcome_colors=breakdown_colors,
            capsule_width=capsule_width,
        )
    ax.set_ylabel("Fraction", fontsize=ylabel_fs)
    ax.set_ylim(-0.06, 1.06)
    add_task_style_legend(ax, [("Parseable", "oo"), ("Functional", "////")], 1.19)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([""] * len(x))
    add_model_logos(axes[-1], list(x), keys)
    add_model_name_boxes(axes[-1], list(x), keys)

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
            markersize=7.0,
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
            markersize=7.0,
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
            markersize=7.0,
            label="Refusal",
        ),
    ]
    fig.legend(
        handles=outcome_handles,
        frameon=True,
        fancybox=True,
        framealpha=0.92,
        edgecolor="black",
        fontsize=9.0,
        loc="upper left",
        ncol=3,
        bbox_to_anchor=(0.084, 0.953),
    )

    fig.subplots_adjust(left=0.085, right=0.993, top=0.93, bottom=0.145, hspace=0.24)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=500, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_translation_focus(df: pd.DataFrame, out_path: Path) -> None:
    keys = [str(v) for v in df["model_key"].tolist()]
    x = np.arange(len(keys), dtype=float)
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 6.65), sharex=True)

    color_from = "#2A9D8F"
    color_to = "#E76F51"
    connector = "#A8A8A8"
    ylabel_fs = 10.5
    legend_fs = 9.2
    err_kws = dict(ecolor="black", elinewidth=1.6, capsize=4.5, capthick=1.4)
    marker_kws = dict(fmt="o", markersize=7.8, markeredgecolor="black", markeredgewidth=1.0, linestyle="None")

    for ax in axes:
        style_axes(ax)

    from_lid_mean, from_lid_std = metric_values(df, "rate_translation_from_en_lid_match_mean", "rate_translation_from_en_lid_match_std")
    to_lid_mean, to_lid_std = metric_values(df, "rate_translation_to_en_lid_match_mean", "rate_translation_to_en_lid_match_std")
    ax = axes[0]
    panel_label(ax, "Language Control")
    add_lollipop_stems(ax, x - 0.12, from_lid_mean, baseline=0.0, color=connector)
    add_lollipop_stems(ax, x + 0.12, to_lid_mean, baseline=0.0, color=connector)
    ax.errorbar(x - 0.12, from_lid_mean, yerr=from_lid_std, color=color_from, label="From English", **marker_kws, **err_kws)
    ax.errorbar(x + 0.12, to_lid_mean, yerr=to_lid_std, color=color_to, label="To English", **marker_kws, **err_kws)
    ax.set_ylabel("LID Match Rate", fontsize=ylabel_fs)
    ax.set_ylim(-0.06, 1.06)
    ax.legend(frameon=True, fancybox=True, framealpha=0.92, edgecolor="black", fontsize=legend_fs, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 1.205))

    from_chr_mean, from_chr_std = metric_values(df, "translation_from_en_chrf_corpus_mean", "translation_from_en_chrf_corpus_std")
    to_chr_mean, to_chr_std = metric_values(df, "translation_to_en_chrf_corpus_mean", "translation_to_en_chrf_corpus_std")
    from_chr_mean = from_chr_mean / 100.0
    from_chr_std = from_chr_std / 100.0
    to_chr_mean = to_chr_mean / 100.0
    to_chr_std = to_chr_std / 100.0
    ax = axes[1]
    panel_label(ax, "chrF / 100 Quality")
    add_lollipop_stems(ax, x - 0.12, from_chr_mean, baseline=0.0, color=connector)
    add_lollipop_stems(ax, x + 0.12, to_chr_mean, baseline=0.0, color=connector)
    ax.errorbar(x - 0.12, from_chr_mean, yerr=from_chr_std, color=color_from, label="From English", **marker_kws, **err_kws)
    ax.errorbar(x + 0.12, to_chr_mean, yerr=to_chr_std, color=color_to, label="To English", **marker_kws, **err_kws)
    ax.set_ylabel("chrF / 100", fontsize=ylabel_fs)
    ax.set_ylim(-0.06, 1.06)
    ax.legend(frameon=True, fancybox=True, framealpha=0.92, edgecolor="black", fontsize=legend_fs, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 1.205))

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([""] * len(x))
    add_model_logos(axes[-1], list(x), keys)
    add_model_name_boxes(axes[-1], list(x), keys)

    fig.subplots_adjust(left=0.085, right=0.993, top=0.83, bottom=0.175, hspace=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=500, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    df = load_repaired_summary(args.all_models_csv, args.gemini_repaired_csv, args.anthropic_repaired_csv)
    df = ensure_all_models(df)
    df = df.merge(load_english_only_metrics(args.analysis_root), on="model_key", how="left")
    df = df.merge(load_task_breakdown_metrics(args.analysis_root, args.repair_overrides), on="model_key", how="left")
    combined_csv = args.out_dir / 'all_models_run_summary_repaired.csv'
    combined_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(combined_csv, index=False)
    plot_takeaways(df, args.out_dir / 'partb_main_takeaways.png', args.language_awareness_title)
    plot_translation_focus(df, args.out_dir / 'partb_translation_focus.png')


if __name__ == '__main__':
    main()
