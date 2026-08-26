#!/usr/bin/env python3
"""Render the preserved paper figures from compact input CSVs only."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter

try:
    from scripts import s16_plot_partb_replicate_takeaways as partb_plot
    from scripts import s18_plot_polywrite_long_tail as poly_plot
    from scripts import s17_plot_support_probe_consistency as support_plot
    from scripts.s15_plot_style import apply_repo_plot_style
except ImportError:  # pragma: no cover
    import s16_plot_partb_replicate_takeaways as partb_plot  # type: ignore
    import s18_plot_polywrite_long_tail as poly_plot  # type: ignore
    import s17_plot_support_probe_consistency as support_plot  # type: ignore
    from s15_plot_style import apply_repo_plot_style  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "results"
PAPER_INPUTS = RESULTS_ROOT / "inputs"
PAPER_FIGURES = RESULTS_ROOT / "figures"

PARTB_INPUT_CSV = PAPER_INPUTS / "figure2_partb_main_takeaways_input.csv"
PARTB_FIGURE = PAPER_FIGURES / "figure2_partb_main_takeaways.pdf"

POLYWRITE_MAIN_INPUT_CSV = PAPER_INPUTS / "figure3_polywrite_long_tail_main_input.csv"
POLYWRITE_MAIN_FIGURE = PAPER_FIGURES / "figure3_polywrite_long_tail_main.pdf"
POLYWRITE_SLOPE_INPUT_CSV = PAPER_INPUTS / "figure4_polywrite_taxonomy_slopegraph_input.csv"
POLYWRITE_SLOPE_FIGURE = PAPER_FIGURES / "figure4_polywrite_taxonomy_slopegraph.pdf"

SUPPORT_VIOLIN_INPUT_CSV = PAPER_INPUTS / "figure1_support_violin_input.csv"
SUPPORT_STACK_INPUT_CSV = PAPER_INPUTS / "figure1_support_awareness_stack_input.csv"
SUPPORT_FIGURE = PAPER_FIGURES / "figure1_support_probe_composite.pdf"
SAVEFIG_DPI = 600

apply_repo_plot_style(plt)


def render_partb() -> Path:
    df = pd.read_csv(PARTB_INPUT_CSV)
    df["model_key"] = pd.Categorical(df["model_key"], categories=partb_plot.MODEL_ORDER, ordered=True)
    df = df.sort_values("model_key").reset_index(drop=True)
    partb_plot.plot_takeaways(df, PARTB_FIGURE, "Language Support Awareness")
    return PARTB_FIGURE


def render_polywrite_main() -> Path:
    df = pd.read_csv(POLYWRITE_MAIN_INPUT_CSV)
    df["task_id"] = "polywrite_translated"
    poly_plot.plot_main_figure(df, POLYWRITE_MAIN_FIGURE, rolling_window=12, order_mode="observed_difficulty")
    return POLYWRITE_MAIN_FIGURE


def render_polywrite_slope(*, compact: bool = True) -> Path:
    df = pd.read_csv(POLYWRITE_SLOPE_INPUT_CSV)
    class_order = [5, 4, 3, 2, 1, 0]
    x_positions = np.arange(len(class_order), dtype=float)

    fig, ax = plt.subplots(figsize=(9.4, 4.0) if compact else (10.2, 5.8))
    for x in x_positions:
        ax.axvline(x, color="#D1D1D1", linewidth=1.0, zorder=0)

    legend_handles: list[Any] = []
    legend_labels: list[str] = []
    y_mean_min = 1.05
    y_mean_max = 0.0
    for model_key in poly_plot.MODEL_ORDER:
        model_df = df[df["model_key"] == model_key].copy()
        if model_df.empty:
            continue
        means = (
            model_df.set_index("taxonomy_class")["lid_match_rate_mean"]
            .reindex(class_order)
            .to_numpy(dtype=float)
        )
        band = (
            model_df.set_index("taxonomy_class")["lid_match_rate_std"]
            .reindex(class_order)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        lower = np.clip(means - band, 0.0, 1.05)
        upper = np.clip(means + band, 0.0, 1.05)
        if np.isfinite(means).any():
            y_mean_min = min(y_mean_min, float(np.nanmin(means)))
            y_mean_max = max(y_mean_max, float(np.nanmax(means)))
        ax.fill_between(x_positions, lower, upper, color=poly_plot.MODEL_COLORS[model_key], alpha=0.12, linewidth=0, zorder=2)
        (line,) = ax.plot(
            x_positions,
            means,
            color=poly_plot.MODEL_COLORS[model_key],
            linewidth=3.0 if compact else 2.8,
            marker="o",
            markersize=5.8 if compact else 5.4,
            markerfacecolor="white",
            markeredgewidth=1.4,
            zorder=3,
        )
        legend_handles.append(line)
        if "model_label" in model_df.columns and model_df["model_label"].notna().any():
            label = str(model_df["model_label"].dropna().astype(str).iloc[0])
        else:
            label = poly_plot.MODEL_LABELS[model_key]
        legend_labels.append(label)
        valid = np.where(~np.isnan(means))[0]
        if valid.size:
            first_idx = int(valid[0])
            last_idx = int(valid[-1])
            first_xybox = (-17, -3) if compact and first_idx == 0 else (-18, 0)
            poly_plot.add_logo_at_point(ax, model_key, x_positions[first_idx], float(means[first_idx]), xybox=first_xybox, zoom=0.03)
            poly_plot.add_logo_at_point(ax, model_key, x_positions[last_idx], float(means[last_idx]), xybox=(18, 0), zoom=0.03)

    ax.set_xlim((-0.28, 5.08) if compact else (-0.25, 5.25))
    y_min = max(0.0, y_mean_min - (0.02 if compact else 0.03))
    y_max = min(1.05, y_mean_max + (0.012 if compact else 0.02))
    ax.set_ylim(y_min, y_max)
    if compact:
        ax.set_yticks([0.7, 0.8, 0.9, 1.0])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.yaxis.set_ticks_position("left")
        ax.minorticks_off()
        ax.tick_params(axis="y", which="both", left=True, labelleft=True, right=False, labelright=False, colors="black")
        ax.tick_params(axis="x", which="both", top=False, colors="black")
    ax.set_xticks(x_positions)
    ax.set_xticklabels([str(i) for i in class_order])
    if compact:
        ax.set_ylabel("Avg. LangID Match", fontsize=9.8, labelpad=5)
        ax.set_xlabel("Language Class", fontsize=9.8, labelpad=4)
        ax.tick_params(axis="both", which="major", labelsize=9.0)
    else:
        ax.set_ylabel("Avg. LangID Match")
        ax.set_xlabel("Language Class")
    ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if compact:
        ax.spines["left"].set_color("black")
        ax.spines["bottom"].set_color("black")
        ax.spines["left"].set_linewidth(1.0)
        ax.spines["bottom"].set_linewidth(1.0)
    legend_kwargs: dict[str, Any] = {
        "frameon": True,
        "fancybox": True,
        "framealpha": 0.94 if compact else 0.92,
        "edgecolor": "black",
        "fontsize": 10.2 if compact else 8.1,
        "loc": "lower left" if compact else "upper center",
        "ncol": 2 if compact else len(legend_handles),
        "bbox_to_anchor": (0.03, 0.04) if compact else (0.5, 1.16),
    }
    if compact:
        legend_kwargs.update(columnspacing=1.2, handlelength=2.1)
    ax.legend(legend_handles, legend_labels, **legend_kwargs)
    if compact:
        fig.tight_layout(pad=0.35)
    else:
        fig.tight_layout(rect=[0, 0, 1, 0.95])
    POLYWRITE_SLOPE_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    savefig_kwargs: dict[str, Any] = {"dpi": SAVEFIG_DPI, "bbox_inches": "tight"}
    if compact:
        savefig_kwargs["pad_inches"] = 0.02
    fig.savefig(POLYWRITE_SLOPE_FIGURE, **savefig_kwargs)
    plt.close(fig)
    return POLYWRITE_SLOPE_FIGURE


def render_support_composite() -> Path:
    violin_df = pd.read_csv(SUPPORT_VIOLIN_INPUT_CSV)
    stack_df = pd.read_csv(SUPPORT_STACK_INPUT_CSV)

    labels = sorted(
        [f"{provider}/{model_slug}" for provider, model_slug in violin_df[["provider", "model_slug"]].drop_duplicates().itertuples(index=False, name=None)],
        key=support_plot.model_plot_rank,
    )
    base_positions = list(range(1, len(labels) + 1))
    raw_positions = [p - 0.18 for p in base_positions]
    confirmed_positions = [p + 0.18 for p in base_positions]
    summary_lookup = {
        (str(r.claim_source), str(r.provider), str(r.model_slug), str(r.run_id)): r
        for r in violin_df.drop_duplicates(["claim_source", "provider", "model_slug", "run_id"]).itertuples()
    }

    fig, axes = plt.subplots(2, 1, figsize=(max(8.5, len(labels) * 2.45), 9.35), sharex=True, gridspec_kw={"height_ratios": [1.25, 0.95]})
    ax = axes[0]

    grouped_raw: dict[str, list[int]] = defaultdict(list)
    grouped_confirmed: dict[str, list[int]] = defaultdict(list)
    for row in violin_df.itertuples():
        label = f"{row.provider}/{row.model_slug}"
        if row.claim_source == "raw":
            grouped_raw[label].append(int(row.reported_language_count))
        elif row.claim_source == "langid_confirmed":
            grouped_confirmed[label].append(int(row.reported_language_count))

    raw_data = [grouped_raw.get(label, []) for label in labels]
    confirmed_data = [grouped_confirmed.get(label, []) for label in labels]
    if any(raw_data):
        raw_parts = ax.violinplot(raw_data, positions=raw_positions, showmeans=True, showextrema=True, widths=0.28)
        for body in raw_parts["bodies"]:
            body.set_facecolor("#94a3b8")
            body.set_edgecolor("#475569")
            body.set_alpha(0.45)
        rng = np.random.default_rng(42)
        for pos, vals in zip(raw_positions, raw_data):
            xs = pos + rng.uniform(-0.04, 0.04, size=len(vals))
            ax.scatter(xs, vals, s=14, alpha=0.55, color="#475569")
    if any(confirmed_data):
        conf_parts = ax.violinplot(confirmed_data, positions=confirmed_positions, showmeans=True, showextrema=True, widths=0.28)
        for body in conf_parts["bodies"]:
            body.set_facecolor("#f59e0b")
            body.set_edgecolor("#b45309")
            body.set_alpha(0.4)
        rng = np.random.default_rng(43)
        for pos, vals in zip(confirmed_positions, confirmed_data):
            xs = pos + rng.uniform(-0.04, 0.04, size=len(vals))
            ax.scatter(xs, vals, s=14, alpha=0.55, color="#b45309")

    for pos, label in zip(raw_positions, labels):
        provider, model_slug = label.split("/", 1)
        row = next((v for k, v in summary_lookup.items() if k[0] == "raw" and k[1] == provider and k[2] == model_slug), None)
        if row is None:
            continue
        inter = float(row.intersection_size or 0)
        union = float(row.union_size or 0)
        x0, x1 = pos - 0.11, pos + 0.11
        ax.hlines(inter, x0, x1, colors="#2563eb", linewidth=1.8, zorder=5)
        ax.hlines(union, x0, x1, colors="#16a34a", linewidth=1.8, zorder=5)
        ax.text(pos, union + 1.3, f"U={int(union)}", color="#16a34a", fontsize=8, ha="center", va="bottom")
        ax.text(pos, inter - 1.3, f"I={int(inter)}", color="#2563eb", fontsize=8, ha="center", va="top")
    for pos, label in zip(confirmed_positions, labels):
        provider, model_slug = label.split("/", 1)
        row = next((v for k, v in summary_lookup.items() if k[0] == "langid_confirmed" and k[1] == provider and k[2] == model_slug), None)
        if row is None:
            continue
        inter = float(row.intersection_size or 0)
        union = float(row.union_size or 0)
        x0, x1 = pos - 0.11, pos + 0.11
        ax.hlines(inter, x0, x1, colors="#1d4ed8", linewidth=2.2, zorder=5)
        ax.hlines(union, x0, x1, colors="#15803d", linewidth=2.2, zorder=5)
        ax.text(pos, union + 1.3, f"U={int(union)}", color="#15803d", fontsize=8, ha="center", va="bottom")
        ax.text(pos, inter - 1.3, f"I={int(inter)}", color="#1d4ed8", fontsize=8, ha="center", va="top")

    ax.set_xticks(base_positions)
    ax.set_xticklabels([""] * len(labels))
    ax.set_ylabel("Reported supportd-language count", fontsize=12)
    support_plot.style_axes(ax)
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

    ax2 = axes[1]
    partb_plot.style_axes(ax2)
    ax2.axhline(1.0, color="black", linewidth=0.6, linestyle="--", alpha=0.4, zorder=0)
    x = np.asarray(base_positions, dtype=float)
    task_offsets = [-0.12, 0.12]
    capsule_width = 0.13
    breakdown_colors = {"correct": "#5FAE78", "incorrect": "#C8553D", "refusal": "#E9C94B"}

    def support_label_to_model_key(label: str) -> str:
        label_l = label.lower()
        if "llama" in label_l:
            return "llama"
        if "qwen" in label_l:
            return "qwen"
        if "gemini" in label_l:
            return "gemini"
        if "claude" in label_l or "anthropic" in label_l:
            return "anthropic"
        if "gpt-" in label_l or "openai/" in label_l:
            return "openai"
        return label.split("/", 1)[0]

    keys = [support_label_to_model_key(label) for label in labels]
    stack_df["model_key"] = pd.Categorical(stack_df["model_key"], categories=partb_plot.MODEL_ORDER, ordered=True)
    stack_df = stack_df.sort_values(["model_key", "task_id", "outcome"]).reset_index(drop=True)

    def tidy_to_arrays(task_id: str, outcome: str) -> tuple[np.ndarray, np.ndarray]:
        vals = []
        stds = []
        for key in keys:
            row = stack_df[(stack_df["model_key"] == key) & (stack_df["task_id"] == task_id) & (stack_df["outcome"] == outcome)]
            if row.empty:
                vals.append(np.nan); stds.append(np.nan)
            else:
                vals.append(float(row.iloc[0]["mean"]))
                stds.append(float(row.iloc[0]["std"]))
        return np.asarray(vals, dtype=float), np.asarray(stds, dtype=float)

    lang_vals = {outcome: tidy_to_arrays("lang_id", outcome) for outcome in ["correct", "incorrect", "refusal", "non_refusal"]}
    self_vals = {outcome: tidy_to_arrays("language_self_report", outcome) for outcome in ["correct", "incorrect", "refusal", "non_refusal"]}
    partb_plot.panel_label(ax2, "Language Support Awareness", y=1.015)
    partb_plot.plot_capsule_stacks(
        ax2,
        x,
        {"Lang ID": lang_vals, "Self-Report": self_vals},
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
    task_legend = ax2.legend(handles=task_handles, frameon=True, fancybox=True, framealpha=0.92, edgecolor="black", fontsize=8.1, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.085))
    ax2.add_artist(task_legend)
    outcome_handles = [
        Line2D([], [], marker="o", linestyle="None", color=breakdown_colors["correct"], markerfacecolor=breakdown_colors["correct"], markeredgecolor="black", markeredgewidth=1.0, markersize=6.8, label="Correct"),
        Line2D([], [], marker="o", linestyle="None", color=breakdown_colors["incorrect"], markerfacecolor=breakdown_colors["incorrect"], markeredgecolor="black", markeredgewidth=1.0, markersize=6.8, label="Incorrect"),
        Line2D([], [], marker="o", linestyle="None", color=breakdown_colors["refusal"], markerfacecolor=breakdown_colors["refusal"], markeredgecolor="black", markeredgewidth=1.0, markersize=6.8, label="Refusal"),
    ]
    ax2.legend(handles=outcome_handles, frameon=True, fancybox=True, framealpha=0.92, edgecolor="black", fontsize=8.6, loc="upper right", ncol=3, bbox_to_anchor=(0.995, 1.085))

    axes[-1].set_xticks(base_positions)
    axes[-1].set_xticklabels([""] * len(labels))
    support_plot.add_model_logos(axes[-1], base_positions, labels)
    support_plot.add_model_name_boxes(axes[-1], base_positions, labels, y=-0.225)
    fig.subplots_adjust(left=0.075, right=0.998, bottom=0.102, top=0.985, hspace=0.11)
    SUPPORT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SUPPORT_FIGURE, dpi=SAVEFIG_DPI)
    plt.close(fig)
    return SUPPORT_FIGURE


def main() -> int:
    print(f"Wrote {render_partb()}")
    print(f"Wrote {render_polywrite_main()}")
    print(f"Wrote {render_polywrite_slope()}")
    print(f"Wrote {render_support_composite()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
