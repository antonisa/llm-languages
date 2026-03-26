from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
try:
    from scripts.plot_style import apply_repo_plot_style
except ImportError:  # pragma: no cover
    from plot_style import apply_repo_plot_style  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "results" / "analysis" / "template_translation_qe_variants" / "template_variant_qe_summary.csv"
DEFAULT_PAIRWISE = ROOT / "results" / "analysis" / "template_translation_qe_variants" / "template_variant_qe_pairwise_summary.csv"
DEFAULT_OUT_DIR = ROOT / "results" / "analysis" / "visualizations" / "template_translation_qe_variants"

TASK_ORDER = [
    "translation_to_en",
    "translation_from_en",
    "short_story",
    "teacher_conversation",
    "code_generation",
]
TASK_LABELS = {
    "translation_to_en": "Translation to EN",
    "translation_from_en": "Translation from EN",
    "short_story": "Short Story",
    "teacher_conversation": "Teacher Conv.",
    "code_generation": "Code Gen.",
}
VARIANT_ORDER = ["nllb_600m", "googletrans", "nllb_3p3b"]
VARIANT_LABELS = {
    "nllb_600m": "NLLB 600M",
    "googletrans": "GoogleTrans",
    "nllb_3p3b": "NLLB 3.3B",
}
VARIANT_COLORS = {
    "nllb_600m": "#bdbdbd",
    "googletrans": "#ef8a62",
    "nllb_3p3b": "#67a9cf",
}
DELTA_ORDER = ["googletrans_minus_600m", "nllb_3p3b_minus_600m", "nllb_3p3b_minus_googletrans"]
DELTA_LABELS = {
    "googletrans_minus_600m": "GoogleTrans - 600M",
    "nllb_3p3b_minus_600m": "3.3B - 600M",
    "nllb_3p3b_minus_googletrans": "3.3B - GoogleTrans",
}
DELTA_COLORS = {
    "googletrans_minus_600m": "#ef8a62",
    "nllb_3p3b_minus_600m": "#2166ac",
    "nllb_3p3b_minus_googletrans": "#1b7837",
}

apply_repo_plot_style(plt)


def build_delta_table(pairwise: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task_id in TASK_ORDER:
        # Stored as b-a.
        gt_vs_600m = pairwise[
            (pairwise["variant_a"] == "googletrans")
            & (pairwise["variant_b"] == "nllb_600m")
            & (pairwise["task_id"] == task_id)
        ]
        if not gt_vs_600m.empty:
            rows.append(
                {
                    "task_id": task_id,
                    "comparison": "googletrans_minus_600m",
                    "mean_delta": -float(gt_vs_600m.iloc[0]["mean_delta_b_minus_a"]),
                }
            )

        n33_vs_600m = pairwise[
            (pairwise["variant_a"] == "nllb_3p3b")
            & (pairwise["variant_b"] == "nllb_600m")
            & (pairwise["task_id"] == task_id)
        ]
        if not n33_vs_600m.empty:
            rows.append(
                {
                    "task_id": task_id,
                    "comparison": "nllb_3p3b_minus_600m",
                    "mean_delta": -float(n33_vs_600m.iloc[0]["mean_delta_b_minus_a"]),
                }
            )

        n33_vs_gt = pairwise[
            (pairwise["variant_a"] == "googletrans")
            & (pairwise["variant_b"] == "nllb_3p3b")
            & (pairwise["task_id"] == task_id)
        ]
        if not n33_vs_gt.empty:
            rows.append(
                {
                    "task_id": task_id,
                    "comparison": "nllb_3p3b_minus_googletrans",
                    "mean_delta": float(n33_vs_gt.iloc[0]["mean_delta_b_minus_a"]),
                }
            )
    return pd.DataFrame(rows)


def plot(summary_csv: Path, pairwise_csv: Path, out_path: Path) -> Path:
    summary = pd.read_csv(summary_csv)
    pairwise = pd.read_csv(pairwise_csv)
    deltas = build_delta_table(pairwise)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), constrained_layout=True)

    # Panel A: mean QE score by task and variant.
    ax = axes[0]
    x = list(range(len(TASK_ORDER)))
    width = 0.24
    offsets = {
        "nllb_600m": -width,
        "googletrans": 0.0,
        "nllb_3p3b": width,
    }
    for variant in VARIANT_ORDER:
        subset = summary[summary["variant"] == variant].set_index("task_id")
        xs, ys = [], []
        for i, task in enumerate(TASK_ORDER):
            if task in subset.index:
                xs.append(i + offsets[variant])
                ys.append(float(subset.loc[task, "mean_score"]))
        if xs:
            ax.bar(xs, ys, width=width, color=VARIANT_COLORS[variant], label=VARIANT_LABELS[variant])
            for xpos, ypos in zip(xs, ys):
                ax.text(xpos, ypos + 0.006, f"{ypos:.3f}", ha="center", va="bottom", fontsize=8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABELS[t] for t in TASK_ORDER], rotation=20, ha="right")
    ax.set_ylim(0.0, 0.95)
    ax.set_ylabel("Mean COMETKiwi score")
    ax.set_title("Mean QE by Task and Template Variant")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.text(
        len(TASK_ORDER) - 1.0,
        0.06,
        "No 600M code-generation translations",
        fontsize=8,
        ha="right",
        va="bottom",
        color="#555555",
    )

    # Panel B: pairwise mean deltas, positive means first named variant is better.
    ax = axes[1]
    x = list(range(len(TASK_ORDER)))
    width = 0.24
    offsets = {
        "googletrans_minus_600m": -width,
        "nllb_3p3b_minus_600m": 0.0,
        "nllb_3p3b_minus_googletrans": width,
    }
    for comp in DELTA_ORDER:
        subset = deltas[deltas["comparison"] == comp].set_index("task_id")
        xs, ys = [], []
        for i, task in enumerate(TASK_ORDER):
            if task in subset.index:
                xs.append(i + offsets[comp])
                ys.append(float(subset.loc[task, "mean_delta"]))
        if xs:
            ax.bar(xs, ys, width=width, color=DELTA_COLORS[comp], label=DELTA_LABELS[comp])
            for xpos, ypos in zip(xs, ys):
                va = "bottom" if ypos >= 0 else "top"
                pad = 0.006 if ypos >= 0 else -0.006
                ax.text(xpos, ypos + pad, f"{ypos:+.3f}", ha="center", va=va, fontsize=8, rotation=90)
    ax.axhline(0.0, color="#444444", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABELS[t] for t in TASK_ORDER], rotation=20, ha="right")
    ax.set_ylabel("Mean COMETKiwi delta")
    ax.set_title("Pairwise QE Deltas by Task")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    fig.suptitle("Template Translation QE: GoogleTrans vs NLLB 600M vs NLLB 3.3B", fontsize=14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot COMETKiwi comparison for template translation variants.")
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--pairwise-csv", type=Path, default=DEFAULT_PAIRWISE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "template_variant_qe_overview.png")
    args = parser.parse_args()

    out = plot(args.summary_csv, args.pairwise_csv, args.out)
    print(f"Wrote plot: {out}")


if __name__ == "__main__":
    main()
