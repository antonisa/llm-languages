#!/usr/bin/env python3
"""Create cross-model task comparison charts from analysis outputs."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from scripts.plot_style import apply_repo_plot_style
except ImportError:  # pragma: no cover
    from plot_style import apply_repo_plot_style  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASK_METRICS = ROOT / "results" / "analysis" / "task_metrics_all_models.csv"
DEFAULT_OUT_DIR = ROOT / "results" / "analysis" / "visualizations" / "aggregate"

apply_repo_plot_style(plt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-metrics-csv", type=Path, default=DEFAULT_TASK_METRICS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "task"


def main() -> int:
    args = parse_args()
    if not args.task_metrics_csv.exists():
        print(f"Missing task metrics CSV: {args.task_metrics_csv}")
        return 1

    with args.task_metrics_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    # Use base rollups only for a clean per-template cross-model comparison.
    base_rows = [r for r in rows if str(r.get("is_base_rollup", "")).strip().lower() in {"true", "1"}]
    if not base_rows:
        print("No base rollup rows found in task metrics CSV.")
        return 2

    by_task: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in base_rows:
        task_id = str(row.get("task_id") or "").strip()
        if not task_id:
            continue
        by_task[task_id].append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for task_id, task_rows in sorted(by_task.items()):
        task_rows = sorted(task_rows, key=lambda r: (r.get("provider", ""), r.get("model_slug", "")))
        labels = [f"{r.get('provider', '')}/{r.get('model_slug', '')}" for r in task_rows]
        performed = [int(float(r.get("performed_language_count") or 0)) for r in task_rows]
        refused = [int(float(r.get("refused_language_count") or 0)) for r in task_rows]

        x = list(range(len(labels)))
        width = 0.38

        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 5))
        ax.bar([i - width / 2 for i in x], performed, width=width, label="Performed languages", color="#2b8cbe")
        ax.bar([i + width / 2 for i in x], refused, width=width, label="Refused languages", color="#de2d26")

        ax.set_title(f"Cross-model comparison: {task_id}")
        ax.set_ylabel("Number of languages")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.legend(loc="upper right")
        ax.grid(axis="y", alpha=0.2)

        for i, val in enumerate(performed):
            ax.text(i - width / 2, val + 0.5, str(val), ha="center", va="bottom", fontsize=8)
        for i, val in enumerate(refused):
            ax.text(i + width / 2, val + 0.5, str(val), ha="center", va="bottom", fontsize=8)

        fig.tight_layout()
        out_path = args.out_dir / f"{safe_slug(task_id)}__model_comparison.png"
        fig.savefig(out_path, dpi=160)
        plt.close(fig)

    print(f"Wrote {len(by_task)} aggregate charts to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
