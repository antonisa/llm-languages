#!/usr/bin/env python3
"""Analyze per-task model performance beyond officially supported languages."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from scripts.plot_style import apply_repo_plot_style
except ImportError:  # pragma: no cover
    from plot_style import apply_repo_plot_style  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ACTIVITY_CSV = ROOT / "results" / "analysis" / "task_language_activity_all_models.csv"
DEFAULT_SUPPORT_YAML = ROOT / "configs" / "model_official_language_support.yaml"
DEFAULT_OUT_CSV = ROOT / "results" / "analysis" / "official_support_gap_by_task_model.csv"
DEFAULT_CHARTS_DIR = ROOT / "results" / "analysis" / "visualizations" / "official_support_gap"

apply_repo_plot_style(plt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activity-csv", type=Path, default=DEFAULT_ACTIVITY_CSV)
    parser.add_argument("--support-yaml", type=Path, default=DEFAULT_SUPPORT_YAML)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "task"


def load_official_support(path: Path) -> dict[str, set[str]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    provider_to_codes: dict[str, set[str]] = defaultdict(set)
    models = payload.get("models") or {}
    if not isinstance(models, dict):
        return {}

    for model_block in models.values():
        if not isinstance(model_block, dict):
            continue
        provider = str(model_block.get("provider") or "").strip().lower()
        if not provider:
            continue
        langs = model_block.get("languages") or []
        if not isinstance(langs, list):
            continue
        for item in langs:
            if not isinstance(item, dict):
                continue
            code = str(item.get("code") or "").strip().lower()
            if code:
                provider_to_codes[provider].add(code)
    return dict(provider_to_codes)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_charts(rows: list[dict[str, object]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    by_task: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_task[str(row["base_task_id"])].append(row)

    for task_id, task_rows in sorted(by_task.items()):
        task_rows = sorted(task_rows, key=lambda r: (str(r["provider"]), str(r["model_slug"])))
        labels = [f"{r['provider']}/{r['model_slug']}" for r in task_rows]
        beyond_counts = [int(r["positive_beyond_official_count"]) for r in task_rows]
        total_positive = [int(r["positive_language_count"]) for r in task_rows]

        x = list(range(len(labels)))
        width = 0.38

        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.8), 5))
        ax.bar([i - width / 2 for i in x], beyond_counts, width=width, color="#d95f0e", label="Beyond official support")
        ax.bar([i + width / 2 for i in x], total_positive, width=width, color="#31a354", label="All positive/correct")

        ax.set_title(f"Languages beyond official support: {task_id}")
        ax.set_ylabel("Number of languages")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.legend(loc="upper right")
        ax.grid(axis="y", alpha=0.2)

        for i, val in enumerate(beyond_counts):
            ax.text(i - width / 2, val + 0.3, str(val), ha="center", va="bottom", fontsize=8)
        for i, val in enumerate(total_positive):
            ax.text(i + width / 2, val + 0.3, str(val), ha="center", va="bottom", fontsize=8)

        fig.tight_layout()
        fig.savefig(out_dir / f"{safe_slug(task_id)}__beyond_official_support.png", dpi=160)
        plt.close(fig)


def main() -> int:
    args = parse_args()
    if not args.activity_csv.exists():
        print(f"Missing activity CSV: {args.activity_csv}")
        return 1
    if not args.support_yaml.exists():
        print(f"Missing support YAML: {args.support_yaml}")
        return 1

    provider_support = load_official_support(args.support_yaml)
    if not provider_support:
        print("No official support definitions found.")
        return 1

    with args.activity_csv.open("r", encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))

    # Keep only rows where we evaluated one language+task cell and can detect positivity.
    filtered = [
        row
        for row in raw_rows
        if str(row.get("target_language") or "").strip()
        and str(row.get("base_task_id") or "").strip()
        and str(row.get("errors") or "0").strip() == "0"
        and str(row.get("skipped") or "0").strip() == "0"
    ]

    # Collapse duplicates to model+run+task+language; positive if any row is positive.
    merged: dict[tuple[str, str, str, str, str], dict[str, object]] = {}
    for row in filtered:
        provider = str(row.get("provider") or "").strip().lower()
        model_slug = str(row.get("model_slug") or "").strip()
        run_id = str(row.get("run_id") or "").strip()
        base_task_id = str(row.get("base_task_id") or "").strip()
        lang = str(row.get("target_language") or "").strip().lower()
        key = (provider, model_slug, run_id, base_task_id, lang)

        positive = int(float(row.get("positive") or 0)) > 0
        current = merged.get(key)
        if current is None:
            merged[key] = {
                "provider": provider,
                "model_slug": model_slug,
                "run_id": run_id,
                "base_task_id": base_task_id,
                "target_language": lang,
                "positive": 1 if positive else 0,
            }
        elif positive:
            current["positive"] = 1

    by_group: dict[tuple[str, str, str, str], list[dict[str, object]]] = defaultdict(list)
    for item in merged.values():
        g = (str(item["provider"]), str(item["model_slug"]), str(item["run_id"]), str(item["base_task_id"]))
        by_group[g].append(item)

    out_rows: list[dict[str, object]] = []
    for (provider, model_slug, run_id, base_task_id), group_rows in sorted(by_group.items()):
        official = provider_support.get(provider, set())
        positive_langs = sorted({str(r["target_language"]) for r in group_rows if int(r["positive"]) == 1})
        beyond_langs = sorted([code for code in positive_langs if code not in official])

        out_rows.append(
            {
                "provider": provider,
                "model_slug": model_slug,
                "run_id": run_id,
                "base_task_id": base_task_id,
                "official_supported_language_count": len(official),
                "positive_language_count": len(positive_langs),
                "positive_beyond_official_count": len(beyond_langs),
                "positive_beyond_official_pct_of_positive": round((len(beyond_langs) / len(positive_langs) * 100.0), 4)
                if positive_langs
                else 0.0,
                "positive_beyond_official_languages": "; ".join(beyond_langs),
            }
        )

    write_csv(args.out_csv, out_rows)
    plot_charts(out_rows, args.charts_dir)

    print(f"Wrote CSV: {args.out_csv}")
    print(f"Wrote charts to: {args.charts_dir}")
    print(f"Rows: {len(out_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
