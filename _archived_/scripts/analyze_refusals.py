#!/usr/bin/env python3
"""Analyze refusal behavior from task-language activity outputs."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from scripts.plot_style import apply_repo_plot_style
except ImportError:  # pragma: no cover
    from plot_style import apply_repo_plot_style  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ACTIVITY_CSV = ROOT / "results" / "analysis" / "task_language_activity_all_models.csv"
DEFAULT_OUT_DIR = ROOT / "results" / "analysis" / "refusals"
DEFAULT_CHARTS_DIR = ROOT / "results" / "analysis" / "visualizations" / "refusals"
EXPLICIT_REFUSAL_BASE_TASKS = {"translation_to_en", "translation_from_en", "short_story"}

apply_repo_plot_style(plt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activity-csv", type=Path, default=DEFAULT_ACTIVITY_CSV)
    parser.add_argument("--providers", default="openai,gemini,anthropic")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    parser.add_argument("--no-chart", dest="write_chart", action="store_false")
    parser.add_argument("--write-chart", dest="write_chart", action="store_true")
    parser.set_defaults(write_chart=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def normalize_provider_filter(raw: str) -> set[str]:
    return {p.strip().lower() for p in raw.split(",") if p.strip()}


def to_int(value: str | None) -> int:
    if value is None:
        return 0
    try:
        return int(float(value.strip() or 0))
    except Exception:
        return 0


def aggregate_refusals(
    rows: list[dict[str, str]], providers: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    summary_acc: dict[tuple[str, str, str], dict[str, Any]] = {}
    by_task_rows: list[dict[str, Any]] = []

    all_langs: dict[tuple[str, str], set[str]] = defaultdict(set)
    explicit_langs: dict[tuple[str, str], set[str]] = defaultdict(set)

    grouped_task: dict[tuple[str, str, str, str], dict[str, Any]] = defaultdict(lambda: {"refusal_count": 0, "refused_languages": set()})

    for row in rows:
        provider = (row.get("provider") or "").strip().lower()
        if providers and provider not in providers:
            continue
        model_slug = (row.get("model_slug") or "").strip()
        run_id = (row.get("run_id") or "").strip()
        base_task_id = (row.get("base_task_id") or "").strip()
        task_id = (row.get("task_id") or "").strip()
        lang = (row.get("target_language") or "").strip().lower()
        lang_name = (row.get("language_name") or "").strip()

        refused = to_int(row.get("refused"))
        if refused <= 0:
            continue

        key = (provider, model_slug, run_id)
        if key not in summary_acc:
            summary_acc[key] = {
                "provider": provider,
                "model_slug": model_slug,
                "run_id": run_id,
                "total_refusals": 0,
                "explicit_template_refusals": 0,
            }
        summary_acc[key]["total_refusals"] += refused

        mk = (provider, model_slug)
        if lang:
            all_langs[mk].add(lang)
        if base_task_id in EXPLICIT_REFUSAL_BASE_TASKS:
            summary_acc[key]["explicit_template_refusals"] += refused
            if lang:
                explicit_langs[mk].add(lang)

        tk = (provider, model_slug, run_id, task_id)
        grouped_task[tk]["refusal_count"] += refused
        if lang:
            grouped_task[tk]["refused_languages"].add(f"{lang} ({lang_name})" if lang_name else lang)

    summary_rows: list[dict[str, Any]] = []
    language_rows: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []

    for key, rec in sorted(summary_acc.items()):
        provider, model_slug, run_id = key
        mk = (provider, model_slug)
        langs_all = sorted(all_langs.get(mk, set()))
        langs_explicit = sorted(explicit_langs.get(mk, set()))
        summary_rows.append(
            {
                **rec,
                "unique_refused_languages_all": len(langs_all),
                "unique_refused_languages_explicit": len(langs_explicit),
            }
        )
        language_rows.append(
            {
                "provider": provider,
                "model_slug": model_slug,
                "run_id": run_id,
                "refused_language_count_all": len(langs_all),
                "refused_languages_all": "; ".join(langs_all),
                "refused_language_count_explicit": len(langs_explicit),
                "refused_languages_explicit": "; ".join(langs_explicit),
            }
        )
        for code in langs_all:
            long_rows.append(
                {
                    "provider": provider,
                    "model_slug": model_slug,
                    "run_id": run_id,
                    "language_code": code,
                    "source_scope": "all_tasks",
                }
            )
        for code in langs_explicit:
            long_rows.append(
                {
                    "provider": provider,
                    "model_slug": model_slug,
                    "run_id": run_id,
                    "language_code": code,
                    "source_scope": "explicit_templates",
                }
            )

    for (provider, model_slug, run_id, task_id), rec in sorted(grouped_task.items()):
        by_task_rows.append(
            {
                "provider": provider,
                "model_slug": model_slug,
                "run_id": run_id,
                "task_id": task_id,
                "refusal_count": int(rec["refusal_count"]),
                "refused_language_count": len(rec["refused_languages"]),
                "refused_languages": "; ".join(sorted(rec["refused_languages"])),
            }
        )

    return summary_rows, by_task_rows, language_rows, long_rows


def plot_refusal_counts(summary_rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(summary_rows, key=lambda r: (str(r["provider"]), str(r["model_slug"])))
    labels = [f"{r['provider']}/{r['model_slug']}" for r in rows]
    total_vals = [int(r["total_refusals"]) for r in rows]
    explicit_vals = [int(r["explicit_template_refusals"]) for r in rows]

    x = list(range(len(labels)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 2.4), 5))
    b1 = ax.bar([i - width / 2 for i in x], total_vals, width=width, label="All-task refusals", color="#de2d26")
    b2 = ax.bar([i + width / 2 for i in x], explicit_vals, width=width, label="Explicit-template refusals", color="#2b8cbe")

    for bar in list(b1) + list(b2):
        h = int(bar.get_height())
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, str(h), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Refusal count")
    ax.set_title("Model refusal counts")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if not args.activity_csv.exists():
        print(f"Missing activity CSV: {args.activity_csv}")
        return 1

    providers = normalize_provider_filter(args.providers)
    rows = read_csv(args.activity_csv)
    summary_rows, by_task_rows, language_rows, long_rows = aggregate_refusals(rows, providers)

    if not summary_rows:
        print("No refusal rows found for selected providers.")
        return 2

    summary_out = args.out_dir / "refusal_summary_by_model.csv"
    by_task_out = args.out_dir / "refusal_summary_by_model_task.csv"
    languages_out = args.out_dir / "refused_languages_by_model.csv"
    long_out = args.out_dir / "refused_languages_long.csv"

    write_csv(summary_out, summary_rows)
    write_csv(by_task_out, by_task_rows)
    write_csv(languages_out, language_rows)
    write_csv(long_out, long_rows)

    chart_out = args.charts_dir / "refusal_counts_by_model.png"
    if args.write_chart:
        plot_refusal_counts(summary_rows, chart_out)

    print(f"Wrote: {summary_out}")
    print(f"Wrote: {by_task_out}")
    print(f"Wrote: {languages_out}")
    print(f"Wrote: {long_out}")
    if args.write_chart:
        print(f"Wrote: {chart_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
