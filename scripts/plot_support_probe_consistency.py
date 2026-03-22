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
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_METRICS = ROOT / "results" / "analysis" / "support_language_probe" / "prompt_level_metrics.csv"
DEFAULT_EXTRACTED = ROOT / "results" / "analysis" / "support_language_probe" / "extracted_languages.csv"
DEFAULT_OUT_SUMMARY = ROOT / "results" / "analysis" / "support_language_probe" / "three_models_consistency_summary.csv"
DEFAULT_OUT_COMPARISON_SUMMARY = (
    ROOT / "results" / "analysis" / "support_language_probe" / "three_models_consistency_summary_raw_vs_langid_confirmed.csv"
)
DEFAULT_CHARTS_DIR = ROOT / "results" / "analysis" / "visualizations" / "support_language_probe" / "three_models"

RUN_TS_RE = re.compile(r"run_(\d{8}T\d{6}Z)_[0-9a-f]{8}")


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
    parser.add_argument(
        "--claim-source",
        choices=["auto", "raw", "langid_confirmed"],
        default="auto",
        help="Which extracted-language rows count toward intersection/union.",
    )
    parser.add_argument("--filename-suffix", default="", help="Optional suffix appended before .png (e.g. _non_refusal).")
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


def parse_run_sort_key(run_id: str) -> tuple[int, str]:
    m = RUN_TS_RE.search(run_id or "")
    if not m:
        return (0, run_id or "")
    ts = m.group(1)
    return (1, ts)


def choose_latest_error_free_judged_run(prompt_rows: list[dict[str, str]], provider: str) -> tuple[str, str] | None:
    provider_rows = [r for r in prompt_rows if (r.get("provider") or "").strip().lower() == provider]
    if not provider_rows:
        return None

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in provider_rows:
        key = ((row.get("model_slug") or "").strip(), (row.get("run_id") or "").strip())
        grouped[key].append(row)

    eligible: list[tuple[str, str, tuple[int, str], int]] = []
    for (model_slug, run_id), rows in grouped.items():
        if not model_slug or not run_id:
            continue
        if any((r.get("error") or "").strip() for r in rows):
            continue
        if any((r.get("refusal_label") or "").strip() not in {"non_refusal", "generic_refusal", "list_refusal"} for r in rows):
            continue
        eligible.append((model_slug, run_id, parse_run_sort_key(run_id), len(rows)))

    if not eligible:
        return None

    eligible.sort(key=lambda x: (x[3], x[2]), reverse=True)
    model_slug, run_id, _, _ = eligible[0]
    return model_slug, run_id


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
    selections: dict[str, tuple[str, str]],
    claim_source: str = "auto",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_prompt_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for provider, (model_slug, run_id) in selections.items():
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

    labels = sorted(grouped.keys())
    data = [grouped[l] for l in labels]
    summary_by_label: dict[str, dict[str, Any]] = {
        f"{row['provider']}/{row['model_slug']}": row for row in summary_rows
    }

    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 2.2), 5))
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

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Reported supported-language count per prompt")
    ax.set_title("Run consistency across non-refusal prompt runs")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#2b8cbe", lw=2, label="Intersection size"),
            Line2D([0], [0], color="#31a354", lw=2, label="Union size"),
        ],
        loc="upper left",
    )
    fig.tight_layout()

    out = charts_dir / f"three_models_reported_count_violin{filename_suffix}.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out


def plot_intersection_union(summary_rows: list[dict[str, Any]], charts_dir: Path, filename_suffix: str) -> Path:
    charts_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(summary_rows, key=lambda r: (str(r["provider"]), str(r["model_slug"])))
    labels = [f"{r['provider']}/{r['model_slug']}" for r in rows]
    inter = [int(r["intersection_size"]) for r in rows]
    union = [int(r["union_size"]) for r in rows]

    x = list(range(len(labels)))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 2.2), 5))
    b1 = ax.bar([i - width / 2 for i in x], inter, width=width, label="Intersection (non-refusal runs)", color="#2b8cbe")
    b2 = ax.bar([i + width / 2 for i in x], union, width=width, label="Union (non-refusal runs)", color="#31a354")

    for bar in list(b1) + list(b2):
        h = int(bar.get_height())
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, str(h), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Number of languages")
    ax.set_title("Intersection vs union of reported supported languages")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    out = charts_dir / f"three_models_intersection_union{filename_suffix}.png"
    fig.savefig(out, dpi=170)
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
) -> Path:
    charts_dir.mkdir(parents=True, exist_ok=True)

    grouped_raw: dict[str, list[int]] = defaultdict(list)
    grouped_confirmed: dict[str, list[int]] = defaultdict(list)
    for row in per_prompt_rows_raw:
        grouped_raw[f"{row['provider']}/{row['model_slug']}"].append(int(row["reported_language_count"]))
    for row in per_prompt_rows_confirmed:
        grouped_confirmed[f"{row['provider']}/{row['model_slug']}"].append(int(row["reported_language_count"]))

    labels = sorted(set(grouped_raw) | set(grouped_confirmed))
    summary_raw_by_label = {f"{row['provider']}/{row['model_slug']}": row for row in summary_rows_raw}
    summary_confirmed_by_label = {f"{row['provider']}/{row['model_slug']}": row for row in summary_rows_confirmed}

    base_positions = list(range(1, len(labels) + 1))
    raw_positions = [p - 0.18 for p in base_positions]
    confirmed_positions = [p + 0.18 for p in base_positions]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 2.6), 5.6))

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
        ax.text(x0, union + 0.35, f"R U={int(union)}", color="#16a34a", fontsize=8, ha="left", va="bottom")
        ax.text(x0, inter + 0.35, f"R I={int(inter)}", color="#2563eb", fontsize=8, ha="left", va="bottom")

    for pos, label in zip(confirmed_positions, labels):
        row = summary_confirmed_by_label.get(label)
        if not row:
            continue
        inter = float(row.get("intersection_size") or 0)
        union = float(row.get("union_size") or 0)
        x0, x1 = pos - 0.11, pos + 0.11
        ax.hlines(inter, x0, x1, colors="#1d4ed8", linewidth=2.2, zorder=5)
        ax.hlines(union, x0, x1, colors="#15803d", linewidth=2.2, zorder=5)
        ax.text(x1, union + 0.35, f"C U={int(union)}", color="#15803d", fontsize=8, ha="right", va="bottom")
        ax.text(x1, inter + 0.35, f"C I={int(inter)}", color="#1d4ed8", fontsize=8, ha="right", va="bottom")

    ax.set_xticks(base_positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Reported supported-language count per prompt")
    ax.set_title("Raw vs LangID-confirmed support claims")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#94a3b8", lw=8, alpha=0.6, label="Raw claim distribution"),
            Line2D([0], [0], color="#f59e0b", lw=8, alpha=0.6, label="LangID-confirmed distribution"),
            Line2D([0], [0], color="#2563eb", lw=2, label="Raw intersection"),
            Line2D([0], [0], color="#16a34a", lw=2, label="Raw union"),
            Line2D([0], [0], color="#1d4ed8", lw=2.2, label="Confirmed intersection"),
            Line2D([0], [0], color="#15803d", lw=2.2, label="Confirmed union"),
        ],
        loc="upper left",
    )
    fig.tight_layout()

    out = charts_dir / f"three_models_violin_raw_vs_langid_confirmed{filename_suffix}.png"
    fig.savefig(out, dpi=170)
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

    selections: dict[str, tuple[str, str]] = {}
    for provider in providers:
        picked = choose_latest_error_free_judged_run(prompt_rows, provider)
        if picked is None:
            print(f"WARNING: No error-free + judged run found for provider '{provider}'. Skipping.")
            continue
        selections[provider] = picked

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

    by_provider = {str(r["provider"]): r for r in summary_rows}
    for provider in selections:
        row = by_provider.get(provider)
        if not row:
            print(f"WARNING: No summary row produced for provider '{provider}'.")
            continue
        if int(row["num_runs"]) != args.expected_runs:
            print(f"WARNING: Provider '{provider}' has {row['num_runs']} total runs (expected {args.expected_runs}).")
        if int(row["intersection_size"]) > int(row["union_size"]):
            print(f"WARNING: intersection_size > union_size for provider '{provider}' (data issue).")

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
    )

    print(f"Wrote summary CSV: {args.out_summary_csv}")
    print(f"Wrote comparison CSV: {args.out_comparison_summary_csv}")
    print(f"Wrote plot: {violin_path}")
    print(f"Wrote plot: {inter_union_path}")
    print(f"Wrote plot: {comparison_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
