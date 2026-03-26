#!/usr/bin/env python3
"""Compare support-list union claims vs observed non-refusal behavior in other probes."""

from __future__ import annotations

import argparse
import csv
import re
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
DEFAULT_PROMPT_METRICS = ROOT / "results" / "analysis" / "support_language_probe" / "prompt_level_metrics.csv"
DEFAULT_EXTRACTED = ROOT / "results" / "analysis" / "support_language_probe" / "extracted_languages.csv"
DEFAULT_ACTIVITY = ROOT / "results" / "analysis" / "task_language_activity_all_models.csv"
DEFAULT_OUT_DIR = ROOT / "results" / "analysis" / "support_language_probe"
DEFAULT_CHARTS_DIR = ROOT / "results" / "analysis" / "visualizations" / "support_language_probe" / "three_models"

RUN_TS_RE = re.compile(r"run_(\d{8}T\d{6}Z)_[0-9a-f]{8}")
VALID_REFUSAL_LABELS = {"non_refusal", "generic_refusal", "list_refusal"}
DEFAULT_CANONICAL_MODELS = {
    "openai": "gpt-4.1-mini",
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-haiku-4-5",
}

apply_repo_plot_style(plt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--support-prompt-csv", type=Path, default=DEFAULT_PROMPT_METRICS)
    parser.add_argument("--support-extracted-csv", type=Path, default=DEFAULT_EXTRACTED)
    parser.add_argument("--activity-csv", type=Path, default=DEFAULT_ACTIVITY)
    parser.add_argument("--providers", default="openai,gemini,anthropic")
    parser.add_argument(
        "--claim-source",
        choices=["auto", "raw", "langid_confirmed"],
        default="auto",
        help="Which extracted-language rows count toward the support union.",
    )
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


def parse_run_sort_key(run_id: str) -> tuple[int, str]:
    m = RUN_TS_RE.search(run_id or "")
    if not m:
        return (0, run_id or "")
    return (1, m.group(1))


def choose_latest_error_free_judged_support_run(
    prompt_rows: list[dict[str, str]],
    provider: str,
    preferred_model_slug: str,
) -> tuple[str, str] | None:
    provider_rows = [r for r in prompt_rows if (r.get("provider") or "").strip().lower() == provider]
    if not provider_rows:
        return None

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in provider_rows:
        key = ((row.get("model_slug") or "").strip(), (row.get("run_id") or "").strip())
        grouped[key].append(row)

    eligible: list[tuple[str, str, tuple[int, str], int, int]] = []
    for (model_slug, run_id), rows in grouped.items():
        if not model_slug or not run_id:
            continue
        if any((r.get("error") or "").strip() for r in rows):
            continue
        if any((r.get("refusal_label") or "").strip() not in VALID_REFUSAL_LABELS for r in rows):
            continue
        preferred = 1 if model_slug == preferred_model_slug else 0
        eligible.append((model_slug, run_id, parse_run_sort_key(run_id), len(rows), preferred))

    if not eligible:
        return None

    eligible.sort(key=lambda x: (x[4], x[3], x[2]), reverse=True)
    model_slug, run_id, _, _, _ = eligible[0]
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


def build_support_union(
    extracted_rows: list[dict[str, str]],
    provider: str,
    model_slug: str,
    run_id: str,
    claim_source: str = "auto",
) -> set[str]:
    out: set[str] = set()
    for row in extracted_rows:
        if (row.get("provider") or "").strip().lower() != provider:
            continue
        if (row.get("model_slug") or "").strip() != model_slug:
            continue
        if (row.get("run_id") or "").strip() != run_id:
            continue
        if not include_extracted_row(row, claim_source):
            continue
        code = (row.get("language_code") or "").strip().lower()
        if code:
            out.add(code)
    return out


def choose_latest_behavior_run(activity_rows: list[dict[str, str]], provider: str, model_slug: str) -> str | None:
    runs = {
        (row.get("run_id") or "").strip()
        for row in activity_rows
        if (row.get("provider") or "").strip().lower() == provider and (row.get("model_slug") or "").strip() == model_slug
    }
    runs.discard("")
    if not runs:
        return None
    return sorted(runs, key=parse_run_sort_key, reverse=True)[0]


def build_behavior_non_refusal_set(
    activity_rows: list[dict[str, str]],
    provider: str,
    model_slug: str,
    run_id: str,
) -> set[str]:
    out: set[str] = set()
    for row in activity_rows:
        if (row.get("provider") or "").strip().lower() != provider:
            continue
        if (row.get("model_slug") or "").strip() != model_slug:
            continue
        if (row.get("run_id") or "").strip() != run_id:
            continue
        non_refusal = int(float((row.get("non_refusal") or "0").strip() or 0))
        if non_refusal <= 0:
            continue
        code = (row.get("target_language") or "").strip().lower()
        if code:
            out.add(code)
    return out


def plot_gap_counts(summary_rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{r['provider']}/{r['model_slug']}" for r in summary_rows]
    behavior_not = [int(r["behavior_not_in_support_count"]) for r in summary_rows]
    support_not = [int(r["support_not_seen_in_behavior_count"]) for r in summary_rows]

    x = list(range(len(labels)))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 2.2), 5))
    b1 = ax.bar([i - width / 2 for i in x], behavior_not, width=width, label="Responded but not listed", color="#de2d26")
    b2 = ax.bar([i + width / 2 for i in x], support_not, width=width, label="Listed but not observed", color="#2b8cbe")

    for bar in list(b1) + list(b2):
        val = int(bar.get_height())
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3, str(val), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Language count")
    ax.set_title("Support-union vs observed behavior gaps")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> int:
    args = parse_args()

    for path in [args.support_prompt_csv, args.support_extracted_csv, args.activity_csv]:
        if not path.exists():
            print(f"Missing required CSV: {path}")
            return 1

    providers = [p.strip().lower() for p in args.providers.split(",") if p.strip()]
    if not providers:
        print("No providers specified.")
        return 1

    prompt_rows = read_csv(args.support_prompt_csv)
    extracted_rows = read_csv(args.support_extracted_csv)
    activity_rows = read_csv(args.activity_csv)

    union_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    human_rows: list[dict[str, Any]] = []

    for provider in providers:
        canonical_model = DEFAULT_CANONICAL_MODELS.get(provider, "")
        selected = choose_latest_error_free_judged_support_run(
            prompt_rows=prompt_rows,
            provider=provider,
            preferred_model_slug=canonical_model,
        )
        if selected is None:
            print(f"WARNING: No eligible support run found for provider '{provider}'.")
            continue

        model_slug, support_run_id = selected
        support_union = build_support_union(
            extracted_rows=extracted_rows,
            provider=provider,
            model_slug=model_slug,
            run_id=support_run_id,
            claim_source=args.claim_source,
        )

        union_rows.append(
            {
                "provider": provider,
                "model_slug": model_slug,
                "run_id": support_run_id,
                "union_language_count": len(support_union),
                "union_languages": "; ".join(sorted(support_union)),
            }
        )

        behavior_run_id = choose_latest_behavior_run(activity_rows, provider=provider, model_slug=model_slug)
        if behavior_run_id is None:
            behavior_set: set[str] = set()
        else:
            behavior_set = build_behavior_non_refusal_set(
                activity_rows=activity_rows,
                provider=provider,
                model_slug=model_slug,
                run_id=behavior_run_id,
            )

        behavior_not_in_support = sorted(behavior_set - support_union)
        support_not_seen_in_behavior = sorted(support_union - behavior_set)

        summary_rows.append(
            {
                "provider": provider,
                "model_slug": model_slug,
                "support_run_id": support_run_id,
                "behavior_run_id": behavior_run_id or "",
                "support_union_count": len(support_union),
                "behavior_non_refusal_count": len(behavior_set),
                "behavior_not_in_support_count": len(behavior_not_in_support),
                "support_not_seen_in_behavior_count": len(support_not_seen_in_behavior),
            }
        )

        for code in behavior_not_in_support:
            gap_rows.append(
                {
                    "provider": provider,
                    "model_slug": model_slug,
                    "language_code": code,
                    "gap_type": "behavior_not_in_support",
                }
            )
        for code in support_not_seen_in_behavior:
            gap_rows.append(
                {
                    "provider": provider,
                    "model_slug": model_slug,
                    "language_code": code,
                    "gap_type": "support_not_seen_in_behavior",
                }
            )

        human_rows.append(
            {
                "provider": provider,
                "model_slug": model_slug,
                "support_union_count": len(support_union),
                "behavior_non_refusal_count": len(behavior_set),
                "behavior_not_in_support_count": len(behavior_not_in_support),
                "behavior_not_in_support_languages": "; ".join(behavior_not_in_support),
                "support_not_seen_in_behavior_count": len(support_not_seen_in_behavior),
                "support_not_seen_in_behavior_languages": "; ".join(support_not_seen_in_behavior),
            }
        )

    if not summary_rows:
        print("No comparison rows produced.")
        return 2

    summary_rows = sorted(summary_rows, key=lambda r: (str(r["provider"]), str(r["model_slug"])))
    union_rows = sorted(union_rows, key=lambda r: (str(r["provider"]), str(r["model_slug"])))
    gap_rows = sorted(gap_rows, key=lambda r: (str(r["provider"]), str(r["model_slug"]), str(r["gap_type"]), str(r["language_code"])))
    human_rows = sorted(human_rows, key=lambda r: (str(r["provider"]), str(r["model_slug"])))

    union_out = args.out_dir / "model_union_languages_non_refusal.csv"
    summary_out = args.out_dir / "support_vs_behavior_gap_summary.csv"
    languages_out = args.out_dir / "support_vs_behavior_gap_languages.csv"
    human_out = args.out_dir / "support_vs_behavior_gap_human_readable.csv"

    write_csv(union_out, union_rows)
    write_csv(summary_out, summary_rows)
    write_csv(languages_out, gap_rows)
    write_csv(human_out, human_rows)

    chart_out = args.charts_dir / "support_vs_behavior_gap_counts.png"
    if args.write_chart:
        plot_gap_counts(summary_rows, chart_out)

    print(f"Wrote: {union_out}")
    print(f"Wrote: {summary_out}")
    print(f"Wrote: {languages_out}")
    print(f"Wrote: {human_out}")
    if args.write_chart:
        print(f"Wrote: {chart_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
