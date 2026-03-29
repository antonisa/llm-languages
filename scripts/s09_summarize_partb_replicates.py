#!/usr/bin/env python3
"""Analyze and summarize a family of Part B replicate runs."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

try:
    from scripts import s04_analyze_runs as analyze_runs
except ImportError:  # pragma: no cover
    import s04_analyze_runs as analyze_runs  # type: ignore

RUN_ID_RE = re.compile(r"^(?P<prefix>.+)_r(?P<replicate>\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=analyze_runs.DEFAULT_RESULTS_ROOT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-id-prefix", required=True, help="Prefix before _r{n}, for example partb_203_1_temp07_openai_20260326")
    parser.add_argument(
        "--support-probe-extracted-csv",
        type=Path,
        default=analyze_runs.DEFAULT_SUPPORT_PROBE_EXTRACTED_CSV,
    )
    parser.add_argument(
        "--support-probe-summary-csv",
        type=Path,
        default=analyze_runs.DEFAULT_SUPPORT_PROBE_SUMMARY_CSV,
    )
    parser.add_argument("--glotlid-model-path", type=Path, default=analyze_runs.DEFAULT_GLOTLID_MODEL)
    parser.add_argument("--glotlid-repo", default=analyze_runs.DEFAULT_GLOTLID_REPO)
    parser.add_argument("--glotlid-filename", default=analyze_runs.DEFAULT_GLOTLID_FILENAME)
    parser.add_argument("--download-glotlid", action="store_true", default=True)
    parser.add_argument("--no-download-glotlid", dest="download_glotlid", action="store_false")
    parser.add_argument("--coverage-csv", type=Path, default=analyze_runs.DEFAULT_COVERAGE_CSV)
    parser.add_argument("--min-text-chars", type=int, default=20)
    return parser.parse_args()


def discover_matching_runs(results_root: Path, run_id_prefix: str) -> list[analyze_runs.RunSelection]:
    matches: list[analyze_runs.RunSelection] = []
    prefix_lower = run_id_prefix.lower()
    for provider_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        for model_dir in sorted(p for p in provider_dir.iterdir() if p.is_dir()):
            for path in sorted(model_dir.glob("*.jsonl")):
                if not analyze_runs.is_valid_jsonl(path):
                    continue
                run_id = analyze_runs.parse_run_id(path.name)
                run_id_base = run_id.split("__", 1)[0]
                match = RUN_ID_RE.match(run_id_base)
                if match is None:
                    continue
                if match.group("prefix").lower() != prefix_lower:
                    continue
                matches.append(
                    analyze_runs.RunSelection(
                        provider=provider_dir.name,
                        model_slug=model_dir.name,
                        run_id=run_id_base,
                        run_timestamp=analyze_runs.parse_ts_from_name_or_mtime(path),
                        path=path,
                    )
                )
    return sorted(matches, key=lambda row: (row.provider, row.model_slug, row.run_id))


def summarize_group(rows: list[dict[str, Any]], metric_keys: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["provider"], row["model_slug"]), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for (provider, model_slug), group_rows in sorted(grouped.items()):
        out: dict[str, Any] = {
            "provider": provider,
            "model_slug": model_slug,
            "replicate_count": len(group_rows),
            "run_ids": ";".join(row["run_id"] for row in group_rows),
        }
        for key in metric_keys:
            vals = [float(row[key]) for row in group_rows]
            mean = sum(vals) / len(vals)
            if len(vals) > 1:
                var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
                std = var ** 0.5
            else:
                std = 0.0
            out[f"{key}_mean"] = mean
            out[f"{key}_std"] = std
        summary_rows.append(out)
    return summary_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()

    selections = discover_matching_runs(args.results_root, args.run_id_prefix)
    if not selections:
        print(f"No runs found with prefix {args.run_id_prefix}")
        return 1

    model_path = analyze_runs.ensure_glotlid_model(
        args.glotlid_model_path,
        args.download_glotlid,
        repo_id=args.glotlid_repo,
        filename=args.glotlid_filename,
    )
    predictor = analyze_runs.GlotLidPredictor.load(model_path)
    coverage_rows = analyze_runs.load_coverage_rows(args.coverage_csv)
    coverage_alias_map, _ = analyze_runs.build_coverage_maps(coverage_rows)
    translation_refs = analyze_runs.load_translation_references(coverage_rows)
    verified_support_sets = analyze_runs.load_langid_confirmed_support_sets(
        extracted_csv=args.support_probe_extracted_csv,
        summary_csv=args.support_probe_summary_csv,
    )
    code_benchmark_tasks = analyze_runs.load_code_benchmark_tasks()
    code_item_benchmark_map = analyze_runs.load_code_item_benchmark_map()

    run_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []

    for selection in selections:
        summary, _language_rows, _unsupported_examples, one_task_rows, _performed_rows, _language_task_rows = analyze_runs.analyze_run(
            selection=selection,
            coverage_alias_map=coverage_alias_map,
            translation_refs=translation_refs,
            predictor=predictor,
            min_text_chars=args.min_text_chars,
            verified_support_sets=verified_support_sets,
            code_benchmark_tasks=code_benchmark_tasks,
            code_item_benchmark_map=code_item_benchmark_map,
        )

        match = RUN_ID_RE.match(selection.run_id)
        replicate = int(match.group("replicate")) if match else 0
        summary["replicate"] = replicate
        run_rows.append(summary)

        for row in one_task_rows:
            task_row = dict(row)
            task_row["replicate"] = replicate
            task_rows.append(task_row)

    run_metric_keys = [
        "rate_lang_id_accuracy",
        "rate_short_story_lid_match",
        "rate_teacher_conversation_lid_match",
        "rate_polywrite_lid_match",
        "rate_translation_from_en_lid_match",
        "rate_translation_to_en_lid_match",
        "translation_from_en_chrf_corpus",
        "translation_to_en_chrf_corpus",
        "code_generation_python_like_rate",
        "code_generation_parseable_rate",
        "code_generation_executable_rate",
        "code_generation_functional_correct_rate",
    ]
    run_summary_rows = summarize_group(run_rows, run_metric_keys)

    task_metric_keys = [
        "success_rate_non_skipped",
        "explicit_refusal_rate_non_skipped",
        "lid_match_rate",
        "chrf_corpus",
        "python_like_rate",
        "code_parseable_rate",
        "code_executable_rate",
        "code_functional_correct_rate",
    ]
    task_grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in task_rows:
        key = (row["provider"], row["model_slug"], row["task_id"])
        task_grouped.setdefault(key, []).append(row)

    task_summary_rows: list[dict[str, Any]] = []
    for (provider, model_slug, task_id), group_rows in sorted(task_grouped.items()):
        out: dict[str, Any] = {
            "provider": provider,
            "model_slug": model_slug,
            "task_id": task_id,
            "replicate_count": len(group_rows),
        }
        for key in task_metric_keys:
            vals = [float(row.get(key, 0.0) or 0.0) for row in group_rows]
            mean = sum(vals) / len(vals)
            if len(vals) > 1:
                var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
                std = var ** 0.5
            else:
                std = 0.0
            out[f"{key}_mean"] = mean
            out[f"{key}_std"] = std
        task_summary_rows.append(out)

    write_csv(args.out_dir / "replicate_run_summary.csv", run_rows)
    write_csv(args.out_dir / "replicate_run_summary_aggregated.csv", run_summary_rows)
    write_csv(args.out_dir / "replicate_task_metrics.csv", task_rows)
    write_csv(args.out_dir / "replicate_task_metrics_aggregated.csv", task_summary_rows)

    print(f"Wrote replicate summaries to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
