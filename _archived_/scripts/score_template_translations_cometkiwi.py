#!/usr/bin/env python3
"""Score archived/current translated prompt templates with COMETKiwi QE."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEGACY_TEMPLATES = ROOT / "prompts" / "archive" / "templates_nllb600m_legacy_20260323.yaml"
DEFAULT_CURRENT_TEMPLATES = ROOT / "prompts" / "templates.yaml"
DEFAULT_OUT_DIR = ROOT / "results" / "analysis" / "template_translation_qe"
DEFAULT_MODEL = "Unbabel/wmt22-cometkiwi-da"
TRANSLATED_TASK_IDS = [
    "translation_to_en",
    "translation_from_en",
    "short_story",
    "teacher_conversation",
    "code_generation",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-templates", type=Path, default=DEFAULT_LEGACY_TEMPLATES)
    parser.add_argument("--current-templates", type=Path, default=DEFAULT_CURRENT_TEMPLATES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--limit-languages", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--allow-model-download", action="store_true")
    return parser.parse_args()


def load_templates(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    templates = payload.get("templates")
    if not isinstance(templates, dict):
        raise ValueError(f"Invalid templates mapping in {path}")
    return templates


def set_hf_cache_env(cache_dir: Path | None) -> None:
    if cache_dir is None:
        return
    cache_root = cache_dir.expanduser().resolve()
    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_root / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_root / "transformers"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_root / "datasets"))


def ensure_same_english_sources(legacy: dict[str, Any], current: dict[str, Any]) -> None:
    mismatched = [task for task in TRANSLATED_TASK_IDS if legacy.get(task) != current.get(task)]
    if mismatched:
        raise ValueError(f"English source templates differ between legacy/current files: {', '.join(mismatched)}")


def collect_records(
    *,
    legacy: dict[str, Any],
    current: dict[str, Any],
    limit_languages: int,
) -> list[dict[str, Any]]:
    codes: set[str] = set()
    for task_id in TRANSLATED_TASK_IDS:
        for source in (legacy, current):
            group = source.get(f"{task_id}_translated")
            if isinstance(group, dict):
                codes.update(code for code in group.keys() if isinstance(code, str) and code.strip())
    ordered_codes = sorted(codes)
    if limit_languages > 0:
        ordered_codes = ordered_codes[:limit_languages]

    records: list[dict[str, Any]] = []
    for task_id in TRANSLATED_TASK_IDS:
        english_template = str(current[task_id])
        legacy_group = legacy.get(f"{task_id}_translated") or {}
        current_group = current.get(f"{task_id}_translated") or {}
        if not isinstance(legacy_group, dict) or not isinstance(current_group, dict):
            raise ValueError(f"Invalid translated group for task {task_id}")
        for code in ordered_codes:
            for variant, group in (("legacy_600m", legacy_group), ("current_3p3b", current_group)):
                mt_text = group.get(code)
                if not isinstance(mt_text, str) or not mt_text.strip():
                    continue
                records.append(
                    {
                        "variant": variant,
                        "task_id": task_id,
                        "language_code": code,
                        "src": english_template,
                        "mt": mt_text.strip(),
                    }
                )
    return records


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        buckets[(row["variant"], row["task_id"])].append(float(row["cometkiwi_score"]))
    summary_rows: list[dict[str, Any]] = []
    for (variant, task_id), scores in sorted(buckets.items()):
        summary_rows.append(
            {
                "variant": variant,
                "task_id": task_id,
                "count": len(scores),
                "mean_score": round(statistics.mean(scores), 6),
                "median_score": round(statistics.median(scores), 6),
                "min_score": round(min(scores), 6),
                "max_score": round(max(scores), 6),
            }
        )
    return summary_rows


def paired_delta_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for row in rows:
        key = (row["task_id"], row["language_code"])
        by_key[key][row["variant"]] = float(row["cometkiwi_score"])
    delta_rows: list[dict[str, Any]] = []
    for (task_id, language_code), scores in sorted(by_key.items()):
        if "legacy_600m" not in scores or "current_3p3b" not in scores:
            continue
        delta = scores["current_3p3b"] - scores["legacy_600m"]
        delta_rows.append(
            {
                "task_id": task_id,
                "language_code": language_code,
                "legacy_600m_score": round(scores["legacy_600m"], 6),
                "current_3p3b_score": round(scores["current_3p3b"], 6),
                "delta_current_minus_legacy": round(delta, 6),
            }
        )
    return delta_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    set_hf_cache_env(args.cache_dir)
    legacy = load_templates(args.legacy_templates)
    current = load_templates(args.current_templates)
    ensure_same_english_sources(legacy, current)
    rows = collect_records(legacy=legacy, current=current, limit_languages=args.limit_languages)
    if not rows:
        raise RuntimeError("No translated template rows found to score.")

    from comet import download_model, load_from_checkpoint

    model_path = download_model(
        args.model,
        saving_directory=str(args.cache_dir) if args.cache_dir else None,
        local_files_only=not args.allow_model_download,
    )
    model = load_from_checkpoint(model_path, local_files_only=not args.allow_model_download)
    predictions = model.predict(
        [{"src": row["src"], "mt": row["mt"]} for row in rows],
        batch_size=args.batch_size,
        gpus=args.gpus,
    )
    scores = list(predictions.scores)
    if len(scores) != len(rows):
        raise RuntimeError(f"Expected {len(rows)} scores but received {len(scores)}")
    for row, score in zip(rows, scores):
        row["cometkiwi_score"] = round(float(score), 6)

    summary_rows = summarize_rows(rows)
    delta_rows = paired_delta_rows(rows)
    overall = {
        "model": args.model,
        "legacy_templates": str(args.legacy_templates),
        "current_templates": str(args.current_templates),
        "num_scored_rows": len(rows),
        "num_delta_rows": len(delta_rows),
    }
    if delta_rows:
        deltas = [float(row["delta_current_minus_legacy"]) for row in delta_rows]
        overall["delta_mean"] = round(statistics.mean(deltas), 6)
        overall["delta_median"] = round(statistics.median(deltas), 6)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "template_qe_scores.csv", rows)
    write_csv(args.out_dir / "template_qe_summary.csv", summary_rows)
    write_csv(args.out_dir / "template_qe_delta.csv", delta_rows)
    (args.out_dir / "template_qe_overall.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")
    print(f"Scored rows: {len(rows)}")
    print(f"Summary: {args.out_dir / 'template_qe_summary.csv'}")
    print(f"Delta: {args.out_dir / 'template_qe_delta.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
