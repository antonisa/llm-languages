#!/usr/bin/env python3
"""Score multiple translated template variants with COMETKiwi QE."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "results" / "analysis" / "template_translation_qe_variants"
DEFAULT_MODEL = "Unbabel/wmt22-cometkiwi-da"
DEFAULT_VARIANTS = [
    ("nllb_600m", ROOT / "prompts" / "archive" / "templates_nllb600m_legacy_20260323.yaml"),
    ("nllb_3p3b", ROOT / "prompts" / "templates.yaml"),
    ("googletrans", ROOT / "prompts" / "templates-google-translate.yaml"),
]
TRANSLATED_TASK_IDS = [
    "translation_to_en",
    "translation_from_en",
    "short_story",
    "teacher_conversation",
    "code_generation",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="Variant spec in the form label=/abs/or/rel/path.yaml. May be passed multiple times.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--limit-languages", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--allow-model-download", action="store_true")
    return parser.parse_args()


def resolve_variants(raw_specs: list[str]) -> list[tuple[str, Path]]:
    if not raw_specs:
        return [(label, path) for label, path in DEFAULT_VARIANTS]
    variants: list[tuple[str, Path]] = []
    for spec in raw_specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --variant '{spec}'. Expected label=path.")
        label, path_text = spec.split("=", 1)
        label = label.strip()
        if not label:
            raise ValueError(f"Invalid empty variant label in '{spec}'.")
        path = Path(path_text.strip()).expanduser()
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        variants.append((label, path))
    return variants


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


def ensure_same_english_sources(variant_payloads: dict[str, dict[str, Any]]) -> None:
    labels = list(variant_payloads.keys())
    if not labels:
        return
    base_label = labels[0]
    base_templates = variant_payloads[base_label]
    mismatches: list[str] = []
    for label in labels[1:]:
        current = variant_payloads[label]
        for task in TRANSLATED_TASK_IDS:
            if base_templates.get(task) != current.get(task):
                mismatches.append(f"{task}: {base_label} != {label}")
    if mismatches:
        raise ValueError("English source templates differ across variants: " + "; ".join(mismatches))


def collect_codes(variant_payloads: dict[str, dict[str, Any]], limit_languages: int) -> list[str]:
    codes: set[str] = set()
    for payload in variant_payloads.values():
        for task_id in TRANSLATED_TASK_IDS:
            group = payload.get(f"{task_id}_translated")
            if isinstance(group, dict):
                codes.update(code for code in group.keys() if isinstance(code, str) and code.strip())
    ordered = sorted(codes)
    if limit_languages > 0:
        ordered = ordered[:limit_languages]
    return ordered


def collect_rows(variant_payloads: dict[str, dict[str, Any]], codes: list[str]) -> list[dict[str, Any]]:
    if not variant_payloads:
        return []
    english_templates = next(iter(variant_payloads.values()))
    rows: list[dict[str, Any]] = []
    for task_id in TRANSLATED_TASK_IDS:
        english_template = str(english_templates[task_id])
        for code in codes:
            for variant, payload in variant_payloads.items():
                group = payload.get(f"{task_id}_translated") or {}
                if not isinstance(group, dict):
                    raise ValueError(f"Invalid translated group for task {task_id} in variant {variant}")
                mt_text = group.get(code)
                if not isinstance(mt_text, str) or not mt_text.strip():
                    continue
                rows.append(
                    {
                        "variant": variant,
                        "task_id": task_id,
                        "language_code": code,
                        "src": english_template,
                        "mt": mt_text.strip(),
                    }
                )
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        buckets[(row["variant"], row["task_id"])].append(float(row["cometkiwi_score"]))
    out: list[dict[str, Any]] = []
    for (variant, task_id), scores in sorted(buckets.items()):
        out.append(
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
    return out


def pairwise_delta_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for row in rows:
        by_key[(row["task_id"], row["language_code"])][row["variant"]] = float(row["cometkiwi_score"])

    out: list[dict[str, Any]] = []
    for (task_id, language_code), scores in sorted(by_key.items()):
        variants = sorted(scores.keys())
        for left, right in itertools.combinations(variants, 2):
            out.append(
                {
                    "task_id": task_id,
                    "language_code": language_code,
                    "variant_a": left,
                    "variant_b": right,
                    "score_a": round(scores[left], 6),
                    "score_b": round(scores[right], 6),
                    "delta_b_minus_a": round(scores[right] - scores[left], 6),
                }
            )
    return out


def pairwise_summary(delta_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in delta_rows:
        buckets[(row["variant_a"], row["variant_b"], row["task_id"])].append(float(row["delta_b_minus_a"]))
    out: list[dict[str, Any]] = []
    for (variant_a, variant_b, task_id), deltas in sorted(buckets.items()):
        out.append(
            {
                "variant_a": variant_a,
                "variant_b": variant_b,
                "task_id": task_id,
                "count": len(deltas),
                "mean_delta_b_minus_a": round(statistics.mean(deltas), 6),
                "median_delta_b_minus_a": round(statistics.median(deltas), 6),
                "min_delta_b_minus_a": round(min(deltas), 6),
                "max_delta_b_minus_a": round(max(deltas), 6),
            }
        )
    return out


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
    variants = resolve_variants(args.variant)
    set_hf_cache_env(args.cache_dir)
    payloads: dict[str, dict[str, Any]] = {}
    variant_manifest: list[dict[str, str]] = []
    for label, path in variants:
        if not path.exists():
            raise FileNotFoundError(f"Variant '{label}' missing file: {path}")
        payloads[label] = load_templates(path)
        variant_manifest.append({"label": label, "path": str(path)})
    ensure_same_english_sources(payloads)
    codes = collect_codes(payloads, args.limit_languages)
    rows = collect_rows(payloads, codes)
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
    delta_rows = pairwise_delta_rows(rows)
    delta_summary_rows = pairwise_summary(delta_rows)
    overall = {
        "model": args.model,
        "variants": variant_manifest,
        "num_scored_rows": len(rows),
        "num_pairwise_delta_rows": len(delta_rows),
        "num_languages_considered": len(codes),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "template_variant_qe_scores.csv", rows)
    write_csv(args.out_dir / "template_variant_qe_summary.csv", summary_rows)
    write_csv(args.out_dir / "template_variant_qe_pairwise_delta.csv", delta_rows)
    write_csv(args.out_dir / "template_variant_qe_pairwise_summary.csv", delta_summary_rows)
    (args.out_dir / "template_variant_qe_overall.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")
    print(f"Scored rows: {len(rows)}")
    print(f"Summary: {args.out_dir / 'template_variant_qe_summary.csv'}")
    print(f"Pairwise summary: {args.out_dir / 'template_variant_qe_pairwise_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
