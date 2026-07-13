#!/usr/bin/env python3
"""Rebuild the translation-QE and GlotLID audits reported in the rebuttal.

This script deliberately separates expensive model scoring from aggregation:

* COMETKiwi prompt-level scores are read from the checked-in score CSV produced
  by ``_archived_/scripts/score_template_translations_cometkiwi.py``.
* GlotLID is run locally on the ten monolingual reference samples used by the
  evaluation pipeline.

The outputs are compact CSV/JSON files suitable for checking into the repo.
Run this on an allocated compute node because loading and applying GlotLID is
CPU- and memory-intensive.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Iterable

try:
    import fasttext
except ImportError:  # pragma: no cover - surfaced with a clearer message in main
    fasttext = None  # type: ignore[assignment]

try:
    import yaml
except ImportError:  # pragma: no cover - surfaced with a clearer message in main
    yaml = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QE_SCORES = (
    ROOT
    / "_archived_"
    / "results"
    / "analysis"
    / "template_translation_qe"
    / "template_qe_scores.csv"
)
DEFAULT_TAXONOMY = (
    ROOT
    / "_archived_"
    / "repo_surface_20260327"
    / "data"
    / "linguisticdiversity"
    / "lang2tax.txt"
)
DEFAULT_FLORES_CODES = ROOT / "data" / "mhumaneval-benchmark" / "language codes (flores 200).json"
DEFAULT_TEMPLATES = ROOT / "prompts" / "templates.yaml"
DEFAULT_MONOLINGUAL = ROOT / "data" / "monolingual"
DEFAULT_POLYWRITE_TAXONOMY = (
    ROOT
    / "results"
    / "analysis"
    / "figure3_4_polywrite_gpt54"
    / "polywrite_language_taxonomy_classes.csv"
)
DEFAULT_GLOTLID_MODEL = ROOT / "data" / "models" / "glotlid_model.bin"
DEFAULT_OUT_DIR = ROOT / "results" / "analysis" / "rebuttal_audits"

# The Figure 2 prompt suite contains five NLLB codes whose base-code sample is
# stored under the closest available GlotLID/coverage code. Kongo is the sole
# prompt language without a local ten-sample reference file, yielding 201.
FIGURE2_REFERENCE_CODE_OVERRIDES = {
    "acq": "ara",
    "ajp": "apc",
    "aka": "twi",
    "est": "ekk",
    "grn": "gug",
}

# Names used by FLORES/NLLB and PolyWrite do not always use the spelling in the
# Joshi et al. taxonomy. Values below are taxonomy spellings.
TAXONOMY_NAME_ALIASES = {
    "akan": "akan",
    "central kurdish": "kurdish (sorani)",
    "chinese (simplified)": "mandarin",
    "chinese (traditional)": "mandarin",
    "fon": "fongbe",
    "greek": "greek",
    "guarani": "guarani",
    "kyrgyz": "kirghiz",
    "mandarin chinese": "mandarin",
    "meitei": "meithei",
    "modern standard arabic": "arabic",
    "modern standard arabic (romanized)": "arabic",
    "nigerian fulfulde": "fula",
    "northern sotho": "sepedi",
    "nyanja": "chichewa",
    "punjabi": "eastern punjabi",
    "scottish gaelic": "gaelic",
    "standard tibetan": "tibetan",
    "swati": "swati",
    "ta’izzi-adeni arabic": "arabic",
    "ta'izzi-adeni arabic": "arabic",
    "yue chinese": "cantonese",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qe-scores", type=Path, default=DEFAULT_QE_SCORES)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY)
    parser.add_argument("--flores-codes", type=Path, default=DEFAULT_FLORES_CODES)
    parser.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATES)
    parser.add_argument("--monolingual-dir", type=Path, default=DEFAULT_MONOLINGUAL)
    parser.add_argument("--polywrite-taxonomy", type=Path, default=DEFAULT_POLYWRITE_TAXONOMY)
    parser.add_argument("--glotlid-model", type=Path, default=DEFAULT_GLOTLID_MODEL)
    parser.add_argument(
        "--min-text-chars",
        type=int,
        default=20,
        help="Match the evaluation pipeline: shorter samples receive no LangID decision.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-glotlid", action="store_true")
    return parser.parse_args()


def normalize_name(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).strip().casefold()
    text = " ".join(text.replace("_", " ").split())
    return text


def strip_script_qualifier(name: str) -> str:
    for suffix in (
        " (arabic script)",
        " (latin script)",
        " (romanized)",
        " (simplified)",
        " (traditional)",
    ):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def read_taxonomy(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            name, class_text = raw.rsplit(",", 1)
            out[normalize_name(name)] = int(class_text)
    return out


def taxonomy_class(name: str, taxonomy: dict[str, int]) -> int | None:
    normalized = normalize_name(name)
    candidates = [normalized, strip_script_qualifier(normalized)]
    candidates.extend(TAXONOMY_NAME_ALIASES.get(candidate, candidate) for candidate in list(candidates))
    for candidate in candidates:
        if candidate in taxonomy:
            return taxonomy[candidate]
    return None


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else math.nan


def build_qe_audit(args: argparse.Namespace) -> dict[str, object]:
    name_to_code = json.loads(args.flores_codes.read_text(encoding="utf-8"))
    code_to_name = {str(code): str(name) for name, code in name_to_code.items()}

    # Use the exact code-to-class assignments behind Figure 3. This is also the
    # 141-language subset used for the rebuttal's resource-class breakdown;
    # all 1,010 prompt translations remain represented in the prompt-level file.
    class_by_base_code: dict[str, int] = {}
    with args.polywrite_taxonomy.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            class_by_base_code[row["target_language"].strip().casefold()] = int(row["taxonomy_class"])

    prompt_rows: list[dict[str, object]] = []
    with args.qe_scores.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] != "current_3p3b":
                continue
            code = row["language_code"]
            language_name = code_to_name.get(code, code)
            resource_class = class_by_base_code.get(code.split("_", 1)[0].casefold())
            prompt_rows.append(
                {
                    "language_code": code,
                    "language_name": language_name,
                    "resource_class": "" if resource_class is None else resource_class,
                    "task_id": row["task_id"],
                    "cometkiwi_score": float(row["cometkiwi_score"]),
                }
            )

    # FLORES has two script-specific codes for a few languages (for example,
    # ace_Arab/ace_Latn). The resource taxonomy is language-level, so first
    # average script variants within each base-language/task pair. This yields
    # the 141 languages x 5 prompts used in the rebuttal's class breakdown.
    grouped_scores: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for row in prompt_rows:
        if row["resource_class"] != "":
            base_code = str(row["language_code"]).split("_", 1)[0].casefold()
            grouped_scores[(base_code, str(row["task_id"]), int(row["resource_class"]))].append(
                float(row["cometkiwi_score"])
            )

    class_rows: list[dict[str, object]] = []
    by_class: dict[int, list[float]] = defaultdict(list)
    for (_base_code, _task_id, resource_class), scores in grouped_scores.items():
        by_class[resource_class].append(mean(scores))
    for resource_class in sorted(by_class):
        scores = by_class[resource_class]
        class_rows.append(
            {
                "resource_class": resource_class,
                "languages": len(scores) // 5,
                "prompts": len(scores),
                "mean": round(mean(scores), 6),
                "median": round(statistics.median(scores), 6),
                "min": round(min(scores), 6),
                "max": round(max(scores), 6),
            }
        )

    write_csv(
        args.out_dir / "prompt_translation_qe_by_prompt.csv",
        prompt_rows,
        ["language_code", "language_name", "resource_class", "task_id", "cometkiwi_score"],
    )
    write_csv(
        args.out_dir / "prompt_translation_qe_by_resource_class.csv",
        class_rows,
        ["resource_class", "languages", "prompts", "mean", "median", "min", "max"],
    )
    return {
        "qe_model": "Unbabel/wmt22-cometkiwi-da",
        "translation_model": "facebook/nllb-200-3.3B",
        "languages": len({str(row["language_code"]) for row in prompt_rows}),
        "prompts": len(prompt_rows),
        "resource_class_subset": "141-language Figure 3 overlap",
        "by_resource_class": class_rows,
    }


def normalize_glotlid_base(label: str) -> str:
    return label.removeprefix("__label__").split("_", 1)[0].casefold()


def read_samples(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]


def figure2_languages(templates_path: Path, monolingual_dir: Path) -> list[dict[str, str]]:
    if yaml is None:
        raise RuntimeError("PyYAML is required for the GlotLID audit")
    payload = yaml.safe_load(templates_path.read_text(encoding="utf-8"))
    prompt_codes = sorted(payload["templates"]["translation_to_en_translated"])
    rows: list[dict[str, str]] = []
    for prompt_code in prompt_codes:
        expected = prompt_code.split("_", 1)[0].casefold()
        reference = FIGURE2_REFERENCE_CODE_OVERRIDES.get(expected, expected)
        path = monolingual_dir / f"{reference}.txt"
        if not path.exists():
            continue
        rows.append(
            {
                "language_code": prompt_code,
                "expected_code": expected,
                "reference_code": reference,
                "resource_class": "",
            }
        )
    return rows


def figure3_languages(path: Path, monolingual_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            expected = row["target_language"].strip().casefold()
            sample_path = monolingual_dir / f"{expected}.txt"
            if not sample_path.exists():
                continue
            rows.append(
                {
                    "language_code": expected,
                    "expected_code": expected,
                    "reference_code": expected,
                    "resource_class": row["taxonomy_class"],
                }
            )
    return rows


def run_glotlid_suite(
    suite: str,
    languages: list[dict[str, str]],
    model: object,
    monolingual_dir: Path,
    min_text_chars: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    detail_rows: list[dict[str, object]] = []
    for language in languages:
        samples = read_samples(monolingual_dir / f"{language['reference_code']}.txt")
        if len(samples) != 10:
            raise RuntimeError(
                f"Expected 10 samples for {language['reference_code']}, found {len(samples)}"
            )
        for sample_index, sample in enumerate(samples, start=1):
            candidate = " ".join(sample.split())
            no_decision = len(candidate) < min_text_chars
            if no_decision:
                raw_label = ""
                score = math.nan
            else:
                labels, scores = model.predict(candidate, k=1)  # type: ignore[attr-defined]
                raw_label = str(labels[0]).removeprefix("__label__") if labels else ""
                score = float(scores[0]) if len(scores) else math.nan
                no_decision = not raw_label
            predicted_base = "" if no_decision else normalize_glotlid_base(raw_label)
            exact_match = bool(predicted_base and predicted_base == language["expected_code"])
            detail_rows.append(
                {
                    "suite": suite,
                    "language_code": language["language_code"],
                    "expected_code": language["expected_code"],
                    "reference_code": language["reference_code"],
                    "resource_class": language["resource_class"],
                    "sample_index": sample_index,
                    "predicted_label": raw_label,
                    "confidence": "" if math.isnan(score) else round(score, 8),
                    "no_decision": int(no_decision),
                    "strict_exact_match": int(exact_match),
                }
            )

    total = len(detail_rows)
    exact = sum(int(row["strict_exact_match"]) for row in detail_rows)
    no_decision = sum(int(row["no_decision"]) for row in detail_rows)
    summary: dict[str, object] = {
        "suite": suite,
        "languages": len(languages),
        "samples": total,
        "strict_exact_matches": exact,
        "strict_exact_accuracy": round(exact / total, 6),
        "no_decisions": no_decision,
        "no_decision_rate": round(no_decision / total, 6),
        "minimum_text_characters": min_text_chars,
    }

    if suite == "figure3":
        class_summaries: list[dict[str, object]] = []
        for resource_class in sorted({str(row["resource_class"]) for row in detail_rows}):
            selected = [row for row in detail_rows if str(row["resource_class"]) == resource_class]
            class_exact = sum(int(row["strict_exact_match"]) for row in selected)
            class_no_decision = sum(int(row["no_decision"]) for row in selected)
            class_summaries.append(
                {
                    "resource_class": int(resource_class),
                    "languages": len(selected) // 10,
                    "samples": len(selected),
                    "strict_exact_accuracy": round(class_exact / len(selected), 6),
                    "no_decision_rate": round(class_no_decision / len(selected), 6),
                }
            )
        summary["by_resource_class"] = class_summaries
    return detail_rows, summary


def build_glotlid_audit(args: argparse.Namespace) -> dict[str, object]:
    if fasttext is None:
        raise RuntimeError("fasttext is required for the GlotLID audit")
    model = fasttext.load_model(str(args.glotlid_model))
    all_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    suites = {
        "figure2": figure2_languages(args.templates, args.monolingual_dir),
        "figure3": figure3_languages(args.polywrite_taxonomy, args.monolingual_dir),
    }
    for suite, languages in suites.items():
        rows, summary = run_glotlid_suite(
            suite, languages, model, args.monolingual_dir, args.min_text_chars
        )
        all_rows.extend(rows)
        summaries.append(summary)

    write_csv(
        args.out_dir / "glotlid_reference_audit.csv",
        all_rows,
        [
            "suite",
            "language_code",
            "expected_code",
            "reference_code",
            "resource_class",
            "sample_index",
            "predicted_label",
            "confidence",
            "no_decision",
            "strict_exact_match",
        ],
    )
    return {
        "model": str(args.glotlid_model.relative_to(ROOT)),
        "strict_match_definition": "top-1 GlotLID base code equals expected base code",
        "no_decision_definition": (
            f"normalized sample shorter than {args.min_text_chars} characters or no label"
        ),
        "suites": summaries,
        "openreview_rebuttal_reported": {
            "note": (
                "Values posted on OpenReview on 2026-05-25; retained separately from "
                "the reconstruction above so any artifact drift remains visible."
            ),
            "figure2": {
                "languages": 201,
                "samples": 2010,
                "strict_exact_accuracy": 0.814,
                "no_decision_rate": 0.091,
            },
            "figure3": {
                "languages": 137,
                "samples": 1370,
                "strict_exact_accuracy": 0.865,
                "no_decision_rate": 0.089,
                "class0_strict_exact_accuracy": 0.900,
                "class0_no_decision_rate": 0.036,
                "class1_strict_exact_accuracy": 0.885,
                "class1_no_decision_rate": 0.072,
            },
        },
    }


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"translation_qe": build_qe_audit(args)}
    if not args.skip_glotlid:
        summary["glotlid"] = build_glotlid_audit(args)
    summary_path = args.out_dir / "rebuttal_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
