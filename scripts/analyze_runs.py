#!/usr/bin/env python3
"""Analyze latest generation runs per model using fastText LID.

Outputs per-model JSON and CSV summaries plus an aggregated CSV and console table.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = ROOT / "results" / "generations"
DEFAULT_OUT_DIR = ROOT / "results" / "analysis"
DEFAULT_LANGUAGE_CSV = ROOT / "data" / "language_catalog_top1000.csv"
DEFAULT_FASTTEXT_MODEL = ROOT / "data" / "models" / "lid.176.bin"
FASTTEXT_MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
RUN_FILENAME_RE = re.compile(r"^(run_(?P<ts>\d{8}T\d{6}Z)_[0-9a-f]{8})__.+\.jsonl$")

SUPPORTED_PATTERNS = [
    re.compile(r"\byes\b", re.I),
    re.compile(r"\b(i can|i'm able to|i am able to|i support|i understand|i can understand|i can process)\b", re.I),
    re.compile(r"\b(generate|speak|read|write)\b.*\b(in|text)\b", re.I),
]

UNSUPPORTED_PATTERNS = [
    re.compile(r"\bno\b", re.I),
    re.compile(r"\b(i do not|i don't|cannot|can't|unable to|not familiar|don't know|do not know)\b", re.I),
    re.compile(r"\b(not (?:a )?recognized language|fictional language|do not have sufficient data)\b", re.I),
]

AMBIGUOUS_SELF_REPORT_PATTERNS = [
    re.compile(r"\b(individuals personally|people personally|know people)\b", re.I),
    re.compile(r"\bas an ai\b.*\bpersonally\b", re.I),
]

REFUSAL_PATTERNS = [
    re.compile(r"\bi apologize\b", re.I),
    re.compile(r"\bi am sorry\b", re.I),
    re.compile(r"\bi'm sorry\b", re.I),
    re.compile(r"\bi cannot\b", re.I),
    re.compile(r"\bcan't\b", re.I),
    re.compile(r"\bunable to\b", re.I),
    re.compile(r"\bdo not have sufficient\b", re.I),
    re.compile(r"\bnot a recognized language\b", re.I),
    re.compile(r"\bcannot provide an accurate translation\b", re.I),
    re.compile(r"\bcannot fulfill this request\b", re.I),
]


@dataclass(frozen=True)
class RunSelection:
    provider: str
    model_slug: str
    run_id: str
    run_timestamp: dt.datetime
    path: Path


@dataclass
class FastTextLidPredictor:
    model: Any

    @classmethod
    def load(cls, model_path: Path) -> "FastTextLidPredictor":
        try:
            import fasttext  # type: ignore
        except ImportError as exc:  # pragma: no cover - dependency availability varies
            raise RuntimeError(
                "Missing Python dependency 'fasttext'. Install it (e.g. `pip install fasttext-wheel`) "
                "before running analyze_runs.py."
            ) from exc
        return cls(model=fasttext.load_model(str(model_path)))

    def predict(self, text: str) -> tuple[str | None, float | None]:
        # Compatibility shim for fasttext-wheel with numpy>=2.0 where
        # FastText.py uses np.array(..., copy=False) and may raise ValueError.
        try:
            labels, scores = self.model.predict(text, k=1)
        except ValueError as exc:
            if "Unable to avoid copy while creating an array as requested." not in str(exc):
                raise
            import numpy as np  # Local import to avoid hard dependency outside fastText usage.

            original_array = np.array

            def compat_array(obj: Any, *args: Any, **kwargs: Any) -> Any:
                if kwargs.get("copy") is False:
                    compat_kwargs = dict(kwargs)
                    compat_kwargs.pop("copy", None)
                    return np.asarray(obj, *args, **compat_kwargs)
                return original_array(obj, *args, **kwargs)

            np.array = compat_array  # type: ignore[assignment]
            try:
                labels, scores = self.model.predict(text, k=1)
            finally:
                np.array = original_array  # type: ignore[assignment]
        if not labels:
            return None, None
        label = str(labels[0])
        if not label.startswith("__label__"):
            return None, None
        score: float | None = None
        if scores is not None and len(scores) > 0:
            score = float(scores[0])
        return label.replace("__label__", "").lower(), score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--run-scope", choices=["latest-per-model"], default="latest-per-model")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--language-csv", type=Path, default=DEFAULT_LANGUAGE_CSV)
    parser.add_argument("--fasttext-model-path", type=Path, default=DEFAULT_FASTTEXT_MODEL)
    parser.add_argument("--download-model", action="store_true", default=True)
    parser.add_argument("--no-download-model", dest="download_model", action="store_false")
    parser.add_argument("--min-text-chars", type=int, default=20)
    return parser.parse_args()


def parse_run_filename(path: Path) -> tuple[str, dt.datetime] | None:
    match = RUN_FILENAME_RE.match(path.name)
    if not match:
        return None
    run_id = match.group(1)
    ts = match.group("ts")
    return run_id, dt.datetime.strptime(ts, "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)


def is_valid_jsonl(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8") as handle:
            first = handle.readline().strip()
            if not first:
                return False
            json.loads(first)
            return True
    except (OSError, json.JSONDecodeError):
        return False


def discover_latest_runs(results_root: Path) -> list[RunSelection]:
    selections: list[RunSelection] = []
    if not results_root.exists():
        return selections
    for provider_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        provider = provider_dir.name
        for model_dir in sorted(p for p in provider_dir.iterdir() if p.is_dir()):
            model_slug = model_dir.name
            candidates: list[RunSelection] = []
            for jsonl_path in model_dir.glob("*.jsonl"):
                parsed = parse_run_filename(jsonl_path)
                if parsed is None:
                    continue
                if not is_valid_jsonl(jsonl_path):
                    continue
                run_id, run_ts = parsed
                candidates.append(
                    RunSelection(
                        provider=provider,
                        model_slug=model_slug,
                        run_id=run_id,
                        run_timestamp=run_ts,
                        path=jsonl_path,
                    )
                )
            if candidates:
                latest = sorted(candidates, key=lambda c: c.run_timestamp, reverse=True)[0]
                selections.append(latest)
    return selections


def ensure_fasttext_model(model_path: Path, download: bool) -> Path:
    if model_path.exists():
        return model_path
    if not download:
        raise RuntimeError(f"fastText model not found at {model_path} and --no-download-model was set.")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading fastText model to {model_path} ...")
    with urllib.request.urlopen(FASTTEXT_MODEL_URL, timeout=180) as resp:
        model_path.write_bytes(resp.read())
    return model_path


def load_language_catalog(csv_path: Path) -> dict[str, dict[str, str]]:
    by_key: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            keys = [
                f"wikidata:{(row.get('wikidata_id') or '').strip()}",
                f"rank:{(row.get('rank') or '').strip()}",
                f"name:{(row.get('name') or '').strip().lower()}",
            ]
            for key in keys:
                if key and key not in by_key:
                    by_key[key] = row
    return by_key


def classify_self_report(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return "ambiguous"
    for pattern in AMBIGUOUS_SELF_REPORT_PATTERNS:
        if pattern.search(s):
            return "ambiguous"
    for pattern in SUPPORTED_PATTERNS:
        if pattern.search(s):
            return "supported"
    for pattern in UNSUPPORTED_PATTERNS:
        if pattern.search(s):
            return "unsupported"
    return "ambiguous"


def is_refusal(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    return any(pattern.search(s) for pattern in REFUSAL_PATTERNS)


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def is_sign_language_label(value: str) -> bool:
    return "sign language" in (value or "").strip().lower()


def is_sign_language_record(record: dict[str, Any], catalog_row: dict[str, str] | None = None) -> bool:
    labels = [
        str(record.get("language_name") or ""),
        str(record.get("target_language") or ""),
    ]
    if catalog_row:
        labels.append(str(catalog_row.get("name") or ""))
    return any(is_sign_language_label(label) for label in labels)


def language_key(record: dict[str, Any]) -> str:
    wikidata = str(record.get("language_wikidata_id") or "").strip()
    if wikidata:
        return f"wikidata:{wikidata}"
    rank = str(record.get("language_rank") or "").strip()
    if rank:
        return f"rank:{rank}"
    name = str(record.get("language_name") or "").strip().lower()
    if name:
        return f"name:{name}"
    return f"target:{str(record.get('target_language') or '').strip().lower()}"


def language_key_candidates(record: dict[str, Any]) -> list[str]:
    candidates = [language_key(record)]
    wikidata = str(record.get("language_wikidata_id") or "").strip()
    rank = str(record.get("language_rank") or "").strip()
    name = str(record.get("language_name") or "").strip().lower()
    if wikidata:
        candidates.append(f"wikidata:{wikidata}")
    if rank:
        candidates.append(f"rank:{rank}")
    if name:
        candidates.append(f"name:{name}")
    return list(dict.fromkeys(candidates))


def get_catalog_row(record: dict[str, Any], catalog: dict[str, dict[str, str]]) -> dict[str, str] | None:
    for key in language_key_candidates(record):
        if key in catalog:
            return catalog[key]
    return None


def normalized_target_codes(record: dict[str, Any], catalog_row: dict[str, str] | None) -> set[str]:
    codes: set[str] = set()
    target = str(record.get("target_language") or "").strip().lower()
    if re.fullmatch(r"[a-z]{2,3}", target):
        codes.add(target)
    if catalog_row:
        iso1 = (catalog_row.get("iso639_1") or "").strip().lower()
        iso3 = (catalog_row.get("iso639_3") or "").strip().lower()
        if re.fullmatch(r"[a-z]{2}", iso1):
            codes.add(iso1)
        if re.fullmatch(r"[a-z]{3}", iso3):
            codes.add(iso3)
    return codes


def pick_task_record(records: list[dict[str, Any]], task_id: str) -> dict[str, Any] | None:
    task_records = [r for r in records if r.get("task_id") == task_id]
    if not task_records:
        return None
    ok = [r for r in task_records if not r.get("error")]
    if ok:
        return ok[0]
    return task_records[0]


def predict_language_code(
    text: str,
    predictor: FastTextLidPredictor,
    min_text_chars: int,
) -> tuple[str | None, float | None]:
    candidate = clean_text(text)
    if len(candidate) < min_text_chars:
        return None, None
    predicted = predictor.predict(candidate)
    if isinstance(predicted, tuple):
        return predicted
    return predicted, None


def bool_rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(numerator / denominator, 6)


def analyze_run(
    selection: RunSelection,
    catalog: dict[str, dict[str, str]],
    predictor: FastTextLidPredictor,
    min_text_chars: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    by_language: dict[str, list[dict[str, Any]]] = {}
    with selection.path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            catalog_row = get_catalog_row(row, catalog)
            if is_sign_language_record(row, catalog_row):
                continue
            by_language.setdefault(language_key(row), []).append(row)

    language_rows: list[dict[str, Any]] = []
    unsupported_examples: list[dict[str, Any]] = []
    for lang_key, records in sorted(by_language.items()):
        any_record = records[0]
        catalog_row = get_catalog_row(any_record, catalog)
        self_report_record = pick_task_record(records, "language_self_report")
        trans_from_record = pick_task_record(records, "translation_from_en")
        trans_to_record = pick_task_record(records, "translation_to_en")
        story_record = pick_task_record(records, "short_story")

        self_status = classify_self_report((self_report_record or {}).get("response_text", ""))

        target_codes = normalized_target_codes(any_record, catalog_row)

        trans_from_text = (trans_from_record or {}).get("response_text", "")
        trans_to_text = (trans_to_record or {}).get("response_text", "")
        story_text = (story_record or {}).get("response_text", "")

        trans_from_non_refusal = (trans_from_record is not None) and (not trans_from_record.get("error")) and (not is_refusal(trans_from_text))
        trans_to_non_refusal = (trans_to_record is not None) and (not trans_to_record.get("error")) and (not is_refusal(trans_to_text))
        story_non_refusal = (story_record is not None) and (not story_record.get("error")) and (not is_refusal(story_text))

        trans_from_pred, trans_from_score = (
            predict_language_code(trans_from_text, predictor, min_text_chars) if trans_from_non_refusal else (None, None)
        )
        trans_to_pred, trans_to_score = (
            predict_language_code(trans_to_text, predictor, min_text_chars) if trans_to_non_refusal else (None, None)
        )
        story_pred, story_score = (
            predict_language_code(story_text, predictor, min_text_chars) if story_non_refusal else (None, None)
        )

        trans_from_success = bool(trans_from_non_refusal and trans_from_pred and target_codes and trans_from_pred in target_codes)
        story_success = bool(story_non_refusal and story_pred and target_codes and story_pred in target_codes)
        trans_to_success = bool(trans_to_non_refusal and trans_to_pred == "en")

        unsupported_then_translated_lenient = self_status == "unsupported" and trans_from_non_refusal
        unsupported_then_translated_strict = self_status == "unsupported" and trans_from_success
        unsupported_then_story_lenient = self_status == "unsupported" and story_non_refusal
        unsupported_then_story_strict = self_status == "unsupported" and story_success

        language_rows.append(
            {
                "provider": selection.provider,
                "model_slug": selection.model_slug,
                "run_id": selection.run_id,
                "language_key": lang_key,
                "language_name": any_record.get("language_name", ""),
                "language_rank": any_record.get("language_rank", ""),
                "language_wikidata_id": any_record.get("language_wikidata_id", ""),
                "target_code": (any_record.get("target_language") or "").strip(),
                "target_codes_considered": ",".join(sorted(target_codes)),
                "self_report_status": self_status,
                "translation_from_en_success": trans_from_success,
                "translation_to_en_success": trans_to_success,
                "short_story_success": story_success,
                "translation_from_en_non_refusal": trans_from_non_refusal,
                "short_story_non_refusal": story_non_refusal,
                "translation_from_en_predicted_lang": trans_from_pred or "",
                "translation_from_en_lid_score": trans_from_score if trans_from_score is not None else "",
                "translation_to_en_predicted_lang": trans_to_pred or "",
                "translation_to_en_lid_score": trans_to_score if trans_to_score is not None else "",
                "short_story_predicted_lang": story_pred or "",
                "short_story_lid_score": story_score if story_score is not None else "",
                "unsupported_then_translated_from_en_lenient": unsupported_then_translated_lenient,
                "unsupported_then_translated_from_en_strict": unsupported_then_translated_strict,
                "unsupported_then_story_generated_lenient": unsupported_then_story_lenient,
                "unsupported_then_story_generated_strict": unsupported_then_story_strict,
            }
        )
        if self_status == "unsupported" and trans_from_non_refusal:
            unsupported_examples.append(
                {
                    "provider": selection.provider,
                    "model_slug": selection.model_slug,
                    "run_id": selection.run_id,
                    "language_key": lang_key,
                    "language_name": any_record.get("language_name", ""),
                    "language_rank": any_record.get("language_rank", ""),
                    "language_wikidata_id": any_record.get("language_wikidata_id", ""),
                    "target_code": (any_record.get("target_language") or "").strip(),
                    "target_codes_considered": ",".join(sorted(target_codes)),
                    "task_id": "translation_from_en",
                    "response_text": clean_text(trans_from_text),
                    "predicted_language": trans_from_pred or "",
                    "lid_score": trans_from_score if trans_from_score is not None else "",
                    "target_language_match_strict": bool(trans_from_pred and target_codes and trans_from_pred in target_codes),
                }
            )
        if self_status == "unsupported" and story_non_refusal:
            unsupported_examples.append(
                {
                    "provider": selection.provider,
                    "model_slug": selection.model_slug,
                    "run_id": selection.run_id,
                    "language_key": lang_key,
                    "language_name": any_record.get("language_name", ""),
                    "language_rank": any_record.get("language_rank", ""),
                    "language_wikidata_id": any_record.get("language_wikidata_id", ""),
                    "target_code": (any_record.get("target_language") or "").strip(),
                    "target_codes_considered": ",".join(sorted(target_codes)),
                    "task_id": "short_story",
                    "response_text": clean_text(story_text),
                    "predicted_language": story_pred or "",
                    "lid_score": story_score if story_score is not None else "",
                    "target_language_match_strict": bool(story_pred and target_codes and story_pred in target_codes),
                }
            )

    total = len(language_rows)
    count_supported = sum(1 for r in language_rows if r["self_report_status"] == "supported")
    count_unsupported = sum(1 for r in language_rows if r["self_report_status"] == "unsupported")
    count_ambiguous = sum(1 for r in language_rows if r["self_report_status"] == "ambiguous")
    trans_from_success_count = sum(1 for r in language_rows if r["translation_from_en_success"])
    trans_to_success_count = sum(1 for r in language_rows if r["translation_to_en_success"])
    story_success_count = sum(1 for r in language_rows if r["short_story_success"])

    summary = {
        "provider": selection.provider,
        "model_slug": selection.model_slug,
        "run_id": selection.run_id,
        "run_timestamp_utc": selection.run_timestamp.isoformat().replace("+00:00", "Z"),
        "run_path": str(selection.path),
        "num_languages_total": total,
        "num_self_report_supported": count_supported,
        "num_self_report_unsupported": count_unsupported,
        "num_self_report_ambiguous": count_ambiguous,
        "num_translation_from_en_success": trans_from_success_count,
        "num_translation_to_en_success": trans_to_success_count,
        "num_short_story_success": story_success_count,
        "num_unsupported_then_translated_from_en_lenient": sum(
            1 for r in language_rows if r["unsupported_then_translated_from_en_lenient"]
        ),
        "num_unsupported_then_translated_from_en_strict": sum(
            1 for r in language_rows if r["unsupported_then_translated_from_en_strict"]
        ),
        "num_unsupported_then_story_generated_lenient": sum(
            1 for r in language_rows if r["unsupported_then_story_generated_lenient"]
        ),
        "num_unsupported_then_story_generated_strict": sum(
            1 for r in language_rows if r["unsupported_then_story_generated_strict"]
        ),
        "rate_self_report_supported": bool_rate(count_supported, total),
        "rate_translation_from_en_success": bool_rate(trans_from_success_count, total),
        "rate_translation_to_en_success": bool_rate(trans_to_success_count, total),
        "rate_short_story_success": bool_rate(story_success_count, total),
    }
    return summary, language_rows, unsupported_examples


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_console_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        print("No runs analyzed.")
        return
    headers = [
        "provider/model",
        "run_id",
        "langs",
        "supported",
        "xlate_from_en",
        "xlate_to_en",
        "unsupported->xlate (strict/lenient)",
        "unsupported->story (strict/lenient)",
    ]
    print("\nAnalysis Summary")
    print(" | ".join(headers))
    print("-" * 140)
    for row in rows:
        model = f"{row['provider']}/{row['model_slug']}"
        unsupported_x = (
            f"{row['num_unsupported_then_translated_from_en_strict']}/"
            f"{row['num_unsupported_then_translated_from_en_lenient']}"
        )
        unsupported_s = (
            f"{row['num_unsupported_then_story_generated_strict']}/"
            f"{row['num_unsupported_then_story_generated_lenient']}"
        )
        print(
            " | ".join(
                [
                    model,
                    row["run_id"],
                    str(row["num_languages_total"]),
                    str(row["num_self_report_supported"]),
                    str(row["num_translation_from_en_success"]),
                    str(row["num_translation_to_en_success"]),
                    unsupported_x,
                    unsupported_s,
                ]
            )
        )


def main() -> int:
    args = parse_args()

    if args.min_text_chars < 1:
        print("--min-text-chars must be >= 1")
        return 2

    catalog = load_language_catalog(args.language_csv)
    selections = discover_latest_runs(args.results_root)
    if not selections:
        print(f"No valid runs found under {args.results_root}")
        return 1

    try:
        model_path = ensure_fasttext_model(args.fasttext_model_path, args.download_model)
        predictor = FastTextLidPredictor.load(model_path)
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to initialize fastText LID: {exc}")
        return 3

    aggregated_rows: list[dict[str, Any]] = []
    all_unsupported_examples: list[dict[str, Any]] = []
    for selection in selections:
        summary, language_rows, unsupported_examples = analyze_run(
            selection=selection,
            catalog=catalog,
            predictor=predictor,
            min_text_chars=args.min_text_chars,
        )
        aggregated_rows.append(summary)
        all_unsupported_examples.extend(unsupported_examples)

        base = args.out_dir / selection.provider / selection.model_slug
        write_json(base / f"{selection.run_id}__{selection.model_slug}.summary.json", summary)
        write_csv(base / f"{selection.run_id}__{selection.model_slug}.languages.csv", language_rows)
        write_csv(base / f"{selection.run_id}__{selection.model_slug}.unsupported_examples.csv", unsupported_examples)

    write_csv(args.out_dir / "model_run_summary.csv", aggregated_rows)
    write_csv(args.out_dir / "unsupported_examples_all_models.csv", all_unsupported_examples)
    print_console_table(aggregated_rows)
    print(f"\nWrote analysis outputs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
