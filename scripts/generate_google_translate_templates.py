#!/usr/bin/env python3
"""Generate a Google Translate-backed prompt template file via googletrans."""

from __future__ import annotations

import argparse
import asyncio
import csv
import copy
import re
import time
from pathlib import Path
from typing import Any

import pycountry
import yaml
from googletrans import LANGUAGES, Translator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED_TEMPLATES = ROOT / "prompts" / "templates.yaml"
DEFAULT_OUT_TEMPLATES = ROOT / "prompts" / "templates-google-translate.yaml"
TRANSLATABLE_TASK_IDS = [
    "translation_to_en",
    "translation_from_en",
    "short_story",
    "teacher_conversation",
    "code_generation",
]
TRANSLATED_SUFFIX = "_translated"
PLACEHOLDER_RE = re.compile(r"(\{text\}|\{target_language_name\})")
SPECIAL_FLORES_TO_GOOGLETRANS: dict[str, list[str]] = {
    "als_Latn": ["sq"],
    "arb_Arab": ["ar"],
    "azj_Latn": ["az"],
    "gaz_Latn": ["om"],
    "khk_Cyrl": ["mn"],
    "kmr_Latn": ["ku"],
    "nob_Latn": ["no", "nb"],
    "pbt_Arab": ["ps"],
    "plt_Latn": ["mg"],
    "swh_Latn": ["sw"],
    "zho_Hans": ["zh-cn", "zh-CN", "zh"],
    "zho_Hant": ["zh-tw", "zh-TW", "zh"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-templates", type=Path, default=DEFAULT_SEED_TEMPLATES)
    parser.add_argument("--out-templates", type=Path, default=DEFAULT_OUT_TEMPLATES)
    parser.add_argument("--limit-languages", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--init-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument("--max-concurrency", type=int, default=2)
    return parser.parse_args()


def load_template_doc(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("templates YAML root must be a mapping.")
    templates = payload.get("templates")
    if not isinstance(templates, dict):
        raise ValueError("templates YAML must contain a 'templates' mapping.")
    return payload


def write_templates(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=120),
        encoding="utf-8",
    )


def build_base_output_doc(seed_doc: dict[str, Any]) -> dict[str, Any]:
    out_doc = copy.deepcopy(seed_doc)
    templates = out_doc["templates"]
    for key in list(templates.keys()):
        if key.endswith(TRANSLATED_SUFFIX):
            del templates[key]
    for task_id in TRANSLATABLE_TASK_IDS:
        templates[f"{task_id}{TRANSLATED_SUFFIX}"] = {}
    return out_doc


def collect_target_codes(seed_templates: dict[str, Any]) -> list[str]:
    codes: set[str] = set()
    for key, value in seed_templates.items():
        if key.endswith(TRANSLATED_SUFFIX) and isinstance(value, dict):
            codes.update(str(code).strip() for code in value if str(code).strip())
    if not codes:
        raise ValueError("Could not infer target language codes from seed templates.")
    return sorted(codes)


def split_template_segments(text: str) -> list[str]:
    return [part for part in PLACEHOLDER_RE.split(text) if part != ""]


def resolve_googletrans_language_code(flores_code: str) -> str | None:
    supported = {code.lower() for code in LANGUAGES}
    parts = flores_code.split("_", 1)
    iso3 = parts[0].strip().lower()
    script = parts[1].strip() if len(parts) > 1 else ""
    language = pycountry.languages.get(alpha_3=iso3)
    iso2 = getattr(language, "alpha_2", "") if language is not None else ""

    candidates: list[str] = []
    candidates.extend(SPECIAL_FLORES_TO_GOOGLETRANS.get(flores_code, []))
    candidates.append(iso3)
    if iso2:
        candidates.append(iso2)
    if script:
        script_lower = script.lower()
        if iso3:
            candidates.append(f"{iso3}-{script_lower}")
        if iso2:
            candidates.append(f"{iso2}-{script_lower}")

    seen: set[str] = set()
    for cand in candidates:
        key = cand.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        if key in supported:
            return key
    return None


async def translate_many_segments(
    *,
    translator: Translator,
    target_language_code: str,
    contents: list[str],
) -> list[str]:
    translated = await translator.translate(contents, src="en", dest=target_language_code)
    if not isinstance(translated, list):
        translated = [translated]
    return [str(item.text or "") for item in translated]


async def run_generation(args: argparse.Namespace) -> tuple[int, int, Path]:
    if not args.seed_templates.exists():
        raise FileNotFoundError(f"Missing seed templates file: {args.seed_templates}")

    seed_doc = load_template_doc(args.seed_templates)
    seed_templates = seed_doc["templates"]
    target_codes = collect_target_codes(seed_templates)
    if args.limit_languages > 0:
        target_codes = target_codes[: args.limit_languages]

    if args.out_templates.exists():
        out_doc = load_template_doc(args.out_templates)
    else:
        out_doc = build_base_output_doc(seed_doc)
        write_templates(args.out_templates, out_doc)
    out_templates = out_doc["templates"]

    for task_id in TRANSLATABLE_TASK_IDS:
        out_templates.setdefault(f"{task_id}{TRANSLATED_SUFFIX}", {})

    report_rows: list[dict[str, str]] = []
    updates = 0
    skips = 0
    timeout = None if args.timeout_seconds <= 0 else args.timeout_seconds

    async with Translator(timeout=timeout, http2=True, list_operation_max_concurrency=max(1, args.max_concurrency)) as translator:
        for flores_code in target_codes:
            google_code = resolve_googletrans_language_code(flores_code)
            if not google_code:
                report_rows.append({"flores_code": flores_code, "google_language_code": "", "status": "unsupported"})
                continue

            pending_tasks: list[str] = []
            pending_templates: list[str] = []
            for task_id in TRANSLATABLE_TASK_IDS:
                group = out_templates[f"{task_id}{TRANSLATED_SUFFIX}"]
                existing = group.get(flores_code)
                if not args.force and isinstance(existing, str) and existing.strip():
                    skips += 1
                    continue
                source_template = seed_templates.get(task_id)
                if not isinstance(source_template, str):
                    raise ValueError(f"Missing English template for task '{task_id}'")
                pending_tasks.append(task_id)
                pending_templates.append(source_template)

            if not pending_tasks:
                report_rows.append(
                    {"flores_code": flores_code, "google_language_code": google_code, "status": "skipped_existing"}
                )
                continue

            for task_id, source_template in zip(pending_tasks, pending_templates):
                parts = split_template_segments(source_template)
                translatable = [part for part in parts if part not in {"{text}", "{target_language_name}"} and part]
                translated_parts: list[str] = []
                if translatable:
                    translated_parts = await translate_many_segments(
                        translator=translator,
                        target_language_code=google_code,
                        contents=translatable,
                    )
                    if len(translated_parts) != len(translatable):
                        raise RuntimeError(
                            f"googletrans returned {len(translated_parts)} translations for {len(translatable)} segments at {flores_code}"
                        )
                translated_iter = iter(translated_parts)
                restored_parts: list[str] = []
                for part in parts:
                    if part in {"{text}", "{target_language_name}"}:
                        restored_parts.append(part)
                    elif part:
                        restored_parts.append(next(translated_iter))
                restored = "".join(restored_parts).strip()
                if "{text}" in source_template and "{text}" not in restored:
                    restored += "\n{text}"
                if "{target_language_name}" in source_template and "{target_language_name}" not in restored:
                    restored += "\n{target_language_name}"
                out_templates[f"{task_id}{TRANSLATED_SUFFIX}"][flores_code] = restored
                updates += 1
                if args.save_every > 0 and updates % args.save_every == 0:
                    write_templates(args.out_templates, out_doc)

            report_rows.append({"flores_code": flores_code, "google_language_code": google_code, "status": "translated"})
            if args.sleep_seconds > 0:
                await asyncio.sleep(args.sleep_seconds)

    write_templates(args.out_templates, out_doc)
    report_path = args.out_templates.with_suffix(".mapping.csv")
    with report_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["flores_code", "google_language_code", "status"])
        writer.writeheader()
        writer.writerows(report_rows)
    return updates, skips, report_path


def main() -> int:
    args = parse_args()
    if args.init_only:
        seed_doc = load_template_doc(args.seed_templates)
        out_doc = build_base_output_doc(seed_doc)
        write_templates(args.out_templates, out_doc)
        print(f"Initialized Google template file at {args.out_templates}")
        return 0

    if args.dry_run:
        seed_doc = load_template_doc(args.seed_templates)
        target_codes = collect_target_codes(seed_doc["templates"])
        if args.limit_languages > 0:
            target_codes = target_codes[: args.limit_languages]
        print(f"Dry run: would process {len(target_codes)} target languages into {args.out_templates}")
        return 0

    updates, skips, report_path = asyncio.run(run_generation(args))
    print(f"Wrote Google template file: {args.out_templates}")
    print(f"Updated entries: {updates}; skipped existing: {skips}")
    print(f"Mapping report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
