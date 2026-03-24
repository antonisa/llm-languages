#!/usr/bin/env python3
"""Utilities for prompt template loading and translated-template selection."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import pycountry
import yaml

TRANSLATABLE_TASK_IDS = {
    "translation_to_en",
    "translation_from_en",
    "short_story",
    "teacher_conversation",
    "code_generation",
}
TRANSLATED_SUFFIX = "_translated"

# Explicit overrides for macro/legacy ids seen in clean sample coverage files.
# Keys are normalized to lowercase.
LANGUAGE_ID_TO_FLORES_OVERRIDES: dict[str, str] = {
    "cmn": "zho_Hans",  # Standard Chinese -> Simplified Chinese
    "ara": "arb_Arab",  # Arabic (macro) -> Modern Standard Arabic
    "aze": "azj_Latn",  # Azerbaijani (macro) -> North Azerbaijani
    "ful": "fuv_Latn",  # Fula (macro) -> Nigerian Fulfulde
    "kau": "knc_Latn",  # Kanuri (macro) -> Central Kanuri (Latin)
    "kur": "kmr_Latn",  # Kurdish (macro) -> Northern Kurdish
    "mlg": "plt_Latn",  # Malagasy (macro) -> Plateau Malagasy
    "mon": "khk_Cyrl",  # Mongolian (macro) -> Halh Mongolian
    "nor": "nob_Latn",  # Norwegian (macro) -> Norwegian Bokmal
    "orm": "gaz_Latn",  # Oromo (macro) -> West Central Oromo
    "pus": "pbt_Arab",  # Pashto (macro) -> Southern Pashto
    "sqi": "als_Latn",  # Albanian macro -> Tosk Albanian
    "swa": "swh_Latn",  # Swahili macro -> Swahili
}


def load_templates_document(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("templates YAML must be a mapping at root.")
    templates = payload.get("templates")
    if not isinstance(templates, dict):
        raise ValueError("templates YAML must include a 'templates' mapping.")
    return payload


def split_template_groups(templates_payload: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    english_templates: dict[str, str] = {}
    translated_templates: dict[str, dict[str, str]] = {}
    for key, value in templates_payload.items():
        if key.endswith(TRANSLATED_SUFFIX):
            if value is None:
                translated_templates[key] = {}
                continue
            if not isinstance(value, dict):
                raise ValueError(f"Translated template group '{key}' must be a mapping.")
            normalized_group: dict[str, str] = {}
            for code, text in value.items():
                if not isinstance(code, str) or not isinstance(text, str):
                    raise ValueError(f"Translated template group '{key}' must map string code -> string template.")
                normalized_group[code] = text.strip()
            translated_templates[key] = normalized_group
            continue
        if not isinstance(value, str):
            raise ValueError(f"English template '{key}' must be a string.")
        english_templates[key] = value.strip()
    return english_templates, translated_templates


def build_language_code_maps(flores_codes: set[str]) -> tuple[dict[str, str], dict[str, str]]:
    iso3_candidates: dict[str, list[str]] = defaultdict(list)
    iso1_candidates: dict[str, list[str]] = defaultdict(list)

    for code in sorted(flores_codes):
        iso3 = code.split("_", 1)[0].lower().strip()
        if not iso3:
            continue
        iso3_candidates[iso3].append(code)
        language = pycountry.languages.get(alpha_3=iso3)
        iso1 = getattr(language, "alpha_2", "") if language is not None else ""
        if iso1:
            iso1_candidates[iso1.lower()].append(code)

    iso3_to_code = {iso3: _pick_preferred_flores_code(codes) for iso3, codes in iso3_candidates.items()}
    iso1_to_code = {
        iso1: codes[0]
        for iso1, codes in iso1_candidates.items()
        if len(set(codes)) == 1
    }
    return iso3_to_code, iso1_to_code


def resolve_flores_code_for_language(
    lang_row: dict[str, str],
    iso3_to_code: dict[str, str],
    iso1_to_code: dict[str, str],
) -> str | None:
    explicit = (lang_row.get("flores_code") or "").strip()
    if explicit:
        return explicit

    language_id = (lang_row.get("language_id") or "").strip().lower()
    if language_id in LANGUAGE_ID_TO_FLORES_OVERRIDES:
        return LANGUAGE_ID_TO_FLORES_OVERRIDES[language_id]

    iso3 = (lang_row.get("iso639_3") or language_id).strip().lower()
    if iso3 and iso3 in iso3_to_code:
        return iso3_to_code[iso3]
    iso1 = (lang_row.get("iso639_1") or "").strip().lower()
    if iso1 and iso1 in iso1_to_code:
        return iso1_to_code[iso1]
    return None


def select_template_for_language(
    *,
    task_id: str,
    english_templates: dict[str, str],
    translated_templates: dict[str, dict[str, str]],
    lang_row: dict[str, str],
    iso3_to_code: dict[str, str],
    iso1_to_code: dict[str, str],
) -> str:
    if task_id not in TRANSLATABLE_TASK_IDS:
        return english_templates[task_id]

    group_key = f"{task_id}{TRANSLATED_SUFFIX}"
    group = translated_templates.get(group_key) or {}
    flores_code = resolve_flores_code_for_language(
        lang_row=lang_row,
        iso3_to_code=iso3_to_code,
        iso1_to_code=iso1_to_code,
    )
    if flores_code and flores_code in group:
        return group[flores_code]
    return english_templates[task_id]


def _pick_preferred_flores_code(codes: list[str]) -> str:
    unique_codes = sorted(set(codes))
    for code in unique_codes:
        if code.endswith("_Latn"):
            return code
    return unique_codes[0]
