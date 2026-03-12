#!/usr/bin/env python3
"""Check translated-template code alignment against clean-sample language coverage."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml

try:
    from scripts.template_catalog import build_language_code_maps, resolve_flores_code_for_language
except ImportError:  # pragma: no cover
    from template_catalog import build_language_code_maps, resolve_flores_code_for_language  # type: ignore

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--templates-path",
        type=Path,
        default=ROOT / "prompts" / "templates.yaml",
        help="Templates YAML path.",
    )
    parser.add_argument(
        "--coverage-csv",
        type=Path,
        default=ROOT / "data" / "clean_samples" / "final_language_coverage.csv",
        help="Clean-sample coverage CSV path.",
    )
    parser.add_argument(
        "--show-unmapped",
        type=int,
        default=30,
        help="Show top N unmapped languages.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.templates_path.exists():
        print(f"Missing templates file: {args.templates_path}")
        return 1
    if not args.coverage_csv.exists():
        print(f"Missing coverage CSV: {args.coverage_csv}")
        return 1

    template_doc = yaml.safe_load(args.templates_path.read_text(encoding="utf-8")) or {}
    templates = template_doc.get("templates") or {}
    translated = templates.get("translation_to_en_translated") or {}
    if not isinstance(translated, dict):
        print("Invalid templates: translation_to_en_translated must be a mapping.")
        return 2

    flores_codes = set(translated.keys())
    iso3_to_code, iso1_to_code = build_language_code_maps(flores_codes)

    rows = list(csv.DictReader(args.coverage_csv.open(encoding="utf-8")))
    mapped = 0
    unmapped: list[dict[str, str]] = []
    for row in rows:
        code = resolve_flores_code_for_language(row, iso3_to_code, iso1_to_code)
        if code and code in flores_codes:
            mapped += 1
        else:
            unmapped.append(row)

    total = len(rows)
    print(f"Coverage rows: {total}")
    print(f"Mapped to translated templates: {mapped}")
    print(f"Unmapped: {total - mapped}")
    pct = (100.0 * mapped / total) if total else 0.0
    print(f"Mapped rate: {pct:.2f}%")

    if args.show_unmapped > 0 and unmapped:
        print(f"\nTop {min(args.show_unmapped, len(unmapped))} unmapped rows:")
        for row in unmapped[: args.show_unmapped]:
            rank = (row.get("rank") or "").strip()
            language_id = (row.get("language_id") or "").strip()
            name = (row.get("name") or "").strip()
            print(f"- rank={rank} language_id={language_id} name={name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
