#!/usr/bin/env python3
"""Generate a top-N language catalog CSV ranked by estimated speaker count.

Data source:
- Wikidata SPARQL endpoint for language name, writing system, and speaker counts.

Tier assignment:
- Uses transparent speaker-count heuristics as a proxy for internet resource
  availability. Thresholds are configurable in `estimate_resource_tier`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"


def fetch_json(url: str, params: dict[str, str], headers: dict[str, str]) -> dict[str, Any]:
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(f"{url}?{query}", headers=headers, method="GET")
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_language_rows() -> list[dict[str, Any]]:
    sparql = """
    SELECT ?language ?languageLabel ?iso639_1 ?iso639_3 ?speakers ?scriptLabel WHERE {
      ?language wdt:P31/wdt:P279* wd:Q20162172 .
      ?language wdt:P1098 ?speakers .
      FILTER(isNumeric(?speakers))
      FILTER NOT EXISTS { ?language wdt:P31 wd:Q25295 . }  # Exclude language families.
      OPTIONAL { ?language wdt:P218 ?iso639_1 . }
      OPTIONAL { ?language wdt:P220 ?iso639_3 . }
      OPTIONAL {
        ?language wdt:P282 ?script .
        ?script rdfs:label ?scriptLabel .
        FILTER (lang(?scriptLabel) = "en")
      }
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
    }
    """
    payload = fetch_json(
        WIKIDATA_SPARQL_URL,
        params={"format": "json", "query": sparql},
        headers={"Accept": "application/sparql-results+json", "User-Agent": "llm-language-probe/0.1"},
    )
    return payload["results"]["bindings"]


def estimate_resource_tier(speakers: int) -> str:
    """Speaker-based proxy for internet-resource availability."""
    if speakers >= 100_000_000:
        return "high_resource"
    if speakers >= 20_000_000:
        return "medium_resource"
    if speakers >= 1_000_000:
        return "low_resource"
    return "very_low_resource"


def language_id_from_uri(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def parse_int(value: str) -> int:
    # SPARQL numeric literals can be integers or decimals.
    try:
        return int(float(value))
    except ValueError:
        return 0


def is_sign_language_name(name: str) -> bool:
    normalized = name.strip().lower()
    return "sign language" in normalized


def build_catalog(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    aggregated: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "name": "",
            "iso639_1": "",
            "iso639_3": "",
            "estimated_speakers": 0,
            "scripts": set(),
        }
    )

    for row in rows:
        language_uri = row["language"]["value"]
        lang_id = language_id_from_uri(language_uri)
        name = row.get("languageLabel", {}).get("value", "").strip()
        if is_sign_language_name(name):
            continue
        iso639_1 = row.get("iso639_1", {}).get("value", "").strip()
        iso639_3 = row.get("iso639_3", {}).get("value", "").strip()
        speakers = parse_int(row["speakers"]["value"])
        script = row.get("scriptLabel", {}).get("value", "").strip()

        current = aggregated[lang_id]
        if not current["name"] and name:
            current["name"] = name
        if not current["iso639_1"] and iso639_1:
            current["iso639_1"] = iso639_1
        if not current["iso639_3"] and iso639_3:
            current["iso639_3"] = iso639_3
        if speakers > current["estimated_speakers"]:
            current["estimated_speakers"] = speakers
        if script:
            current["scripts"].add(script)

    ranked = sorted(
        aggregated.items(),
        key=lambda kv: kv[1]["estimated_speakers"],
        reverse=True,
    )

    catalog: list[dict[str, Any]] = []
    for rank, (lang_id, item) in enumerate(ranked[:limit], start=1):
        scripts = sorted(item["scripts"])
        script = "; ".join(scripts) if scripts else "Unknown"
        speakers = int(item["estimated_speakers"])
        catalog.append(
            {
                "rank": rank,
                "wikidata_id": lang_id,
                "name": item["name"] or lang_id,
                "script": script,
                "tier": estimate_resource_tier(speakers),
                "estimated_speakers": speakers,
                "iso639_1": item["iso639_1"],
                "iso639_3": item["iso639_3"],
            }
        )
    return catalog


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "rank",
                "name",
                "script",
                "tier",
                "estimated_speakers",
                "iso639_1",
                "iso639_3",
                "wikidata_id",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Number of top languages to include (default: 1000).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/language_catalog_top1000.csv"),
        help="Output CSV path (default: data/language_catalog_top1000.csv).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit <= 0:
        print("--limit must be > 0", file=sys.stderr)
        return 2

    rows = fetch_language_rows()
    catalog = build_catalog(rows, limit=args.limit)
    write_csv(catalog, args.output)

    print(f"Wrote {len(catalog)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
