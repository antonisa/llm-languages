#!/usr/bin/env python3
"""Build clean code-generation prompt samples from mHumanEval."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

try:
    from scripts.template_catalog import build_language_code_maps, resolve_flores_code_for_language
except ImportError:  # pragma: no cover
    from template_catalog import build_language_code_maps, resolve_flores_code_for_language  # type: ignore

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=ROOT / "data" / "mhumaneval-benchmark",
        help="Path to cloned mhumaneval-benchmark repo.",
    )
    parser.add_argument(
        "--coverage-csv",
        type=Path,
        default=ROOT / "data" / "clean_samples" / "final_language_coverage.csv",
        help="Coverage CSV to augment with code fields.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "clean_samples" / "code",
        help="Output directory for sampled code prompt files.",
    )
    parser.add_argument("--sample-size", type=int, default=5, help="Prompts per language.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    return parser.parse_args()


def normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def collect_python_prompts(benchmark_root: Path) -> dict[str, list[str]]:
    nl_root = benchmark_root / "mHumanEval-{NL}"
    if not nl_root.exists():
        raise FileNotFoundError(f"Missing natural-language benchmark dir: {nl_root}")

    prompts_by_flores: dict[str, list[str]] = {}
    for lang_dir in sorted(p for p in nl_root.iterdir() if p.is_dir()):
        flores_code = lang_dir.name.strip()
        python_csv = list(lang_dir.glob("mHumanEval-*-python.csv"))
        python_json = list(lang_dir.glob("mHumanEval-*-python.json"))

        prompts: list[str] = []
        seen: set[str] = set()

        for path in sorted(python_csv):
            with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    if (row.get("pl") or "").strip().lower() != "python":
                        continue
                    prompt = normalize_prompt(row.get("prompt") or "")
                    if prompt and prompt not in seen:
                        seen.add(prompt)
                        prompts.append(prompt)

        for path in sorted(python_json):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                rows = payload.values()
            else:
                rows = payload
            for row in rows:
                if not isinstance(row, dict):
                    continue
                if (row.get("pl") or "").strip().lower() != "python":
                    continue
                prompt = normalize_prompt(row.get("prompt") or "")
                if prompt and prompt not in seen:
                    seen.add(prompt)
                    prompts.append(prompt)

        if prompts:
            prompts_by_flores[flores_code] = prompts

    return prompts_by_flores


def pick_coverage_row_by_flores(
    coverage_rows: list[dict[str, str]], benchmark_flores_codes: set[str]
) -> dict[str, dict[str, str]]:
    iso3_to_code, iso1_to_code = build_language_code_maps(benchmark_flores_codes)
    mapping: dict[str, dict[str, str]] = {}

    for row in coverage_rows:
        code = resolve_flores_code_for_language(row, iso3_to_code, iso1_to_code)
        if not code:
            continue
        rank_raw = (row.get("rank") or "").strip()
        rank = int(rank_raw) if rank_raw.isdigit() else 10**9
        existing = mapping.get(code)
        if existing is None:
            mapping[code] = row
            continue
        existing_rank_raw = (existing.get("rank") or "").strip()
        existing_rank = int(existing_rank_raw) if existing_rank_raw.isdigit() else 10**9
        if rank < existing_rank:
            mapping[code] = row

    return mapping


def main() -> int:
    args = parse_args()
    if args.sample_size < 1:
        raise ValueError("--sample-size must be >= 1")

    coverage_csv = args.coverage_csv
    if not coverage_csv.exists():
        raise FileNotFoundError(f"Missing coverage csv: {coverage_csv}")

    prompts_by_flores = collect_python_prompts(args.benchmark_root)
    print(f"Detected {len(prompts_by_flores)} mHumanEval languages with Python prompts.")

    with coverage_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    for col in ("has_code", "code_file", "code_count"):
        if col not in fieldnames:
            fieldnames.append(col)

    flores_to_row = pick_coverage_row_by_flores(rows, set(prompts_by_flores.keys()))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for file in args.output_dir.glob("*.txt"):
        if file.is_file():
            file.unlink()

    rng = random.Random(args.seed)
    language_to_samples: dict[str, list[str]] = {}
    for flores, prompts in sorted(prompts_by_flores.items()):
        row = flores_to_row.get(flores)
        if row is None:
            continue
        language_id = (row.get("language_id") or "").strip().lower()
        if not language_id:
            continue
        unique_prompts = list(dict.fromkeys(prompts))
        if not unique_prompts:
            continue
        k = min(args.sample_size, len(unique_prompts))
        sampled = rng.sample(unique_prompts, k=k)
        language_to_samples[language_id] = sampled

    for language_id, samples in sorted(language_to_samples.items()):
        out_path = args.output_dir / f"{language_id}.txt"
        out_path.write_text("\n".join(samples) + "\n", encoding="utf-8")

    for row in rows:
        language_id = (row.get("language_id") or "").strip().lower()
        samples = language_to_samples.get(language_id)
        if samples:
            row["has_code"] = "1"
            row["code_file"] = f"data/clean_samples/code/{language_id}.txt"
            row["code_count"] = str(len(samples))
        else:
            row["has_code"] = "0"
            row["code_file"] = ""
            row["code_count"] = "0"

    with coverage_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote code samples for {len(language_to_samples)} coverage languages.")
    print(f"Updated coverage CSV: {coverage_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
