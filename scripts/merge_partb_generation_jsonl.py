#!/usr/bin/env python3
"""Merge Part B generation JSONL files into a single best-of JSONL."""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path.")
    parser.add_argument("inputs", nargs="+", type=Path, help="Input JSONL files in precedence order.")
    return parser.parse_args()


def record_key(row: dict[str, Any]) -> tuple[str, str]:
    task_id = str(row.get("task_id") or "")
    item_id = str(row.get("item_id") or "")
    if not task_id or not item_id:
        raise ValueError(f"Missing task_id/item_id in row: {row}")
    return task_id, item_id


def is_success(row: dict[str, Any]) -> bool:
    return not str(row.get("error") or "").strip()


def should_replace(current: dict[str, Any], candidate: dict[str, Any]) -> bool:
    current_success = is_success(current)
    candidate_success = is_success(candidate)
    if candidate_success and not current_success:
        return True
    if candidate_success == current_success:
        return True
    return False


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected object row, got {type(row).__name__}")
            rows.append(row)
    return rows


def main() -> int:
    args = parse_args()

    merged: "OrderedDict[tuple[str, str], dict[str, Any]]" = OrderedDict()
    for path in args.inputs:
        rows = load_jsonl(path)
        for row in rows:
            key = record_key(row)
            current = merged.get(key)
            if current is None or should_replace(current, row):
                merged[key] = row

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in merged.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(merged)} merged rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
