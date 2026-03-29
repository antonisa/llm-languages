#!/usr/bin/env python3
"""Download finished OpenAI batch outputs and materialize standard generation JSONL files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

try:
    from scripts.s06_run_supported_language_probe import load_dotenv
except ImportError:  # pragma: no cover
    from s06_run_supported_language_probe import load_dotenv  # type: ignore


ROOT = Path(__file__).resolve().parents[1]
OPENAI_FILES_URL = "https://api.openai.com/v1/files"


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug.strip("._-") or "unknown"


def short_custom_id(*parts: str, limit: int = 64) -> str:
    raw = "__".join(slugify(part) for part in parts if part)
    if len(raw) <= limit:
        return raw
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    keep = max(1, limit - 13)
    return f"{raw[:keep]}_{digest}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--meta-csv", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=["support_raw", "replay"], required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--provider", default="openai")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def http_get_json(url: str, api_key: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def iter_file_lines(file_id: str, api_key: str) -> list[dict[str, Any]]:
    req = urllib.request.Request(
        f"{OPENAI_FILES_URL}/{file_id}/content",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    rows: list[dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=120) as resp:
        for line in resp:
            text = line.decode("utf-8").strip()
            if text:
                rows.append(json.loads(text))
    return rows


def support_record(meta: dict[str, str], result: dict[str, Any], run_id: str, model_name: str, provider: str) -> dict[str, Any]:
    response = result.get("response") or {}
    body = response.get("body") or {}
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = body.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens") or ""
    completion_tokens = usage.get("completion_tokens") or ""
    finish_reason = str(choice.get("finish_reason") or "")
    return {
        "run_id": run_id,
        "timestamp_utc": "",
        "probe_type": meta.get("probe_type", "support_language_probe"),
        "model_provider": provider,
        "model_name": model_name,
        "model_version": body.get("model", model_name),
        "prompt_id": meta.get("prompt_id", ""),
        "prompt_style": meta.get("prompt_style", ""),
        "prompt_text": meta.get("prompt_text", ""),
        "prompt_text_full": meta.get("prompt_text_full", ""),
        "prompt_schema_version": meta.get("prompt_schema_version", ""),
        "response_text": message.get("content", "") or "",
        "provider_finish_reason": finish_reason,
        "provider_stop_reason": finish_reason,
        "provider_stop_sequence": "",
        "provider_generated_token_count": completion_tokens,
        "provider_prompt_token_count": prompt_tokens,
        "latency_ms": "",
        "error": None if response.get("status_code") == 200 else json.dumps(result.get("error")),
    }


def replay_record(meta: dict[str, str], result: dict[str, Any], run_id: str, model_name: str, provider: str) -> dict[str, Any]:
    response = result.get("response") or {}
    body = response.get("body") or {}
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = body.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens") or ""
    completion_tokens = usage.get("completion_tokens") or ""
    finish_reason = str(choice.get("finish_reason") or "")
    record = dict(meta)
    record.update(
        {
            "run_id": run_id,
            "timestamp_utc": "",
            "model_name": model_name,
            "model_provider": provider,
            "model_version": body.get("model", model_name),
            "response_text": message.get("content", "") or "",
            "provider_finish_reason": finish_reason,
            "provider_stop_reason": finish_reason,
            "provider_stop_sequence": "",
            "provider_generated_token_count": completion_tokens,
            "provider_prompt_token_count": prompt_tokens,
            "latency_ms": "",
            "error": None if response.get("status_code") == 200 else json.dumps(result.get("error")),
        }
    )
    return record


def meta_index(rows: list[dict[str, str]], mode: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        if mode == "support_raw":
            key = str(row.get("custom_id") or "").strip()
        else:
            key = short_custom_id(str(row.get("task_id") or ""), str(row.get("item_id") or ""))
        if key:
            out[key] = row
    return out


def main() -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    manifest = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    batch_data = manifest.get("batch_data") or {}
    output_file_id = batch_data.get("output_file_id")
    if not output_file_id:
        live = http_get_json(f"https://api.openai.com/v1/batches/{batch_data.get('id')}", api_key)
        output_file_id = live.get("output_file_id")
    if not output_file_id:
        raise RuntimeError(f"No output_file_id available for {args.manifest_json}")

    meta_rows = read_csv(args.meta_csv)
    by_custom_id = meta_index(meta_rows, args.mode)
    output_rows = iter_file_lines(output_file_id, api_key)

    materialized: list[dict[str, Any]] = []
    missing: list[str] = []
    for result in output_rows:
        custom_id = str(result.get("custom_id") or "").strip()
        meta = by_custom_id.get(custom_id)
        if meta is None:
            missing.append(custom_id)
            continue
        if args.mode == "support_raw":
            materialized.append(support_record(meta, result, args.run_id, args.model_name, args.provider))
        else:
            materialized.append(replay_record(meta, result, args.run_id, args.model_name, args.provider))

    if missing:
        raise RuntimeError(f"Missing {len(missing)} custom_id mappings, first few: {missing[:5]}")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as handle:
        for row in materialized:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {args.out_jsonl}")
    print(f"Rows: {len(materialized)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
