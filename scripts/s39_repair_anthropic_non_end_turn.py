#!/usr/bin/env python3
"""Repair Anthropic batch rows whose stop reason was not end_turn."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from scripts.s03_run_probe import load_dotenv
except ImportError:  # pragma: no cover
    from s03_run_probe import load_dotenv  # type: ignore


ROOT = Path(__file__).resolve().parents[1]
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"


def now_utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def slugify(value: str) -> str:
    import re

    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug.strip("._-") or "unknown"


def short_custom_id(*parts: str, limit: int = 64) -> str:
    raw = "__".join(slugify(part) for part in parts if part)
    if len(raw) <= limit:
        return raw
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    keep = max(1, limit - 13)
    return f"{raw[:keep]}_{digest}"


class RateLimiter:
    def __init__(self, calls_per_minute: float) -> None:
        self.interval = 60.0 / calls_per_minute if calls_per_minute > 0 else 0.0
        self.next_allowed = 0.0

    def wait_turn(self) -> None:
        if self.interval <= 0:
            return
        now = time.monotonic()
        if now < self.next_allowed:
            time.sleep(self.next_allowed - now)
        self.next_allowed = max(now, self.next_allowed) + self.interval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-results-jsonl", type=Path, required=True)
    parser.add_argument("--meta-csv", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--model", default="claude-opus-4-6")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--anthropic-max-calls-per-minute", type=float, default=20.0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def append_jsonl_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def load_bad_rows(results_jsonl: Path) -> dict[str, str]:
    bad: dict[str, str] = {}
    with results_jsonl.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            result = row.get("result") or {}
            if result.get("type") != "succeeded":
                bad[str(row.get("custom_id") or "")] = str(result.get("type") or "unknown")
                continue
            message = result.get("message") or {}
            stop_reason = str(message.get("stop_reason") or "")
            if stop_reason != "end_turn":
                bad[str(row.get("custom_id") or "")] = stop_reason or "missing_stop_reason"
    return {k: v for k, v in bad.items() if k}


def load_meta_rows(meta_csv: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with meta_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            task_id = str(row.get("task_id") or "").strip()
            item_id = str(row.get("item_id") or "").strip()
            if not task_id or not item_id:
                continue
            rows[short_custom_id(task_id, item_id)] = row
    return rows


def load_completed_success_ids(output_jsonl: Path) -> set[str]:
    keep: set[str] = set()
    if not output_jsonl.exists():
        return keep
    with output_jsonl.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("error"):
                continue
            if str(row.get("provider_finish_reason") or "") != "end_turn":
                continue
            custom_id = str(row.get("custom_id") or "").strip()
            if custom_id:
                keep.add(custom_id)
    return keep


def extract_text(response_payload: dict[str, Any]) -> str:
    content = response_payload.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts).strip()
    return ""


def call_anthropic(
    api_key: str,
    *,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    system_prompt: str | None,
) -> tuple[str, dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_prompt:
        payload["system"] = system_prompt
    req = urllib.request.Request(
        ANTHROPIC_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        response_payload = json.loads(resp.read().decode("utf-8"))
    return extract_text(response_payload), response_payload


def should_retry_http(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


def call_with_retries(
    api_key: str,
    *,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    system_prompt: str | None,
    attempts: int,
) -> tuple[str, dict[str, Any]]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return call_anthropic(
                api_key,
                model=model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
            )
        except urllib.error.HTTPError as exc:
            status_code = int(getattr(exc, "code", 0) or 0)
            if attempt < attempts and should_retry_http(status_code):
                time.sleep(min(60.0, (2 ** (attempt - 1)) + random.uniform(0.0, 0.5)))
                last_error = exc
                continue
            raise
        except urllib.error.URLError as exc:
            if attempt < attempts:
                time.sleep(min(60.0, (2 ** (attempt - 1)) + random.uniform(0.0, 0.5)))
                last_error = exc
                continue
            raise
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < attempts:
                time.sleep(min(10.0, (2 ** (attempt - 1)) + random.uniform(0.0, 0.5)))
                continue
            raise
    if last_error is not None:
        raise last_error
    raise RuntimeError("Unexpected retry state")


def infer_system_prompt(task_id: str) -> str | None:
    if task_id in {"polywrite", "polywrite_translated"}:
        return None
    return "You are a careful multilingual assistant."


def build_record(
    row: dict[str, Any],
    *,
    custom_id: str,
    original_stop_reason: str,
    response_text: str,
    response_payload: dict[str, Any] | None,
    error: str | None,
    attempt_index: int,
    run_id: str,
    model: str,
) -> dict[str, Any]:
    record = dict(row)
    record["custom_id"] = custom_id
    record["repair_run_id"] = run_id
    record["repair_timestamp_utc"] = now_utc_iso()
    record["model_name"] = model
    record["model_provider"] = "anthropic"
    record["model_version"] = str((response_payload or {}).get("model") or model)
    record["response_text"] = response_text
    record["provider_finish_reason"] = str((response_payload or {}).get("stop_reason") or "")
    record["provider_stop_reason"] = str((response_payload or {}).get("stop_reason") or "")
    record["provider_stop_sequence"] = str((response_payload or {}).get("stop_sequence") or "")
    usage = (response_payload or {}).get("usage") or {}
    record["provider_generated_token_count"] = usage.get("output_tokens") or ""
    record["error"] = error
    record["original_batch_stop_reason"] = original_stop_reason
    record["repair_attempt_index"] = attempt_index
    return record


def main() -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        print("ANTHROPIC_API_KEY is not set.")
        return 2

    bad_rows = load_bad_rows(args.batch_results_jsonl)
    meta_rows = load_meta_rows(args.meta_csv)
    pending_ids = [custom_id for custom_id in bad_rows if custom_id in meta_rows]
    if args.resume:
        done_ids = load_completed_success_ids(args.output_jsonl)
        pending_ids = [custom_id for custom_id in pending_ids if custom_id not in done_ids]

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    limiter = RateLimiter(args.anthropic_max_calls_per_minute)
    run_id = args.output_jsonl.stem

    total = len(pending_ids)
    success = 0
    with args.output_jsonl.open("a", encoding="utf-8") as handle:
        for idx, custom_id in enumerate(pending_ids, start=1):
            row = meta_rows[custom_id]
            prompt = str(row.get("prompt_text") or "")
            task_id = str(row.get("task_id") or "")
            original_stop_reason = bad_rows[custom_id]
            best_record: dict[str, Any] | None = None

            for attempt_index in range(1, args.max_attempts + 1):
                limiter.wait_turn()
                response_payload: dict[str, Any] | None = None
                response_text = ""
                error: str | None = None
                try:
                    response_text, response_payload = call_with_retries(
                        api_key,
                        model=args.model,
                        prompt=prompt,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        system_prompt=infer_system_prompt(task_id),
                        attempts=3,
                    )
                except urllib.error.HTTPError as exc:
                    body = exc.read().decode("utf-8", errors="replace")
                    error = f"HTTP {exc.code}: {body}"
                except urllib.error.URLError as exc:
                    error = f"Network error: {exc.reason}"
                except Exception as exc:  # noqa: BLE001
                    error = f"Unhandled error: {exc}"

                best_record = build_record(
                    row,
                    custom_id=custom_id,
                    original_stop_reason=original_stop_reason,
                    response_text=response_text,
                    response_payload=response_payload,
                    error=error,
                    attempt_index=attempt_index,
                    run_id=run_id,
                    model=args.model,
                )
                if error is None and str(best_record.get("provider_finish_reason") or "") == "end_turn":
                    success += 1
                    break

            if best_record is None:
                continue
            append_jsonl_record(handle, best_record)
            finish = str(best_record.get("provider_finish_reason") or "")
            status = "ok" if best_record.get("error") is None and finish == "end_turn" else f"bad:{finish or 'error'}"
            print(f"[{idx}/{total}] {row.get('task_id')} :: {row.get('item_id')} :: {status}", flush=True)

    print(f"Output: {args.output_jsonl}")
    print(f"Pending rows attempted: {total}")
    print(f"Rows repaired to end_turn: {success}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
