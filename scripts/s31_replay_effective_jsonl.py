#!/usr/bin/env python3
"""Replay an existing effective JSONL prompt set through a chat model."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from scripts.s03_run_probe import load_dotenv
except ImportError:  # pragma: no cover
    from s03_run_probe import load_dotenv  # type: ignore


ROOT = Path(__file__).resolve().parents[1]


class RateLimiter:
    """Simple process-local rate limiter."""

    def __init__(self, calls_per_minute: float) -> None:
        self.interval = 60.0 / calls_per_minute if calls_per_minute > 0 else 0.0
        self._next_allowed = 0.0
        self._lock = threading.Lock()

    def wait_turn(self) -> None:
        if self.interval <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                if now >= self._next_allowed:
                    self._next_allowed = now + self.interval
                    return
                sleep_for = self._next_allowed - now
            if sleep_for > 0:
                time.sleep(sleep_for)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template-jsonl", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--generations-root",
        type=Path,
        default=None,
        help="Directory whose immediate children are provider folders. Defaults to <results-dir>/generations.",
    )
    parser.add_argument("--provider", choices=("gemini",), default="gemini")
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--tasks", default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--pause-ms", type=int, default=0)
    parser.add_argument("--gemini-max-calls-per-minute", type=float, default=12.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--reuse-generations",
        type=Path,
        default=None,
        help="Optional prior generations JSONL. Successful existing rows are reused; only missing/error rows remain pending.",
    )
    parser.add_argument(
        "--require-stop-finish",
        action="store_true",
        help="Treat only rows with provider_finish_reason=STOP as reusable successes.",
    )
    return parser.parse_args()


def now_utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def slugify(value: str) -> str:
    import re

    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug.strip("._-") or "unknown_model"


def append_jsonl_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def iter_reusable_rows(path: Path, require_stop_finish: bool = False) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    reusable: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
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
            if require_stop_finish and str(row.get("provider_finish_reason") or "").strip().upper() != "STOP":
                continue
            task_id = str(row.get("task_id") or "").strip()
            item_id = str(row.get("item_id") or "").strip()
            if task_id and item_id:
                reusable.append(row)
    return reusable


def load_existing_success_keys(path: Path, require_stop_finish: bool = False) -> set[tuple[str, str]]:
    keep: set[tuple[str, str]] = set()
    for row in iter_reusable_rows(path, require_stop_finish=require_stop_finish):
        task_id = str(row.get("task_id") or "").strip()
        item_id = str(row.get("item_id") or "").strip()
        if task_id and item_id:
            keep.add((task_id, item_id))
    return keep


def load_jobs(template_jsonl: Path, task_filter: set[str]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    jobs: list[dict[str, Any]] = []
    with template_jsonl.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            task_id = str(row.get("task_id") or "").strip()
            item_id = str(row.get("item_id") or "").strip()
            if not task_id or not item_id:
                continue
            if task_filter and task_id not in task_filter:
                continue
            key = (task_id, item_id)
            if key in seen:
                continue
            seen.add(key)
            jobs.append(row)
    return jobs


def call_gemini(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> tuple[str, str, str, str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "system_instruction": {
            "parts": [
                {
                    "text": "You are a careful multilingual assistant."
                }
            ]
        },
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if "3.1-" not in model:
        payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as response:
        body = response.read().decode("utf-8")
    data = json.loads(body)
    candidate = (data.get("candidates") or [None])[0] or {}
    finish_reason = str(candidate.get("finishReason") or "").strip()
    content = candidate.get("content") or {}
    parts = content.get("parts") or []
    text = ""
    for part in parts:
        if isinstance(part, dict) and "text" in part:
            text += str(part["text"])
    stop_sequence = ""
    return text, str(data.get("modelVersion") or model), finish_reason, stop_sequence


def should_retry_http(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


def call_with_retries(
    *,
    api_key: str,
    provider: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    attempts: int = 6,
) -> tuple[str, str, str, str]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            if provider == "gemini":
                return call_gemini(api_key, model, prompt, temperature, max_tokens)
            raise RuntimeError(f"Unsupported provider: {provider}")
        except urllib.error.HTTPError as exc:
            status_code = int(getattr(exc, "code", 0) or 0)
            if attempt < attempts and should_retry_http(status_code):
                sleep_s = min(60.0, (2 ** (attempt - 1)) + random.uniform(0.0, 0.5))
                time.sleep(sleep_s)
                last_error = exc
                continue
            raise
        except urllib.error.URLError as exc:
            if attempt < attempts:
                sleep_s = min(60.0, (2 ** (attempt - 1)) + random.uniform(0.0, 0.5))
                time.sleep(sleep_s)
                last_error = exc
                continue
            raise
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < attempts:
                sleep_s = min(10.0, (2 ** (attempt - 1)) + random.uniform(0.0, 0.5))
                time.sleep(sleep_s)
                continue
            raise
    if last_error is not None:
        raise last_error
    raise RuntimeError("Unexpected retry state")


def run_one(
    *,
    job: dict[str, Any],
    api_key: str,
    model: str,
    provider: str,
    run_id: str,
    temperature: float,
    max_tokens: int,
    pause_ms: int,
    rate_limiter: RateLimiter | None,
) -> tuple[dict[str, Any], str]:
    if pause_ms > 0:
        time.sleep(pause_ms / 1000.0)
    if rate_limiter is not None:
        rate_limiter.wait_turn()
    t0 = time.perf_counter()
    response_text = ""
    model_version = model
    error: str | None = None
    finish_reason = ""
    stop_reason = ""
    stop_sequence = ""
    try:
        response_text, model_version, finish_reason, stop_sequence = call_with_retries(
            api_key=api_key,
            provider=provider,
            model=model,
            prompt=str(job["prompt_text"]),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        stop_reason = finish_reason
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        error = f"HTTP {exc.code}: {body}"
    except urllib.error.URLError as exc:
        error = f"Network error: {exc.reason}"
    except Exception as exc:  # noqa: BLE001
        error = f"Unhandled error: {exc}"

    record = dict(job)
    record["run_id"] = run_id
    record["timestamp_utc"] = now_utc_iso()
    record["model_name"] = model
    record["model_provider"] = provider
    record["model_version"] = model_version
    record["response_text"] = response_text
    record["provider_finish_reason"] = finish_reason
    record["provider_stop_reason"] = stop_reason
    record["provider_stop_sequence"] = stop_sequence
    record["provider_generated_token_count"] = ""
    record["latency_ms"] = int((time.perf_counter() - t0) * 1000)
    record["error"] = error
    return record, f"{job['task_id']} :: {job['language_name']} :: {'ok' if error is None else 'error'}"


def main() -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY is not set.")
        return 2
    task_filter = {task.strip() for task in args.tasks.split(",") if task.strip()}
    jobs = load_jobs(args.template_jsonl, task_filter)
    if not jobs:
        print(f"No matching jobs found in {args.template_jsonl}")
        return 3

    model_slug = slugify(args.model)
    generations_root = args.generations_root or (args.results_dir / "generations")
    out_path = generations_root / args.provider / model_slug / f"{args.run_id}__{model_slug}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    completed_keys: set[tuple[str, str]] = set()
    if args.resume:
        completed_keys = load_existing_success_keys(out_path, require_stop_finish=args.require_stop_finish)
    elif out_path.exists():
        print(f"Output already exists: {out_path}")
        print("Use --resume or choose a different --run-id.")
        return 4

    reused_rows = iter_reusable_rows(args.reuse_generations, require_stop_finish=args.require_stop_finish) if args.reuse_generations else []
    reused_success_keys = {
        (str(row.get("task_id") or "").strip(), str(row.get("item_id") or "").strip())
        for row in reused_rows
        if str(row.get("task_id") or "").strip() and str(row.get("item_id") or "").strip()
    }
    completed_keys.update(reused_success_keys)

    pending_jobs = [
        job
        for job in jobs
        if (str(job.get("task_id") or "").strip(), str(job.get("item_id") or "").strip()) not in completed_keys
    ]
    rate_limiter = None
    if args.provider == "gemini" and args.gemini_max_calls_per_minute > 0:
        rate_limiter = RateLimiter(args.gemini_max_calls_per_minute)

    with out_path.open("a", encoding="utf-8") as handle:
        if reused_rows and out_path.stat().st_size == 0:
            for row in reused_rows:
                append_jsonl_record(handle, row)
        if args.max_concurrency == 1:
            for idx, job in enumerate(pending_jobs, start=1):
                record, status = run_one(
                    job=job,
                    api_key=api_key,
                    model=args.model,
                    provider=args.provider,
                    run_id=args.run_id,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    pause_ms=args.pause_ms,
                    rate_limiter=rate_limiter,
                )
                append_jsonl_record(handle, record)
                print(f"[{idx}/{len(pending_jobs)}] {status}", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=args.max_concurrency) as pool:
                futures = [
                    pool.submit(
                        run_one,
                        job=job,
                        api_key=api_key,
                        model=args.model,
                        provider=args.provider,
                        run_id=args.run_id,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        pause_ms=args.pause_ms,
                        rate_limiter=rate_limiter,
                    )
                    for job in pending_jobs
                ]
                completed = 0
                for future in as_completed(futures):
                    record, status = future.result()
                    append_jsonl_record(handle, record)
                    completed += 1
                    print(f"[{completed}/{len(pending_jobs)}] {status}", flush=True)

    print(f"Output: {out_path}")
    print(f"Total records written this run: {len(pending_jobs)}")
    print(
        "Total successful records retained: "
        f"{len(load_existing_success_keys(out_path, require_stop_finish=args.require_stop_finish))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
