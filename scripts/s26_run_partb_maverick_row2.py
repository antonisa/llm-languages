#!/usr/bin/env python3
"""Replay effective paper prompt sets through a specified chat model."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
import urllib.error
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from scripts.s03_run_probe import load_dotenv
except ImportError:  # pragma: no cover
    from s03_run_probe import load_dotenv  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE_JSONL = (
    ROOT
    / "results"
    / "generations"
    / "figure2_partb_full203_effective"
    / "huggingface"
    / "meta-llama_Llama-3.2-1B-Instruct"
    / "partb_temp07_full203_effective_r1__meta-llama_Llama-3.2-1B-Instruct.jsonl"
)
DEFAULT_MODEL = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
DEFAULT_PROVIDER = "together"
DEFAULT_TASKS = {"lang_id", "language_self_report"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template-jsonl", type=Path, default=DEFAULT_TEMPLATE_JSONL)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--generations-root",
        type=Path,
        default=None,
        help="Directory whose immediate children are provider folders. Defaults to <results-dir>/generations.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider", default=DEFAULT_PROVIDER)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--tasks", default="lang_id,language_self_report")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--pause-ms", type=int, default=0)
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


def load_jobs(template_jsonl: Path, tasks: set[str]) -> list[dict[str, Any]]:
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
            if task_id not in tasks or not item_id:
                continue
            key = (task_id, item_id)
            if key in seen:
                continue
            seen.add(key)
            jobs.append(row)
    return jobs


def call_together(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> tuple[str, str]:
    try:
        from together import Together  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Missing Python dependency 'together'. Install it in the active environment.") from exc

    client = Together(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning={"enabled": False},
        messages=[
            {"role": "system", "content": "You are a careful multilingual assistant."},
            {"role": "user", "content": prompt},
        ],
    )
    choice = (response.choices or [None])[0]
    message_obj = getattr(choice, "message", None) if choice is not None else None
    message = str(getattr(message_obj, "content", "") or "").strip()
    return message, str(getattr(response, "model", None) or model)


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
) -> tuple[dict[str, Any], str]:
    if pause_ms > 0:
        time.sleep(pause_ms / 1000.0)
    t0 = time.perf_counter()
    response_text = ""
    model_version = model
    error: str | None = None
    try:
        response_text, model_version = call_together(api_key, model, str(job["prompt_text"]), temperature, max_tokens)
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
    record["latency_ms"] = int((time.perf_counter() - t0) * 1000)
    record["error"] = error
    return record, f"{job['task_id']} :: {job['language_name']} :: {'ok' if error is None else 'error'}"


def main() -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    tasks = {task.strip() for task in args.tasks.split(",") if task.strip()}
    if not tasks:
        print("No tasks selected.")
        return 2
    api_key = os.getenv("TOGETHER_API_KEY", "").strip()
    if not api_key:
        print("TOGETHER_API_KEY is not set.")
        return 3
    jobs = load_jobs(args.template_jsonl, tasks)
    if not jobs:
        print(f"No matching jobs found in {args.template_jsonl}")
        return 4

    model_slug = slugify(args.model)
    generations_root = args.generations_root or (args.results_dir / "generations")
    out_path = generations_root / args.provider / model_slug / f"{args.run_id}__{model_slug}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as handle:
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
                )
                for job in jobs
            ]
            completed = 0
            for future in as_completed(futures):
                record, status = future.result()
                append_jsonl_record(handle, record)
                completed += 1
                print(f"[{completed}/{len(jobs)}] {status}", flush=True)

    print(f"Output: {out_path}")
    print(f"Total records written: {len(jobs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
