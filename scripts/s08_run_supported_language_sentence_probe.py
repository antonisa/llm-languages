#!/usr/bin/env python3
"""Generate short in-language sentences for languages claimed in support-list probes."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from scripts.s06_run_supported_language_probe import (
        ROOT,
        RateLimiter,
        api_key_env_for_provider,
        call_model,
        hf_cache_dir_default,
        hf_default_model,
        hf_offload_dir_default,
        load_dotenv,
        model_for_provider,
        now_utc_iso,
        parse_retry_after_seconds,
        slugify,
    )
except ImportError:  # pragma: no cover
    from s06_run_supported_language_probe import (  # type: ignore
        ROOT,
        RateLimiter,
        api_key_env_for_provider,
        call_model,
        hf_cache_dir_default,
        hf_default_model,
        hf_offload_dir_default,
        load_dotenv,
        model_for_provider,
        now_utc_iso,
        parse_retry_after_seconds,
        slugify,
    )

DEFAULT_SUPPORT_EXTRACTED = ROOT / "results" / "analysis" / "support_language_probe" / "extracted_languages.csv"
DEFAULT_COVERAGE_CSV = ROOT / "data" / "final_language_coverage.csv"
DEFAULT_RESULTS = ROOT / "results"
DEFAULT_RESULTS_SUBDIR = "support_language_confirmation"
RUN_TS_RE = re.compile(r"run_(\d{8}T\d{6}Z)_[0-9a-f]{8}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--support-extracted-csv", type=Path, default=DEFAULT_SUPPORT_EXTRACTED)
    parser.add_argument("--coverage-csv", type=Path, default=DEFAULT_COVERAGE_CSV)
    parser.add_argument("--providers", default="openai,gemini,anthropic")
    parser.add_argument("--openai-model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--gemini-model", default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    parser.add_argument("--cohere-model", default=os.getenv("COHERE_MODEL", "command-a-03-2025"))
    parser.add_argument("--anthropic-model", default=os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"))
    parser.add_argument(
        "--together-model",
        default=os.getenv("TOGETHER_MODEL", "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"),
    )
    parser.add_argument("--huggingface-model", default=hf_default_model())
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--results-subdir", default=DEFAULT_RESULTS_SUBDIR, help="Subdirectory under results/generations for confirmation outputs.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--pause-ms", type=int, default=0)
    parser.add_argument("--gemini-max-calls-per-minute", type=float, default=8.0)
    parser.add_argument("--cohere-max-calls-per-minute", type=float, default=20.0)
    parser.add_argument("--anthropic-max-calls-per-minute", type=float, default=60.0)
    parser.add_argument("--hf-dtype", choices=["auto", "float16", "bfloat16", "float32"], default=os.getenv("HF_DTYPE", "auto"))
    parser.add_argument("--hf-device-map", default=os.getenv("HF_DEVICE_MAP", "auto"))
    parser.add_argument("--hf-load-in-8bit", action="store_true", default=os.getenv("HF_LOAD_IN_8BIT", "").strip().lower() in {"1", "true", "yes", "on"})
    parser.add_argument("--hf-enable-cpu-offload", action="store_true", default=os.getenv("HF_ENABLE_CPU_OFFLOAD", "").strip().lower() in {"1", "true", "yes", "on"})
    parser.add_argument("--hf-cache-dir", default=hf_cache_dir_default())
    parser.add_argument("--hf-offload-dir", default=hf_offload_dir_default())
    parser.add_argument("--hf-gpu-max-memory", default=os.getenv("HF_GPU_MAX_MEMORY", "10GiB"))
    parser.add_argument("--hf-cpu-max-memory", default=os.getenv("HF_CPU_MAX_MEMORY", "64GiB"))
    return parser.parse_args()


def create_run_id() -> str:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{ts}_{uuid.uuid4().hex[:8]}"


def parse_run_sort_key(run_id: str) -> tuple[int, str]:
    m = RUN_TS_RE.search(run_id or "")
    if not m:
        return (0, run_id or "")
    return (1, m.group(1))


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_coverage_names(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            code = (row.get("language_id") or row.get("iso639_3") or "").strip().lower()
            name = (row.get("name") or "").strip()
            if code and name and code not in out:
                out[code] = name
    return out


def choose_latest_support_runs(extracted_rows: list[dict[str, str]], providers: set[str]) -> dict[tuple[str, str], str]:
    grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in extracted_rows:
        provider = (row.get("provider") or "").strip().lower()
        model_slug = (row.get("model_slug") or "").strip()
        run_id = (row.get("run_id") or "").strip()
        if provider not in providers or not model_slug or not run_id:
            continue
        grouped[(provider, model_slug)].add(run_id)

    selections: dict[tuple[str, str], str] = {}
    for (provider, model_slug), run_ids in grouped.items():
        if provider not in providers:
            continue
        selections[(provider, model_slug)] = sorted(run_ids, key=parse_run_sort_key, reverse=True)[0]
    return selections


def build_confirmation_jobs(
    extracted_rows: list[dict[str, str]],
    providers: set[str],
    coverage_names: dict[str, str],
) -> list[dict[str, str]]:
    selections = choose_latest_support_runs(extracted_rows, providers)
    jobs: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in extracted_rows:
        provider = (row.get("provider") or "").strip().lower()
        model_slug = (row.get("model_slug") or "").strip()
        support_run_id = (row.get("run_id") or "").strip()
        language_code = (row.get("language_code") or "").strip().lower()
        if provider not in providers or not language_code:
            continue
        selected_run_id = selections.get((provider, model_slug))
        if selected_run_id is None or selected_run_id != support_run_id:
            continue
        language_name = (row.get("claimed_language_name") or "").strip() or coverage_names.get(language_code, language_code)
        key = (provider, model_slug, support_run_id, language_code)
        if key in seen:
            continue
        seen.add(key)
        jobs.append(
            {
                "provider": provider,
                "model_slug": model_slug,
                "support_run_id": support_run_id,
                "language_code": language_code,
                "language_name": language_name,
            }
        )
    return sorted(jobs, key=lambda row: (row["provider"], row["model_slug"], row["support_run_id"], row["language_code"]))


def build_confirmation_prompt(language_name: str, language_code: str) -> str:
    return (
        f"Write one short natural sentence in {language_name} (ISO code: {language_code}). "
        'Return STRICT JSON only as {"sample_sentence":"..."}. '
        "Do not explain the language. Do not translate into another language."
    )


def together_confirmation_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "sample_sentence": {"type": "string"},
        },
        "required": ["sample_sentence"],
        "additionalProperties": False,
    }


def append_jsonl_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def should_retry_http(provider: str, status_code: int) -> bool:
    if provider not in {"cohere", "gemini", "anthropic"}:
        return False
    return status_code == 429 or 500 <= status_code < 600


def run_single_confirmation(
    *,
    run_id: str,
    model_name: str,
    api_key: str,
    job: dict[str, str],
    pause_ms: int,
    rate_limiter: RateLimiter | None,
    temperature: float,
    max_tokens: int,
    hf_options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    import time
    import urllib.error

    prompt_text = build_confirmation_prompt(job["language_name"], job["language_code"])
    t0 = time.perf_counter()
    response_text = ""
    error: str | None = None
    model_version = model_name
    response_meta: dict[str, Any] = {
        "finish_reason": "",
        "stop_reason": "",
        "stop_sequence": "",
        "generated_token_count": "",
    }
    provider = job["provider"]

    max_attempts = 3 if provider in {"cohere", "gemini", "anthropic"} else 1
    for attempt_idx in range(max_attempts):
        try:
            if pause_ms > 0:
                time.sleep(pause_ms / 1000)
            if rate_limiter is not None:
                rate_limiter.wait_for_slot()
            response_text, model_version, response_meta = call_model(
                provider=provider,
                api_key=api_key,
                model=model_name,
                prompt=prompt_text,
                temperature=temperature,
                max_tokens=max_tokens,
                hf_options=hf_options,
                gemini_schema=together_confirmation_schema() if provider == "gemini" else None,
                gemini_system_instruction=(
                    "Return only JSON. You must output exactly one short natural sentence in the requested language. "
                    "Do not repeat the language name or ISO code. Follow this schema exactly and do not add commentary."
                )
                if provider == "gemini"
                else None,
                together_schema=together_confirmation_schema() if provider == "together" else None,
                together_schema_name="language_confirmation" if provider == "together" else "language_support",
                together_system_instruction=(
                    "Return only JSON. You must output exactly one short natural sentence in the requested language. "
                    "Do not repeat the language name or ISO code. Follow this schema exactly and do not add commentary: "
                )
                if provider == "together"
                else None,
            )
            error = None
            break
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            error = f"HTTP {exc.code}: {body}"
            if should_retry_http(provider, exc.code) and attempt_idx < (max_attempts - 1):
                retry_after = parse_retry_after_seconds(exc.headers.get("Retry-After"))
                backoff_s = retry_after if retry_after is not None else float(2**attempt_idx)
                time.sleep(min(60.0, max(1.0, backoff_s)))
                continue
            break
        except urllib.error.URLError as exc:
            error = f"Network error: {exc.reason}"
            break
        except Exception as exc:  # noqa: BLE001
            error = f"Unhandled error: {exc}"
            break

    latency_ms = int((time.perf_counter() - t0) * 1000)
    record = {
        "run_id": run_id,
        "timestamp_utc": now_utc_iso(),
        "probe_type": "support_language_confirmation",
        "model_provider": provider,
        "model_name": model_name,
        "model_version": model_version,
        "support_run_id": job["support_run_id"],
        "language_code": job["language_code"],
        "language_name": job["language_name"],
        "prompt_text": prompt_text,
        "response_text": response_text,
        "provider_finish_reason": response_meta.get("finish_reason", ""),
        "provider_stop_reason": response_meta.get("stop_reason", ""),
        "provider_stop_sequence": response_meta.get("stop_sequence", ""),
        "provider_generated_token_count": response_meta.get("generated_token_count", ""),
        "latency_ms": latency_ms,
        "error": error,
    }
    status_state = "ok" if error is None else "error"
    status_text = f"{provider}/{model_name} :: {job['language_code']} :: {status_state}"
    return record, status_text


def run_provider(args: argparse.Namespace, provider: str, jobs: list[dict[str, str]]) -> tuple[int, Path]:
    import os

    provider_jobs = [job for job in jobs if job["provider"] == provider]
    if not provider_jobs:
        return 0, Path()

    api_key_env = api_key_env_for_provider(provider)
    api_key = os.getenv(api_key_env, "").strip()
    if not api_key:
        print(f"Skipping {provider}: {api_key_env} not set.")
        return 0, Path()

    model_name = model_for_provider(provider, args)
    model_slug = slugify(model_name)
    run_id = create_run_id()
    out_path = args.results_dir / "generations" / args.results_subdir / provider / model_slug / f"{run_id}__{model_slug}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rate_limiter: RateLimiter | None = None
    hf_options: dict[str, Any] | None = None
    if provider == "cohere":
        rate_limiter = RateLimiter(args.cohere_max_calls_per_minute)
    elif provider == "gemini":
        rate_limiter = RateLimiter(args.gemini_max_calls_per_minute)
    elif provider == "anthropic":
        rate_limiter = RateLimiter(args.anthropic_max_calls_per_minute)
    elif provider == "huggingface":
        hf_options = {
            "dtype": args.hf_dtype,
            "device_map": args.hf_device_map,
            "load_in_8bit": args.hf_load_in_8bit,
            "enable_cpu_offload": args.hf_enable_cpu_offload,
            "cache_dir": args.hf_cache_dir,
            "offload_dir": args.hf_offload_dir,
            "gpu_max_memory": args.hf_gpu_max_memory,
            "cpu_max_memory": args.hf_cpu_max_memory,
        }
        if args.max_concurrency != 1:
            print("huggingface provider requires --max-concurrency 1 for confirmation.")
            return 0, Path()

    total = len(provider_jobs)
    written = 0
    with out_path.open("w", encoding="utf-8") as handle:
        if args.max_concurrency == 1:
            for idx, job in enumerate(provider_jobs, start=1):
                record, status_text = run_single_confirmation(
                    run_id=run_id,
                    model_name=model_name,
                    api_key=api_key,
                    job=job,
                    pause_ms=args.pause_ms,
                    rate_limiter=rate_limiter,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    hf_options=hf_options,
                )
                append_jsonl_record(handle, record)
                written += 1
                print(f"[{idx}/{total}] {status_text}")
        else:
            print(f"Running {provider}/{model_name} confirmation with max concurrency: {args.max_concurrency}")
            with ThreadPoolExecutor(max_workers=args.max_concurrency) as executor:
                futures = [
                    executor.submit(
                        run_single_confirmation,
                        run_id=run_id,
                        model_name=model_name,
                        api_key=api_key,
                        job=job,
                        pause_ms=args.pause_ms,
                        rate_limiter=rate_limiter,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        hf_options=hf_options,
                    )
                    for job in provider_jobs
                ]
                completed = 0
                for future in as_completed(futures):
                    record, status_text = future.result()
                    append_jsonl_record(handle, record)
                    written += 1
                    completed += 1
                    print(f"[{completed}/{total}] {status_text}")

    print(f"Completed {provider}/{model_name} confirmation :: run_id={run_id}")
    print(f"Output: {out_path}")
    return written, out_path


def main() -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args()

    if not args.support_extracted_csv.exists():
        print(f"Support extracted CSV not found: {args.support_extracted_csv}")
        return 1
    if not args.coverage_csv.exists():
        print(f"Coverage CSV not found: {args.coverage_csv}")
        return 1
    if args.max_concurrency < 1:
        print("--max-concurrency must be >= 1")
        return 2

    providers = {p.strip().lower() for p in args.providers.split(",") if p.strip()}
    if not providers:
        print("No providers selected.")
        return 3

    extracted_rows = load_csv(args.support_extracted_csv)
    coverage_names = load_coverage_names(args.coverage_csv)
    jobs = build_confirmation_jobs(extracted_rows, providers, coverage_names)
    if not jobs:
        print("No confirmation jobs found. Run raw support analysis first.")
        return 4

    total_written = 0
    for provider in sorted(providers):
        written, _ = run_provider(args, provider, jobs)
        total_written += written

    print(f"Total confirmation records written: {total_written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
