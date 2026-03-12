#!/usr/bin/env python3
"""Run probe prompts against selected languages using prompt templates."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from scripts.template_catalog import (
        build_language_code_maps,
        load_templates_document,
        resolve_flores_code_for_language,
        split_template_groups,
    )
except ImportError:  # pragma: no cover
    from template_catalog import (  # type: ignore
        build_language_code_maps,
        load_templates_document,
        resolve_flores_code_for_language,
        split_template_groups,
    )

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    ROOT / "prompts" / "templates.yaml",
    ROOT / "data" / "clean_samples" / "final_language_coverage.csv",
]

OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
GEMINI_API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
COHERE_API_URL = "https://api.cohere.com/v2/chat"
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"


def load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def parse_args() -> argparse.Namespace:
    default_provider = os.getenv("MODEL_PROVIDER", "openai").strip().lower()
    default_provider = default_provider if default_provider in {"openai", "gemini", "cohere", "anthropic"} else "openai"
    if default_provider == "gemini":
        default_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    elif default_provider == "cohere":
        default_model = os.getenv("COHERE_MODEL", "command-a-03-2025")
    elif default_provider == "anthropic":
        default_model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
    else:
        default_model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["openai", "gemini", "cohere", "anthropic"], default=default_provider)
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--top-n", type=int, default=0, help="Top N languages from coverage CSV. 0 means all.")
    parser.add_argument(
        "--language-csv",
        type=Path,
        default=ROOT / "data" / "clean_samples" / "final_language_coverage.csv",
        help="Language coverage CSV path.",
    )
    parser.add_argument("--probe-spec", type=Path, default=ROOT / "configs" / "probe_spec.yaml")
    parser.add_argument("--templates", type=Path, default=ROOT / "prompts" / "templates.yaml")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument(
        "--tasks",
        type=str,
        default="",
        help="Comma-separated base task IDs to run (default: all non-_translated templates).",
    )
    parser.add_argument("--pause-ms", type=int, default=0)
    parser.add_argument("--cohere-max-calls-per-minute", type=float, default=20.0)
    parser.add_argument("--anthropic-max-calls-per-minute", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def discover_base_task_ids(templates: dict[str, str]) -> list[str]:
    return [k for k in templates.keys() if not k.endswith("_translated")]


def load_languages(csv_path: Path, top_n: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            if top_n > 0 and idx >= top_n:
                break
            rows.append(row)
    return rows


def resolve_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return ROOT / path


def sample_monolingual_text(
    lang_row: dict[str, str], rng: random.Random, file_cache: dict[Path, list[str]]
) -> tuple[str | None, str | None]:
    path_value = (lang_row.get("monolingual_file") or "").strip()
    if not path_value:
        return None, "SKIP: Missing monolingual_file in coverage row."
    path = resolve_path(path_value)
    if not path.exists():
        return None, f"SKIP: Monolingual file not found: {path}"
    if path not in file_cache:
        file_cache[path] = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = file_cache[path]
    if not lines:
        return None, f"SKIP: Monolingual file has no non-empty lines: {path}"
    return rng.choice(lines), None


def sample_parallel_pair(
    lang_row: dict[str, str], rng: random.Random, pair_cache: dict[Path, list[tuple[str, str]]]
) -> tuple[tuple[str, str] | None, str | None]:
    if (lang_row.get("has_parallel") or "").strip() != "1":
        return None, "SKIP: No parallel data for language (has_parallel != 1)."
    path_value = (lang_row.get("parallel_file") or "").strip()
    if not path_value:
        return None, "SKIP: Missing parallel_file in coverage row."
    path = resolve_path(path_value)
    if not path.exists():
        return None, f"SKIP: Parallel file not found: {path}"
    if path not in pair_cache:
        pairs: list[tuple[str, str]] = []
        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                eng = parts[0].strip()
                tgt = parts[1].strip()
                if eng and tgt:
                    pairs.append((eng, tgt))
        pair_cache[path] = pairs
    pairs = pair_cache[path]
    if not pairs:
        return None, f"SKIP: Parallel file has no valid english-target pairs: {path}"
    return rng.choice(pairs), None


def sample_code_prompt(
    lang_row: dict[str, str], rng: random.Random, file_cache: dict[Path, list[str]]
) -> tuple[str | None, str | None]:
    if (lang_row.get("has_code") or "").strip() != "1":
        return None, "SKIP: No code prompts for language (has_code != 1)."
    path_value = (lang_row.get("code_file") or "").strip()
    if not path_value:
        return None, "SKIP: Missing code_file in coverage row."
    path = resolve_path(path_value)
    if not path.exists():
        return None, f"SKIP: Code prompt file not found: {path}"
    if path not in file_cache:
        file_cache[path] = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = file_cache[path]
    if not lines:
        return None, f"SKIP: Code prompt file has no non-empty lines: {path}"
    return rng.choice(lines), None


def render_prompt(template: str, lang_row: dict[str, str], text: str = "") -> str:
    return template.format(target_language_name=lang_row.get("name", "target language"), text=text)


def build_jobs(
    *,
    languages: list[dict[str, str]],
    templates: dict[str, str],
    translated_templates: dict[str, dict[str, str]],
    iso3_to_code: dict[str, str],
    iso1_to_code: dict[str, str],
    seed: int,
    selected_task_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    mono_cache: dict[Path, list[str]] = {}
    pair_cache: dict[Path, list[tuple[str, str]]] = {}
    code_cache: dict[Path, list[str]] = {}
    jobs: list[dict[str, Any]] = []
    call_idx = 0

    base_task_ids = selected_task_ids or discover_base_task_ids(templates)
    for lang in languages:
        target_language = (lang.get("language_id") or "").strip() or (lang.get("iso639_3") or "").strip()
        flores_code = resolve_flores_code_for_language(lang, iso3_to_code, iso1_to_code)

        mono_text: str | None = None
        mono_err: str | None = None
        pair: tuple[str, str] | None = None
        pair_err: str | None = None
        code_text: str | None = None
        code_err: str | None = None

        for task_id in base_task_ids:
            call_idx += 1
            skip_error: str | None = None
            sample_text = ""
            if task_id == "lang_id":
                if mono_text is None and mono_err is None:
                    mono_text, mono_err = sample_monolingual_text(lang, rng, mono_cache)
                sample_text = mono_text or ""
                skip_error = mono_err
            elif task_id in {"translation_to_en", "translation_from_en"}:
                if pair is None and pair_err is None:
                    pair, pair_err = sample_parallel_pair(lang, rng, pair_cache)
                if pair_err:
                    skip_error = pair_err
                elif pair is not None:
                    sample_text = pair[1] if task_id == "translation_to_en" else pair[0]
            elif task_id == "code_generation":
                if code_text is None and code_err is None:
                    code_text, code_err = sample_code_prompt(lang, rng, code_cache)
                sample_text = code_text or ""
                skip_error = code_err

            source_language = "en" if task_id == "translation_from_en" else target_language
            jobs.append(
                {
                    "task_id": task_id,
                    "item_id": f"{task_id}_{lang.get('rank', call_idx)}",
                    "source_language": source_language,
                    "target_language": target_language,
                    "prompt_text": render_prompt(templates[task_id], lang, sample_text),
                    "language_name": lang.get("name", ""),
                    "language_rank": lang.get("rank", ""),
                    "language_wikidata_id": lang.get("wikidata_id", ""),
                    "skip_error": skip_error,
                }
            )

            group = translated_templates.get(f"{task_id}_translated") or {}
            translated_template = group.get(flores_code) if flores_code else None
            if translated_template is not None:
                translated_task_id = f"{task_id}_translated"
                jobs.append(
                    {
                        "task_id": translated_task_id,
                        "item_id": f"{translated_task_id}_{lang.get('rank', call_idx)}",
                        "source_language": source_language,
                        "target_language": target_language,
                        "prompt_text": render_prompt(translated_template, lang, sample_text),
                        "language_name": lang.get("name", ""),
                        "language_rank": lang.get("rank", ""),
                        "language_wikidata_id": lang.get("wikidata_id", ""),
                        "skip_error": skip_error,
                    }
                )
    return jobs


def now_utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def create_run_id() -> str:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{ts}_{uuid.uuid4().hex[:8]}"


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug.strip("._-") or "unknown_model"


def call_openai(api_key: str, model: str, prompt: str, temperature: float, max_tokens: int) -> tuple[str, str]:
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": "You are a careful multilingual assistant."},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        OPENAI_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        response_payload = json.loads(resp.read().decode("utf-8"))
    return response_payload["choices"][0]["message"]["content"], response_payload.get("model", model)


def call_gemini(api_key: str, model: str, prompt: str, temperature: float, max_tokens: int) -> tuple[str, str]:
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "systemInstruction": {"role": "system", "parts": [{"text": "You are a careful multilingual assistant."}]},
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    req = urllib.request.Request(
        GEMINI_API_URL_TEMPLATE.format(model=model, api_key=api_key),
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        response_payload = json.loads(resp.read().decode("utf-8"))
    candidates = response_payload.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    message = "".join(part.get("text", "") for part in parts).strip()
    return message, response_payload.get("modelVersion", model)


def call_cohere(api_key: str, model: str, prompt: str, temperature: float, max_tokens: int) -> tuple[str, str]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a careful multilingual assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        COHERE_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        response_payload = json.loads(resp.read().decode("utf-8"))
    message_payload = response_payload.get("message") or {}
    content = message_payload.get("content")
    if isinstance(content, str):
        message = content.strip()
    elif isinstance(content, list):
        message = "".join(chunk.get("text", "") for chunk in content if isinstance(chunk, dict)).strip()
    else:
        message = str(response_payload.get("text", "")).strip()
    return message, str(response_payload.get("model") or model)


def extract_anthropic_text(response_payload: dict[str, Any]) -> str:
    content = response_payload.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts).strip()
    return ""


def call_anthropic(api_key: str, model: str, prompt: str, temperature: float, max_tokens: int) -> tuple[str, str]:
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": "You are a careful multilingual assistant.",
        "messages": [{"role": "user", "content": prompt}],
    }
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
    with urllib.request.urlopen(req, timeout=120) as resp:
        response_payload = json.loads(resp.read().decode("utf-8"))
    return extract_anthropic_text(response_payload), str(response_payload.get("model") or model)


def call_model(provider: str, api_key: str, model: str, prompt: str, temperature: float, max_tokens: int) -> tuple[str, str]:
    if provider == "openai":
        return call_openai(api_key, model, prompt, temperature, max_tokens)
    if provider == "gemini":
        return call_gemini(api_key, model, prompt, temperature, max_tokens)
    if provider == "cohere":
        return call_cohere(api_key, model, prompt, temperature, max_tokens)
    if provider == "anthropic":
        return call_anthropic(api_key, model, prompt, temperature, max_tokens)
    raise ValueError(f"Unsupported provider: {provider}")


class RateLimiter:
    def __init__(self, max_calls_per_minute: float) -> None:
        if max_calls_per_minute <= 0:
            raise ValueError("max_calls_per_minute must be > 0")
        self._interval_sec = 60.0 / max_calls_per_minute
        self._next_allowed = 0.0
        self._lock = threading.Lock()

    def wait_for_slot(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait_s = max(0.0, self._next_allowed - now)
            slot_time = max(now, self._next_allowed)
            self._next_allowed = slot_time + self._interval_sec
        if wait_s > 0:
            time.sleep(wait_s)


def parse_retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def ensure_required_files(files: list[Path]) -> list[str]:
    return [str(path) for path in files if not path.exists()]


def api_key_env_for_provider(provider: str) -> str:
    if provider == "openai":
        return "OPENAI_API_KEY"
    if provider == "gemini":
        return "GEMINI_API_KEY"
    if provider == "cohere":
        return "COHERE_API_KEY"
    if provider == "anthropic":
        return "ANTHROPIC_API_KEY"
    raise ValueError(f"Unsupported provider: {provider}")


def run_single_call(
    *,
    run_id: str,
    provider: str,
    model_name: str,
    prompt_template_version: str,
    temperature: float,
    max_tokens: int,
    api_key: str,
    pause_ms: int,
    rate_limiter: RateLimiter | None,
    job: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], str]:
    t0 = time.perf_counter()
    error: str | None = job.get("skip_error")
    response_text = ""
    model_version = model_name

    if error is None:
        max_attempts = 3 if provider in {"cohere", "anthropic"} else 1
        for attempt_idx in range(max_attempts):
            try:
                if pause_ms > 0:
                    time.sleep(pause_ms / 1000)
                if rate_limiter is not None:
                    rate_limiter.wait_for_slot()
                response_text, model_version = call_model(
                    provider=provider,
                    api_key=api_key,
                    model=model_name,
                    prompt=job["prompt_text"],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                error = None
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                error = f"HTTP {exc.code}: {body}"
                if provider in {"cohere", "anthropic"} and exc.code == 429 and attempt_idx < (max_attempts - 1):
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
    timestamp_utc = now_utc_iso()
    generation_record: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "model_name": model_name,
        "model_provider": provider,
        "model_version": model_version,
        "prompt_template_version": prompt_template_version,
        "task_id": job["task_id"],
        "item_id": job["item_id"],
        "source_language": job["source_language"],
        "target_language": job["target_language"],
        "prompt_text": job["prompt_text"],
        "response_text": response_text,
        "latency_ms": latency_ms,
        "language_name": job["language_name"],
        "language_rank": job["language_rank"],
        "language_wikidata_id": job["language_wikidata_id"],
        "error": error,
    }
    metrics_record: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "task_id": job["task_id"],
        "item_id": job["item_id"],
        "source_language": job["source_language"],
        "target_language": job["target_language"],
        "model_name": model_name,
        "model_provider": provider,
        "correctness": None,
        "fluency": None,
        "language_fidelity": None,
        "hallucination": None,
        "code_switching": None,
        "refusal": None,
        "unsafe_content": None,
        "error": error,
    }
    status_state = "ok" if error is None else ("skipped" if job.get("skip_error") else "error")
    status_text = f"{job['task_id']} :: {job['language_name']} :: {status_state}"
    return generation_record, metrics_record, status_text


def main() -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    missing = ensure_required_files(REQUIRED_FILES)
    if missing:
        print("Missing required files:")
        for path in missing:
            print(f"- {path}")
        return 1

    provider = args.provider.strip().lower()
    if args.max_concurrency < 1:
        print("--max-concurrency must be >= 1.")
        return 4
    if provider == "cohere" and args.cohere_max_calls_per_minute <= 0:
        print("--cohere-max-calls-per-minute must be > 0.")
        return 5
    if provider == "anthropic" and args.anthropic_max_calls_per_minute <= 0:
        print("--anthropic-max-calls-per-minute must be > 0.")
        return 5

    api_key_env = api_key_env_for_provider(provider)
    api_key = os.getenv(api_key_env, "").strip()
    if not api_key:
        print(f"{api_key_env} is not set.")
        return 2

    rate_limiter: RateLimiter | None = None
    if provider == "cohere":
        rate_limiter = RateLimiter(args.cohere_max_calls_per_minute)
        interval = 60.0 / args.cohere_max_calls_per_minute
        print(f"Cohere rate limit pacing enabled: {args.cohere_max_calls_per_minute:g} calls/min (~{interval:.2f}s between call starts).")
    if provider == "anthropic":
        rate_limiter = RateLimiter(args.anthropic_max_calls_per_minute)
        interval = 60.0 / args.anthropic_max_calls_per_minute
        print(f"Anthropic rate limit pacing enabled: {args.anthropic_max_calls_per_minute:g} calls/min (~{interval:.2f}s between call starts).")

    templates_document = load_templates_document(args.templates)
    templates_payload = templates_document.get("templates")
    if not isinstance(templates_payload, dict):
        print("Invalid templates file: missing 'templates' mapping.")
        return 6
    templates, translated_templates = split_template_groups(templates_payload)
    available_base_task_ids = discover_base_task_ids(templates)
    selected_task_ids = available_base_task_ids
    if args.tasks.strip():
        requested = [task.strip() for task in args.tasks.split(",") if task.strip()]
        invalid = sorted(task for task in requested if task not in available_base_task_ids)
        if invalid:
            print(f"Unknown task IDs in --tasks: {', '.join(invalid)}")
            print(f"Available base task IDs: {', '.join(available_base_task_ids)}")
            return 7
        selected_task_ids = requested

    translated_codes: set[str] = set()
    for group in translated_templates.values():
        translated_codes.update(group.keys())
    iso3_to_code, iso1_to_code = build_language_code_maps(translated_codes)
    languages = load_languages(args.language_csv, args.top_n)

    jobs = build_jobs(
        languages=languages,
        templates=templates,
        translated_templates=translated_templates,
        iso3_to_code=iso3_to_code,
        iso1_to_code=iso1_to_code,
        seed=args.seed,
        selected_task_ids=selected_task_ids,
    )
    total_calls = len(jobs)

    run_id = create_run_id()
    started_at = now_utc_iso()
    model_slug = slugify(args.model)
    filename = f"{run_id}__{model_slug}.jsonl"
    generations_path = args.results_dir / "generations" / provider / model_slug / filename
    metrics_path = args.results_dir / "metrics" / provider / model_slug / filename
    generations_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    prompt_template_version = str(templates_document.get("version", "0.1"))
    with generations_path.open("w", encoding="utf-8") as gen_handle, metrics_path.open("w", encoding="utf-8") as metrics_handle:
        if args.max_concurrency == 1:
            for idx, job in enumerate(jobs, start=1):
                generation_record, metrics_record, status_text = run_single_call(
                    run_id=run_id,
                    provider=provider,
                    model_name=args.model,
                    prompt_template_version=prompt_template_version,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    api_key=api_key,
                    pause_ms=args.pause_ms,
                    rate_limiter=rate_limiter,
                    job=job,
                )
                gen_handle.write(json.dumps(generation_record, ensure_ascii=False) + "\n")
                metrics_handle.write(json.dumps(metrics_record, ensure_ascii=False) + "\n")
                print(f"[{idx}/{total_calls}] {status_text}")
        else:
            print(f"Running with max concurrency: {args.max_concurrency}")
            completed = 0
            with ThreadPoolExecutor(max_workers=args.max_concurrency) as executor:
                futures = [
                    executor.submit(
                        run_single_call,
                        run_id=run_id,
                        provider=provider,
                        model_name=args.model,
                        prompt_template_version=prompt_template_version,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        api_key=api_key,
                        pause_ms=args.pause_ms,
                        rate_limiter=rate_limiter,
                        job=job,
                    )
                    for job in jobs
                ]
                for future in as_completed(futures):
                    generation_record, metrics_record, status_text = future.result()
                    gen_handle.write(json.dumps(generation_record, ensure_ascii=False) + "\n")
                    metrics_handle.write(json.dumps(metrics_record, ensure_ascii=False) + "\n")
                    completed += 1
                    print(f"[{completed}/{total_calls}] {status_text}")

    print(f"Run completed: {run_id}")
    print(f"Started at: {started_at}")
    print(f"Generations: {generations_path}")
    print(f"Metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
