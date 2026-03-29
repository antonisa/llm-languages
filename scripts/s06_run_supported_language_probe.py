#!/usr/bin/env python3
"""Run support-list prompts against configured models and save raw outputs."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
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
    from scripts.s03_run_probe import (
        call_huggingface_with_metadata,
        call_huggingface,
        env_flag,
        hf_cache_dir_default,
        hf_default_model,
        hf_offload_dir_default,
    )
except ImportError:  # pragma: no cover
    from s03_run_probe import (  # type: ignore
        call_huggingface_with_metadata,
        call_huggingface,
        env_flag,
        hf_cache_dir_default,
        hf_default_model,
        hf_offload_dir_default,
    )

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS = ROOT / "prompts" / "supported_language_list_prompts.jsonl"
DEFAULT_RESULTS = ROOT / "results"
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
GEMINI_API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
COHERE_API_URL = "https://api.cohere.com/v2/chat"
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
SUPPORT_PROBE_SCHEMA_VERSION = "v1_language_name_iso"
SUPPORT_PROBE_RESPONSE_INSTRUCTION = (
    "Return STRICT JSON only. Do not use markdown fences. Minify the JSON onto a single line. Use this schema:\n"
    "{\n"
    '  "languages": [\n'
    '    {\n'
    '      "language_name": "...",\n'
    '      "iso_code": "..."\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "If you are unsure about a language or ISO code, omit it instead of guessing."
)
DEFAULT_RESULTS_SUBDIR = "support_language_probe"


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


def now_utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def create_run_id() -> str:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{ts}_{uuid.uuid4().hex[:8]}"


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug.strip("._-") or "unknown_model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts-file", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--providers", default="openai,gemini,cohere,anthropic")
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
    parser.add_argument("--results-subdir", default=DEFAULT_RESULTS_SUBDIR, help="Subdirectory under results/generations for claim outputs.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--pause-ms", type=int, default=0)
    parser.add_argument("--gemini-max-calls-per-minute", type=float, default=8.0)
    parser.add_argument("--cohere-max-calls-per-minute", type=float, default=20.0)
    parser.add_argument("--anthropic-max-calls-per-minute", type=float, default=60.0)
    parser.add_argument("--hf-dtype", choices=["auto", "float16", "bfloat16", "float32"], default=os.getenv("HF_DTYPE", "auto"))
    parser.add_argument("--hf-device-map", default=os.getenv("HF_DEVICE_MAP", "auto"))
    parser.add_argument("--hf-load-in-8bit", action="store_true", default=env_flag("HF_LOAD_IN_8BIT", default=False))
    parser.add_argument("--hf-enable-cpu-offload", action="store_true", default=env_flag("HF_ENABLE_CPU_OFFLOAD", default=False))
    parser.add_argument("--hf-cache-dir", default=hf_cache_dir_default())
    parser.add_argument("--hf-offload-dir", default=hf_offload_dir_default())
    parser.add_argument("--hf-gpu-max-memory", default=os.getenv("HF_GPU_MAX_MEMORY", "10GiB"))
    parser.add_argument("--hf-cpu-max-memory", default=os.getenv("HF_CPU_MAX_MEMORY", "64GiB"))
    return parser.parse_args()


def build_probe_prompt(prompt_text: str) -> str:
    prompt_text = str(prompt_text or "").strip()
    return f"{prompt_text}\n\n{SUPPORT_PROBE_RESPONSE_INSTRUCTION}".strip()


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


def call_openai(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> tuple[str, str, dict[str, Any]]:
    token_field = "max_completion_tokens" if str(model).startswith("gpt-5") else "max_tokens"
    payload = {
        "model": model,
        "temperature": temperature,
        token_field: max_tokens,
        "messages": [
            {
                "role": "system",
                "content": "You are a careful assistant. Return strict JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    payload["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        OPENAI_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        response_payload = json.loads(resp.read().decode("utf-8"))
    choice = (response_payload.get("choices") or [{}])[0]
    finish_reason = str(choice.get("finish_reason") or "")
    meta = {
        "finish_reason": finish_reason,
        "stop_reason": finish_reason,
        "stop_sequence": "",
        "generated_token_count": "",
    }
    return response_payload["choices"][0]["message"]["content"], response_payload.get("model", model), meta


def call_gemini(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    schema: dict[str, Any] | None = None,
    system_instruction: str | None = "Return strict JSON only.",
) -> tuple[str, str, dict[str, Any]]:
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    if system_instruction:
        payload["systemInstruction"] = {
            "role": "system",
            "parts": [{"text": system_instruction}],
        }
    payload["generationConfig"]["responseMimeType"] = "application/json"
    if schema is not None:
        payload["generationConfig"]["responseSchema"] = sanitize_gemini_schema(schema)
    if "3.1-" not in model.lower():
        payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}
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
    finish_reason = ""
    if candidates and isinstance(candidates[0], dict):
        finish_reason = str(candidates[0].get("finishReason") or "")
    if not finish_reason:
        prompt_feedback = response_payload.get("promptFeedback") or {}
        finish_reason = str(prompt_feedback.get("blockReason") or "")
    meta = {
        "finish_reason": finish_reason,
        "stop_reason": finish_reason,
        "stop_sequence": "",
        "generated_token_count": "",
    }
    return message, response_payload.get("modelVersion", model), meta


def call_cohere(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> tuple[str, str, dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Return strict JSON only.",
            },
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
    finish_reason = str(
        response_payload.get("finish_reason")
        or message_payload.get("finish_reason")
        or ""
    )
    meta = {
        "finish_reason": finish_reason,
        "stop_reason": finish_reason,
        "stop_sequence": "",
        "generated_token_count": "",
    }
    return message, str(response_payload.get("model") or model), meta


def call_anthropic(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> tuple[str, str, dict[str, Any]]:
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": "Return strict JSON only.",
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
    stop_reason = str(response_payload.get("stop_reason") or "")
    stop_sequence = str(response_payload.get("stop_sequence") or "")
    meta = {
        "finish_reason": stop_reason,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "generated_token_count": "",
    }
    return extract_anthropic_text(response_payload), str(response_payload.get("model") or model), meta


def call_together(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    *,
    schema: dict[str, Any] | None = None,
    schema_name: str = "language_support",
    system_instruction: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    try:
        from together import Together  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Missing Python dependency 'together'. Install it in the active environment.") from exc

    if schema is None:
        schema = {
            "type": "object",
            "properties": {
                "languages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "language_name": {"type": "string"},
                            "iso_code": {"type": "string"},
                        },
                        "required": ["language_name", "iso_code"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["languages"],
            "additionalProperties": False,
        }
    if system_instruction is None:
        system_instruction = "Return only JSON. Follow this schema exactly and do not add commentary: "
    client = Together(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning={"enabled": False},
        messages=[
            {
                "role": "system",
                "content": system_instruction + json.dumps(schema, ensure_ascii=False),
            },
            {"role": "user", "content": prompt},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": schema,
            },
        },
    )
    choice = (response.choices or [None])[0]
    message_obj = getattr(choice, "message", None) if choice is not None else None
    message = str(getattr(message_obj, "content", "") or "").strip()
    finish_reason = str(getattr(choice, "finish_reason", "") or "")
    meta = {
        "finish_reason": finish_reason,
        "stop_reason": finish_reason,
        "stop_sequence": "",
        "generated_token_count": "",
    }
    return message, str(getattr(response, "model", None) or model), meta


def call_model(
    provider: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    hf_options: dict[str, Any] | None = None,
    gemini_schema: dict[str, Any] | None = None,
    gemini_system_instruction: str | None = None,
    together_schema: dict[str, Any] | None = None,
    together_schema_name: str = "language_support",
    together_system_instruction: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    if provider == "openai":
        return call_openai(api_key, model, prompt, temperature, max_tokens)
    if provider == "gemini":
        return call_gemini(
            api_key,
            model,
            prompt,
            temperature,
            max_tokens,
            schema=gemini_schema,
            system_instruction=gemini_system_instruction,
        )
    if provider == "cohere":
        return call_cohere(api_key, model, prompt, temperature, max_tokens)
    if provider == "anthropic":
        return call_anthropic(api_key, model, prompt, temperature, max_tokens)
    if provider == "together":
        return call_together(
            api_key,
            model,
            prompt,
            temperature,
            max_tokens,
            schema=together_schema,
            schema_name=together_schema_name,
            system_instruction=together_system_instruction,
        )
    if provider == "huggingface":
        return call_huggingface_with_metadata(api_key, model, prompt, temperature, max_tokens, hf_options)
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


def api_key_env_for_provider(provider: str) -> str:
    if provider == "openai":
        return "OPENAI_API_KEY"
    if provider == "gemini":
        return "GEMINI_API_KEY"
    if provider == "cohere":
        return "COHERE_API_KEY"
    if provider == "anthropic":
        return "ANTHROPIC_API_KEY"
    if provider == "together":
        return "TOGETHER_API_KEY"
    if provider == "huggingface":
        return "HF_TOKEN"
    raise ValueError(f"Unsupported provider: {provider}")


def model_for_provider(provider: str, args: argparse.Namespace) -> str:
    if provider == "openai":
        return args.openai_model
    if provider == "gemini":
        return args.gemini_model
    if provider == "cohere":
        return args.cohere_model
    if provider == "anthropic":
        return args.anthropic_model
    if provider == "together":
        return args.together_model
    if provider == "huggingface":
        return args.huggingface_model
    raise ValueError(f"Unsupported provider: {provider}")


def load_prompts(path: Path) -> list[dict[str, str]]:
    prompts: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt_id = str(row.get("prompt_id") or "").strip()
            prompt_text = str(row.get("prompt_text") or "").strip()
            style = str(row.get("style") or "unknown").strip()
            if not prompt_id or not prompt_text:
                continue
            prompts.append({"prompt_id": prompt_id, "prompt_text": prompt_text, "style": style})
    return prompts


def append_jsonl_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def should_retry_http(provider: str, status_code: int) -> bool:
    if provider not in {"cohere", "gemini", "anthropic"}:
        return False
    return status_code == 429 or 500 <= status_code < 600


def sanitize_gemini_schema(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key == "additionalProperties":
                continue
            out[key] = sanitize_gemini_schema(item)
        return out
    if isinstance(value, list):
        return [sanitize_gemini_schema(item) for item in value]
    return value


def support_probe_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "languages": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "language_name": {"type": "string"},
                        "iso_code": {"type": "string"},
                    },
                    "required": ["language_name", "iso_code"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["languages"],
        "additionalProperties": False,
    }


def run_single_call(
    *,
    run_id: str,
    provider: str,
    model_name: str,
    api_key: str,
    prompt_row: dict[str, str],
    pause_ms: int,
    rate_limiter: RateLimiter | None,
    temperature: float,
    max_tokens: int,
    hf_options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    t0 = time.perf_counter()
    rendered_prompt = build_probe_prompt(prompt_row["prompt_text"])
    response_text = ""
    error: str | None = None
    model_version = model_name
    response_meta: dict[str, Any] = {
        "finish_reason": "",
        "stop_reason": "",
        "stop_sequence": "",
        "generated_token_count": "",
    }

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
                prompt=rendered_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                hf_options=hf_options,
                gemini_schema=support_probe_schema() if provider == "gemini" else None,
                gemini_system_instruction="Return only JSON. Follow the requested schema exactly and do not add commentary."
                if provider == "gemini"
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
        "probe_type": "support_language_probe",
        "model_provider": provider,
        "model_name": model_name,
        "model_version": model_version,
        "prompt_id": prompt_row["prompt_id"],
        "prompt_style": prompt_row.get("style", "unknown"),
        "prompt_text": prompt_row["prompt_text"],
        "prompt_text_full": rendered_prompt,
        "prompt_schema_version": SUPPORT_PROBE_SCHEMA_VERSION,
        "response_text": response_text,
        "provider_finish_reason": response_meta.get("finish_reason", ""),
        "provider_stop_reason": response_meta.get("stop_reason", ""),
        "provider_stop_sequence": response_meta.get("stop_sequence", ""),
        "provider_generated_token_count": response_meta.get("generated_token_count", ""),
        "latency_ms": latency_ms,
        "error": error,
    }
    status_state = "ok" if error is None else "error"
    status_text = f"{provider}/{model_name} :: {prompt_row['prompt_id']} :: {status_state}"
    return record, status_text


def run_provider(args: argparse.Namespace, provider: str, prompts: list[dict[str, str]]) -> tuple[int, Path]:
    provider = provider.strip().lower()
    if provider not in {"openai", "gemini", "cohere", "anthropic", "together", "huggingface"}:
        print(f"Skipping unknown provider: {provider}")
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
            print("huggingface provider requires --max-concurrency 1 for the support probe.")
            return 0, Path()

    total = len(prompts)
    written = 0
    with out_path.open("w", encoding="utf-8") as handle:
        if args.max_concurrency == 1:
            for idx, prompt_row in enumerate(prompts, start=1):
                record, status_text = run_single_call(
                    run_id=run_id,
                    provider=provider,
                    model_name=model_name,
                    api_key=api_key,
                    prompt_row=prompt_row,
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
            print(f"Running {provider}/{model_name} with max concurrency: {args.max_concurrency}")
            with ThreadPoolExecutor(max_workers=args.max_concurrency) as executor:
                futures = [
                    executor.submit(
                        run_single_call,
                        run_id=run_id,
                        provider=provider,
                        model_name=model_name,
                        api_key=api_key,
                        prompt_row=prompt_row,
                        pause_ms=args.pause_ms,
                        rate_limiter=rate_limiter,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        hf_options=hf_options,
                    )
                    for prompt_row in prompts
                ]
                completed = 0
                for future in as_completed(futures):
                    record, status_text = future.result()
                    append_jsonl_record(handle, record)
                    written += 1
                    completed += 1
                    print(f"[{completed}/{total}] {status_text}")

    print(f"Completed {provider}/{model_name} :: run_id={run_id}")
    print(f"Output: {out_path}")
    return written, out_path


def main() -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args()

    if not args.prompts_file.exists():
        print(f"Prompts file not found: {args.prompts_file}")
        return 1
    if args.max_concurrency < 1:
        print("--max-concurrency must be >= 1")
        return 2

    prompts = load_prompts(args.prompts_file)
    if not prompts:
        print("No valid prompts found in prompts file.")
        return 3

    providers = [p.strip().lower() for p in args.providers.split(",") if p.strip()]
    if not providers:
        print("No providers selected.")
        return 4

    total_written = 0
    for provider in providers:
        written, _ = run_provider(args, provider, prompts)
        total_written += written

    print(f"Total records written: {total_written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
