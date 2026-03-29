#!/usr/bin/env python3
"""Submit full replacement experiment batches for Anthropic/OpenAI models."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from scripts.s03_run_probe import load_dotenv
    from scripts.s06_run_supported_language_probe import build_probe_prompt
except ImportError:  # pragma: no cover
    from s03_run_probe import load_dotenv  # type: ignore
    from s06_run_supported_language_probe import build_probe_prompt  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BATCH_ROOT = RESULTS / "batch_submissions"

OPENAI_FILE_URL = "https://api.openai.com/v1/files"
OPENAI_BATCH_URL = "https://api.openai.com/v1/batches"
ANTHROPIC_BATCH_URL = "https://api.anthropic.com/v1/messages/batches"


def now_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit-anthropic", action="store_true")
    parser.add_argument("--submit-openai", action="store_true")
    parser.add_argument("--anthropic-primary", default="claude-opus-4-6")
    parser.add_argument("--anthropic-fallback", default="claude-sonnet-4-6")
    parser.add_argument("--openai-primary", default="gpt-5.4")
    parser.add_argument("--openai-fallback", default="gpt-5.4-mini")
    parser.add_argument("--support-max-tokens", type=int, default=8192)
    parser.add_argument("--partb-max-tokens", type=int, default=2048)
    parser.add_argument("--polywrite-max-tokens", type=int, default=2048)
    parser.add_argument("--skip-support-raw", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def unique_rows_by_task_item(path: Path, task_filter: set[str] | None = None) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        task_id = str(row.get("task_id") or "").strip()
        item_id = str(row.get("item_id") or "").strip()
        if task_filter and task_id not in task_filter:
            continue
        if not task_id or not item_id:
            continue
        key = (task_id, item_id)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def load_support_prompts() -> list[dict[str, str]]:
    prompts_path = ROOT / "prompts" / "supported_language_list_prompts.jsonl"
    prompts: list[dict[str, str]] = []
    with prompts_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            prompts.append(
                {
                    "prompt_id": str(row.get("prompt_id") or ""),
                    "prompt_style": str(row.get("prompt_style") or ""),
                    "prompt_schema_version": str(row.get("prompt_schema_version") or ""),
                    "prompt_text": str(row.get("prompt_text") or ""),
                }
            )
    return prompts


def openai_headers(api_key: str, *, json_body: bool = True) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {api_key}"}
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


def anthropic_headers(api_key: str) -> dict[str, str]:
    return {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }


def http_json(url: str, *, method: str, headers: dict[str, str], body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = exc.read().decode("utf-8")
        try:
            parsed = json.loads(payload)
        except Exception:
            parsed = {"raw_error": payload}
        return exc.code, parsed


def openai_upload_batch_file(api_key: str, lines: list[str]) -> tuple[int, dict[str, Any]]:
    boundary = "----codex" + uuid.uuid4().hex
    parts: list[bytes] = []

    def add(name: str, value: str | bytes, *, filename: str | None = None, ctype: str | None = None) -> None:
        parts.append(f"--{boundary}\r\n".encode())
        dispo = f'Content-Disposition: form-data; name="{name}"'
        if filename:
            dispo += f'; filename="{filename}"'
        parts.append((dispo + "\r\n").encode())
        if ctype:
            parts.append((f"Content-Type: {ctype}\r\n").encode())
        parts.append(b"\r\n")
        parts.append(value.encode("utf-8") if isinstance(value, str) else value)
        parts.append(b"\r\n")

    add("purpose", "batch")
    add("file", "".join(lines), filename="requests.jsonl", ctype="application/jsonl")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        OPENAI_FILE_URL,
        data=b"".join(parts),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = exc.read().decode("utf-8")
        try:
            parsed = json.loads(payload)
        except Exception:
            parsed = {"raw_error": payload}
        return exc.code, parsed


def openai_completion_limit_field(model: str) -> str:
    if model.startswith("gpt-5"):
        return "max_completion_tokens"
    return "max_tokens"


def build_openai_support_requests(model: str, max_tokens: int) -> tuple[list[str], list[dict[str, Any]]]:
    prompts = load_support_prompts()
    lines: list[str] = []
    meta: list[dict[str, Any]] = []
    token_field = openai_completion_limit_field(model)
    for row in prompts:
        prompt_text_full = build_probe_prompt(row["prompt_text"])
        custom_id = row["prompt_id"]
        request_obj = {
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": model,
                "temperature": 0.0,
                token_field: max_tokens,
                "messages": [
                    {"role": "system", "content": "You are a careful assistant. Return strict JSON only."},
                    {"role": "user", "content": prompt_text_full},
                ],
                "response_format": {"type": "json_object"},
            },
        }
        lines.append(json.dumps(request_obj, ensure_ascii=False) + "\n")
        meta.append(
            {
                "custom_id": custom_id,
                "probe_type": "support_language_probe",
                "prompt_id": row["prompt_id"],
                "prompt_style": row["prompt_style"],
                "prompt_schema_version": row["prompt_schema_version"],
                "prompt_text": row["prompt_text"],
                "prompt_text_full": prompt_text_full,
            }
        )
    return lines, meta


def build_anthropic_support_requests(model: str, max_tokens: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prompts = load_support_prompts()
    requests: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for row in prompts:
        prompt_text_full = build_probe_prompt(row["prompt_text"])
        custom_id = row["prompt_id"]
        requests.append(
            {
                "custom_id": custom_id,
                "params": {
                    "model": model,
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "system": "Return strict JSON only.",
                    "messages": [{"role": "user", "content": prompt_text_full}],
                },
            }
        )
        meta.append(
            {
                "custom_id": custom_id,
                "probe_type": "support_language_probe",
                "prompt_id": row["prompt_id"],
                "prompt_style": row["prompt_style"],
                "prompt_schema_version": row["prompt_schema_version"],
                "prompt_text": row["prompt_text"],
                "prompt_text_full": prompt_text_full,
            }
        )
    return requests, meta


def infer_system_prompt_for_task(task_id: str) -> str | None:
    if task_id in {"polywrite", "polywrite_translated"}:
        return None
    return "You are a careful multilingual assistant."


def build_openai_replay_requests(template_path: Path, model: str, max_tokens: int, task_filter: set[str] | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    rows = unique_rows_by_task_item(template_path, task_filter=task_filter)
    lines: list[str] = []
    meta: list[dict[str, Any]] = []
    token_field = openai_completion_limit_field(model)
    for row in rows:
        prompt = str(row.get("prompt_text_full") or row.get("prompt_text") or "")
        task_id = str(row.get("task_id") or "")
        messages = [{"role": "user", "content": prompt}]
        system_prompt = infer_system_prompt_for_task(task_id)
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})
        request_obj = {
            "custom_id": short_custom_id(task_id, str(row["item_id"])),
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": model,
                "temperature": 0.0,
                token_field: max_tokens,
                "messages": messages,
            },
        }
        lines.append(json.dumps(request_obj, ensure_ascii=False) + "\n")
        meta.append(row)
    return lines, meta


def build_anthropic_replay_requests(template_path: Path, model: str, max_tokens: int, task_filter: set[str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = unique_rows_by_task_item(template_path, task_filter=task_filter)
    requests: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for row in rows:
        prompt = str(row.get("prompt_text_full") or row.get("prompt_text") or "")
        task_id = str(row.get("task_id") or "")
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
        }
        system_prompt = infer_system_prompt_for_task(task_id)
        if system_prompt:
            payload["system"] = system_prompt
        requests.append({"custom_id": short_custom_id(task_id, str(row["item_id"])), "params": payload})
        meta.append(row)
    return requests, meta


def manifest_dir(provider: str, model: str) -> Path:
    return BATCH_ROOT / provider / slugify(model) / now_stamp()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def submit_openai_batch(api_key: str, *, model: str, name: str, lines: list[str], meta_rows: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    write_jsonl(out_dir / f"{name}.requests.jsonl", lines)
    write_csv(out_dir / f"{name}.meta.csv", meta_rows)
    status, file_data = openai_upload_batch_file(api_key, lines)
    manifest: dict[str, Any] = {"name": name, "provider": "openai", "model": model, "file_status": status, "file_data": file_data}
    if status == 200:
        batch_status, batch_data = http_json(
            OPENAI_BATCH_URL,
            method="POST",
            headers=openai_headers(api_key),
            body={"input_file_id": file_data["id"], "endpoint": "/v1/chat/completions", "completion_window": "24h"},
        )
        manifest["batch_status"] = batch_status
        manifest["batch_data"] = batch_data
    write_json(out_dir / f"{name}.manifest.json", manifest)
    return manifest


def submit_anthropic_batch(api_key: str, *, model: str, name: str, requests: list[dict[str, Any]], meta_rows: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    write_json(out_dir / f"{name}.requests.json", {"requests": requests})
    write_csv(out_dir / f"{name}.meta.csv", meta_rows)
    status, data = http_json(
        ANTHROPIC_BATCH_URL,
        method="POST",
        headers=anthropic_headers(api_key),
        body={"requests": requests},
    )
    manifest = {"name": name, "provider": "anthropic", "model": model, "status": status, "data": data}
    write_json(out_dir / f"{name}.manifest.json", manifest)
    return manifest


def submit_suite(provider: str, primary_model: str, fallback_model: str, *, support_max_tokens: int, partb_max_tokens: int, polywrite_max_tokens: int, skip_support_raw: bool = False) -> list[dict[str, Any]]:
    key_name = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
    api_key = os.getenv(key_name, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing {key_name}")

    base_model = "gpt-4.1-mini" if provider == "openai" else "claude-haiku-4-5"
    out_dir = manifest_dir(provider, primary_model)
    manifests: list[dict[str, Any]] = []
    active_model = primary_model

    families: list[tuple[str, Path | None, int, set[str] | None]] = []
    if not skip_support_raw:
        families.append(("figure1_support_raw", None, support_max_tokens, None))
    for rep in range(1, 6):
        families.append(
            (
                f"figure2_partb_r{rep}",
                ROOT / "results" / "generations" / "figure2_partb_full203_effective" / provider / base_model / f"{'partb_temp07_full203_effective' if provider == 'openai' else 'partb_temp07_full203_effective'}_r{rep}__{base_model}.jsonl",
                partb_max_tokens,
                None,
            )
        )
    for rep in range(1, 6):
        family_name = "polywrite500_temp07_openai_20260326" if provider == "openai" else "polywrite500_temp07_anthropic_20260326"
        families.append(
            (
                f"figure34_polywrite_r{rep}",
                ROOT / "results" / "generations" / "figure3_4_polywrite_translated_effective" / provider / base_model / f"{family_name}_r{rep}__{base_model}.jsonl",
                polywrite_max_tokens,
                {"polywrite_translated"},
            )
        )

    for family_name, template_path, max_tokens, task_filter in families:
        if template_path is None:
            if provider == "openai":
                lines, meta = build_openai_support_requests(active_model, max_tokens)
                manifest = submit_openai_batch(api_key, model=active_model, name=family_name, lines=lines, meta_rows=meta, out_dir=out_dir)
            else:
                reqs, meta = build_anthropic_support_requests(active_model, max_tokens)
                manifest = submit_anthropic_batch(api_key, model=active_model, name=family_name, requests=reqs, meta_rows=meta, out_dir=out_dir)
        else:
            if provider == "openai":
                lines, meta = build_openai_replay_requests(template_path, active_model, max_tokens, task_filter=task_filter)
                manifest = submit_openai_batch(api_key, model=active_model, name=family_name, lines=lines, meta_rows=meta, out_dir=out_dir)
            else:
                reqs, meta = build_anthropic_replay_requests(template_path, active_model, max_tokens, task_filter=task_filter)
                manifest = submit_anthropic_batch(api_key, model=active_model, name=family_name, requests=reqs, meta_rows=meta, out_dir=out_dir)

        manifests.append(manifest)
        status = manifest.get("batch_status", manifest.get("status"))
        if status == 429 and active_model == primary_model:
            active_model = fallback_model
        elif isinstance(status, int) and 400 <= status < 600 and status != 429:
            break

    write_json(out_dir / "submission_manifest.json", {"provider": provider, "primary_model": primary_model, "fallback_model": fallback_model, "submitted_at_utc": now_stamp(), "batches": manifests})
    return manifests


def main() -> int:
    args = parse_args()
    load_dotenv(ROOT / ".env")
    if not args.submit_anthropic and not args.submit_openai:
        args.submit_anthropic = True
        args.submit_openai = True

    if args.submit_anthropic:
        manifests = submit_suite(
            "anthropic",
            args.anthropic_primary,
            args.anthropic_fallback,
            support_max_tokens=args.support_max_tokens,
            partb_max_tokens=args.partb_max_tokens,
            polywrite_max_tokens=args.polywrite_max_tokens,
            skip_support_raw=args.skip_support_raw,
        )
        print(json.dumps({"anthropic": manifests}, ensure_ascii=False, indent=2))

    if args.submit_openai:
        manifests = submit_suite(
            "openai",
            args.openai_primary,
            args.openai_fallback,
            support_max_tokens=args.support_max_tokens,
            partb_max_tokens=args.partb_max_tokens,
            polywrite_max_tokens=args.polywrite_max_tokens,
            skip_support_raw=args.skip_support_raw,
        )
        print(json.dumps({"openai": manifests}, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
