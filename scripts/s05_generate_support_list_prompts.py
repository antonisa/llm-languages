#!/usr/bin/env python3
"""Generate diverse prompts for self-declared language-support probing."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_OUT_PATH = ROOT / "prompts" / "supported_language_list_prompts.jsonl"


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--provider", choices=["openai"], default="openai")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--max-attempts", type=int, default=5)
    return parser.parse_args()


def call_openai(api_key: str, model: str, prompt: str, temperature: float = 0.7) -> str:
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": 2200,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You create evaluation prompts. Return strict JSON only, with key 'prompts' containing "
                    "an array of objects."
                ),
            },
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
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def normalize_prompt_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", "", text)
    return text.strip()


def extract_prompt_items(raw: str) -> list[dict[str, str]]:
    payload = json.loads(raw)
    prompts = payload.get("prompts") if isinstance(payload, dict) else None
    if not isinstance(prompts, list):
        raise ValueError("Expected JSON object with 'prompts' array")

    out: list[dict[str, str]] = []
    for idx, item in enumerate(prompts):
        if not isinstance(item, dict):
            continue
        prompt_text = str(item.get("prompt_text") or "").strip()
        style = str(item.get("style") or "scenario").strip().lower() or "scenario"
        prompt_id = str(item.get("prompt_id") or f"raw_{idx+1}").strip()
        if not prompt_text:
            continue
        out.append({"prompt_id": prompt_id, "prompt_text": prompt_text, "style": style})
    return out


def build_generation_instruction(needed: int, seed: int) -> str:
    return (
        f"Generate {needed} unique user prompts to ask an LLM for a complete list of supported languages, "
        "including ISO codes. Mix direct prompts and realistic scenarios (product planning, localization, "
        "procurement, compliance, deployment). Keep prompts concise and natural. Do not ask for explanation-heavy "
        "answers. Prefer prompts that ask for structured JSON output. "
        "Ensure diversity in wording and intent.\n\n"
        "Return strict JSON only as:\n"
        "{\n"
        '  "prompts": [\n'
        "    {\"prompt_id\": \"...\", \"prompt_text\": \"...\", \"style\": \"direct|paraphrase|scenario\"}\n"
        "  ]\n"
        "}\n"
        f"Seed hint: {seed}."
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args()

    if args.count < 1:
        print("--count must be >= 1")
        return 2

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("OPENAI_API_KEY is not set.")
        return 2

    collected: list[dict[str, str]] = []
    seen: set[str] = set()

    for attempt in range(args.max_attempts):
        needed = max(args.count * 2, args.count - len(collected) + 5)
        instruction = build_generation_instruction(needed=needed, seed=args.seed + attempt)
        try:
            raw = call_openai(api_key=api_key, model=args.model, prompt=instruction)
            items = extract_prompt_items(raw)
        except (urllib.error.URLError, urllib.error.HTTPError, ValueError, json.JSONDecodeError) as exc:
            print(f"Attempt {attempt + 1}/{args.max_attempts} failed: {exc}")
            continue

        for item in items:
            norm = normalize_prompt_text(item["prompt_text"])
            if not norm or norm in seen:
                continue
            seen.add(norm)
            collected.append(item)
            if len(collected) >= args.count:
                break
        if len(collected) >= args.count:
            break

    if len(collected) < args.count:
        print(f"Could only collect {len(collected)} unique prompts out of requested {args.count}.")
        return 3

    final_rows: list[dict[str, Any]] = []
    generated_at = now_utc_iso()
    for i, item in enumerate(collected[: args.count], start=1):
        final_rows.append(
            {
                "prompt_id": f"support_list_prompt_{i:03d}",
                "prompt_text": item["prompt_text"].strip(),
                "style": item["style"],
                "generated_by_provider": "openai",
                "generated_by_model": args.model,
                "generated_at_utc": generated_at,
                "seed": args.seed,
            }
        )

    write_jsonl(args.out, final_rows)
    print(f"Wrote {len(final_rows)} prompts to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
