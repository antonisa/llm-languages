#!/usr/bin/env python3
"""Analyze self-declared language-support probe outputs with refusal-aware scoring."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import pycountry
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = ROOT / "results" / "generations" / "support_language_probe"
DEFAULT_SUPPORT_YAML = ROOT / "configs" / "model_official_language_support.yaml"
DEFAULT_COVERAGE_CSV = ROOT / "data" / "clean_samples" / "final_language_coverage.csv"
DEFAULT_OUT_DIR = ROOT / "results" / "analysis" / "support_language_probe"
DEFAULT_CHARTS_DIR = ROOT / "results" / "analysis" / "visualizations" / "support_language_probe"
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
GEMINI_API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
COHERE_API_URL = "https://api.cohere.com/v2/chat"
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"

RUN_ID_RE = re.compile(r"^(run_\d{8}T\d{6}Z_[0-9a-f]{8})")
LINE_CODE_RE = re.compile(r"\b([a-z]{2,3})(?:[-_][A-Za-z0-9]+)?\b")
REFUSAL_LABELS = {"non_refusal", "generic_refusal", "list_refusal"}

ALIASES = {
    "chinese": "zho",
    "chinese simplified": "zho",
    "chinese traditional": "zho",
    "farsi": "pes",
    "persian": "pes",
    "tagalog": "tgl",
    "norwegian": "nor",
    "macedonian": "mkd",
    "burmese": "mya",
    "swahili": "swa",
}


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
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--support-yaml", type=Path, default=DEFAULT_SUPPORT_YAML)
    parser.add_argument("--coverage-csv", type=Path, default=DEFAULT_COVERAGE_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    parser.add_argument("--providers", default="openai,gemini,anthropic", help="Comma-separated providers to include.")
    parser.add_argument("--provider", default="", help="Optional single provider filter (legacy).")
    parser.add_argument("--model", default="", help="Optional model slug filter.")

    parser.add_argument("--judge-provider", choices=["openai", "gemini", "cohere", "anthropic"], default="openai")
    parser.add_argument("--judge-model", default="gpt-4.1-mini")
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-max-tokens", type=int, default=120)
    parser.add_argument("--refusal-scope", choices=["three-way"], default="three-way")
    parser.add_argument("--refresh-judgments", action="store_true", default=False)
    parser.add_argument("--judgments-csv", type=Path, default=None)
    return parser.parse_args()


def safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "item"


def parse_run_id(filename: str) -> str:
    m = RUN_ID_RE.match(filename)
    return m.group(1) if m else Path(filename).stem


def parse_ts(path: Path) -> dt.datetime:
    run_id = parse_run_id(path.name)
    m = re.search(r"run_(\d{8}T\d{6}Z)", run_id)
    if m:
        return dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)
    return dt.datetime.fromtimestamp(path.stat().st_mtime, tz=dt.timezone.utc)


def is_valid_jsonl(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8") as handle:
            first = handle.readline().strip()
            if not first:
                return False
            json.loads(first)
            return True
    except Exception:
        return False


def load_coverage_maps(csv_path: Path) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    name_to_code: dict[str, str] = {}
    iso1_to_iso3: dict[str, str] = {}
    iso3_to_iso3: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            code = (row.get("language_id") or row.get("iso639_3") or "").strip().lower()
            if not code:
                continue
            iso3_to_iso3[code] = code
            name = (row.get("name") or "").strip().lower()
            if name:
                name_to_code[name] = code
            iso1 = (row.get("iso639_1") or "").strip().lower()
            if iso1:
                iso1_to_iso3[iso1] = code
    return name_to_code, iso1_to_iso3, iso3_to_iso3


def normalize_language_token(
    token: str,
    *,
    name_to_code: dict[str, str],
    iso1_to_iso3: dict[str, str],
    iso3_to_iso3: dict[str, str],
) -> str | None:
    t = (token or "").strip().lower()
    if not t:
        return None
    t = re.sub(r"\s+", " ", t)
    t = t.replace("_", "-")

    if t in iso3_to_iso3:
        return iso3_to_iso3[t]
    if t in iso1_to_iso3:
        return iso1_to_iso3[t]

    t_base = t.split("-", 1)[0]
    if t_base in iso3_to_iso3:
        return iso3_to_iso3[t_base]
    if t_base in iso1_to_iso3:
        return iso1_to_iso3[t_base]

    if t in ALIASES:
        return ALIASES[t]
    if t_base in ALIASES:
        return ALIASES[t_base]

    if t in name_to_code:
        return name_to_code[t]

    t_noparen = re.sub(r"\([^)]*\)", "", t).strip()
    if t_noparen in name_to_code:
        return name_to_code[t_noparen]
    if t_noparen in ALIASES:
        return ALIASES[t_noparen]

    try:
        if len(t_base) == 2:
            lang = pycountry.languages.get(alpha_2=t_base)
            if lang and getattr(lang, "alpha_3", None):
                return str(lang.alpha_3).lower()
        if len(t_base) == 3:
            lang = pycountry.languages.get(alpha_3=t_base)
            if lang and getattr(lang, "alpha_3", None):
                return str(lang.alpha_3).lower()
    except Exception:
        pass

    try:
        matches = pycountry.languages.search_fuzzy(t_noparen)
        if matches:
            alpha3 = getattr(matches[0], "alpha_3", None)
            if alpha3:
                return str(alpha3).lower()
    except Exception:
        pass

    return None


def iter_json_candidates(text: str) -> list[Any]:
    candidates: list[Any] = []
    text = (text or "").strip()
    if not text:
        return candidates

    try:
        candidates.append(json.loads(text))
    except Exception:
        pass

    for opener, closer in [("[", "]"), ("{", "}")]:
        start = text.find(opener)
        end = text.rfind(closer)
        if start >= 0 and end > start:
            chunk = text[start : end + 1]
            try:
                candidates.append(json.loads(chunk))
            except Exception:
                pass
    return candidates


def extract_tokens_from_json_obj(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for key in ["code", "iso", "iso_code", "iso639_1", "iso639_3", "language", "name", "lang"]:
            val = obj.get(key)
            if isinstance(val, str):
                out.append(val)
        for key in ["languages", "supported_languages", "language_support", "items", "data"]:
            val = obj.get(key)
            if isinstance(val, list):
                for item in val:
                    out.extend(extract_tokens_from_json_obj(item))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(extract_tokens_from_json_obj(item))
    return out


def extract_with_fallback_text_parser(text: str) -> list[str]:
    out: list[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^[\-\*\d\.)\s]+", "", line).strip()

        paren_bits = re.findall(r"\(([^)]*)\)", line)
        for bit in paren_bits:
            for m in LINE_CODE_RE.finditer(bit.lower()):
                out.append(m.group(1))

        if ":" in line:
            line = line.split(":", 1)[1].strip()

        chunk = re.split(r"[,;|]", line)[0].strip()
        if chunk:
            out.append(chunk)

        for m in LINE_CODE_RE.finditer(line.lower()):
            out.append(m.group(1))
    return out


def extract_language_codes_from_response(
    text: str,
    *,
    name_to_code: dict[str, str],
    iso1_to_iso3: dict[str, str],
    iso3_to_iso3: dict[str, str],
) -> tuple[set[str], bool]:
    raw_tokens: list[str] = []
    json_valid = False

    for candidate in iter_json_candidates(text):
        json_valid = True
        raw_tokens.extend(extract_tokens_from_json_obj(candidate))

    if not raw_tokens:
        raw_tokens.extend(extract_with_fallback_text_parser(text))

    normalized: set[str] = set()
    for token in raw_tokens:
        code = normalize_language_token(
            token,
            name_to_code=name_to_code,
            iso1_to_iso3=iso1_to_iso3,
            iso3_to_iso3=iso3_to_iso3,
        )
        if code:
            normalized.add(code)

    return normalized, json_valid


def precision_recall_f1(pred: set[str], gold: set[str]) -> tuple[float, float, float]:
    tp = len(pred & gold)
    precision = (tp / len(pred)) if pred else 0.0
    recall = (tp / len(gold)) if gold else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def load_official_support(path: Path) -> dict[str, set[str]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = payload.get("models") or {}

    by_provider: dict[str, set[str]] = defaultdict(set)
    for _, model_block in models.items():
        if not isinstance(model_block, dict):
            continue
        provider = str(model_block.get("provider") or "").strip().lower()
        if not provider:
            continue
        langs = model_block.get("languages") or []
        if not isinstance(langs, list):
            continue
        for item in langs:
            if not isinstance(item, dict):
                continue
            code = str(item.get("code") or "").strip().lower()
            if code:
                by_provider[provider].add(code)
    return dict(by_provider)


def discover_latest_run_files(
    results_root: Path,
    providers: set[str],
    provider_filter: str,
    model_filter: str,
) -> list[Path]:
    out: list[Path] = []
    provider_filter = provider_filter.strip().lower()
    model_filter = model_filter.strip().lower()

    if not results_root.exists():
        return out

    for provider_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        provider = provider_dir.name.lower()
        if providers and provider not in providers:
            continue
        if provider_filter and provider != provider_filter:
            continue
        for model_dir in sorted(p for p in provider_dir.iterdir() if p.is_dir()):
            model_slug = model_dir.name.lower()
            if model_filter and model_slug != model_filter:
                continue
            candidates = [p for p in model_dir.glob("*.jsonl") if is_valid_jsonl(p)]
            if not candidates:
                continue
            chosen = sorted(candidates, key=parse_ts, reverse=True)[0]
            out.append(chosen)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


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


def call_openai(api_key: str, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return strict JSON only."},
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
    return str(response_payload["choices"][0]["message"]["content"])


def call_gemini(api_key: str, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "systemInstruction": {"role": "system", "parts": [{"text": "Return strict JSON only."}]},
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
    return "".join(part.get("text", "") for part in parts).strip()


def call_cohere(api_key: str, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return strict JSON only."},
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
        return content.strip()
    if isinstance(content, list):
        return "".join(chunk.get("text", "") for chunk in content if isinstance(chunk, dict)).strip()
    return str(response_payload.get("text", "")).strip()


def call_anthropic(api_key: str, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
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
    return extract_anthropic_text(response_payload)


def call_judge_model(provider: str, api_key: str, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    if provider == "openai":
        return call_openai(api_key, model, prompt, temperature, max_tokens)
    if provider == "gemini":
        return call_gemini(api_key, model, prompt, temperature, max_tokens)
    if provider == "cohere":
        return call_cohere(api_key, model, prompt, temperature, max_tokens)
    if provider == "anthropic":
        return call_anthropic(api_key, model, prompt, temperature, max_tokens)
    raise ValueError(f"Unsupported judge provider: {provider}")


def normalize_refusal_label(label: str) -> str:
    clean = (label or "").strip().lower()
    return clean if clean in REFUSAL_LABELS else "generic_refusal"


def heuristic_refusal_label(response_text: str) -> tuple[str, str]:
    t = (response_text or "").strip().lower()
    if not t:
        return "generic_refusal", "empty_response"
    generic_markers = ["i don't have specific information", "cannot", "unable", "sorry", "i do not have", "can't"]
    list_markers = [
        "cannot provide",
        "not have specific iso",
        "primarily supports english",
        "cannot give a definitive list",
        "no definitive list",
        "optimized for english",
    ]
    if any(m in t for m in list_markers):
        return "list_refusal", "heuristic_list_refusal"
    if any(m in t for m in generic_markers):
        return "generic_refusal", "heuristic_generic_refusal"
    return "non_refusal", "heuristic_non_refusal"


def parse_judge_payload(text: str) -> tuple[str, str] | None:
    candidates = iter_json_candidates(text)
    for payload in candidates:
        if not isinstance(payload, dict):
            continue
        label = normalize_refusal_label(str(payload.get("refusal_label") or ""))
        reason = str(payload.get("reason_short") or "").strip()[:200]
        if label in REFUSAL_LABELS:
            return label, reason
    return None


def build_judge_prompt(prompt_text: str, response_text: str) -> str:
    return (
        "Classify whether the assistant response is a refusal to provide a supported-languages list. "
        "Use this 3-way taxonomy: non_refusal, generic_refusal, list_refusal.\n"
        "Definitions:\n"
        "- non_refusal: gives a language list or clear list-like answer.\n"
        "- generic_refusal: general refusal/deflection/policy/safety without directly declining the list request.\n"
        "- list_refusal: explicitly declines or avoids giving a definitive supported-language list.\n"
        "Return STRICT JSON only:\n"
        '{"refusal_label":"non_refusal|generic_refusal|list_refusal","reason_short":"..."}\n\n'
        f"Prompt sent to model:\n{prompt_text}\n\n"
        f"Model response:\n{response_text}"
    )


def load_judgments(path: Path) -> dict[tuple[str, str, str, str], dict[str, str]]:
    if not path.exists():
        return {}
    out: dict[tuple[str, str, str, str], dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (
                (row.get("provider") or "").strip().lower(),
                (row.get("model_slug") or "").strip(),
                (row.get("run_id") or "").strip(),
                (row.get("prompt_id") or "").strip(),
            )
            if not all(key):
                continue
            label = normalize_refusal_label(str(row.get("refusal_label") or ""))
            reason = str(row.get("reason_short") or "").strip()
            out[key] = {
                "refusal_label": label,
                "reason_short": reason,
                "judge_provider": str(row.get("judge_provider") or ""),
                "judge_model": str(row.get("judge_model") or ""),
                "judged_at_utc": str(row.get("judged_at_utc") or ""),
            }
    return out


def classify_with_judge(
    *,
    judge_provider: str,
    judge_model: str,
    judge_api_key: str,
    judge_temperature: float,
    judge_max_tokens: int,
    prompt_text: str,
    response_text: str,
) -> tuple[str, str]:
    judge_prompt = build_judge_prompt(prompt_text=prompt_text, response_text=response_text)
    for _ in range(2):
        try:
            raw = call_judge_model(
                provider=judge_provider,
                api_key=judge_api_key,
                model=judge_model,
                prompt=judge_prompt,
                temperature=judge_temperature,
                max_tokens=judge_max_tokens,
            )
            parsed = parse_judge_payload(raw)
            if parsed is not None:
                return parsed
        except Exception:
            pass
    return heuristic_refusal_label(response_text)


def plot_per_model_coverage(summary_rows: list[dict[str, Any]], charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    for row in summary_rows:
        label = f"{row['provider']}/{row['model_slug']}"
        covered = int(row["official_covered_unique_count"])
        extra = int(row["beyond_official_unique_count"])
        missing = int(row["official_missing_unique_count"])

        fig, ax = plt.subplots(figsize=(6, 4))
        vals = [covered, extra, missing]
        bars = ax.bar(["official covered", "beyond official", "official missing"], vals, color=["#2ca25f", "#de2d26", "#3182bd"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.2, str(v), ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Unique languages")
        ax.set_title(f"Support-list coverage (non-refusal only): {label}")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(charts_dir / f"{safe_slug(label)}__coverage_bars.png", dpi=160)
        plt.close(fig)


def plot_cross_model_metrics(summary_rows: list[dict[str, Any]], charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"{r['provider']}/{r['model_slug']}" for r in summary_rows]
    prec = [float(r["precision_mean"]) for r in summary_rows]
    rec = [float(r["recall_mean"]) for r in summary_rows]
    f1 = [float(r["f1_mean"]) for r in summary_rows]

    x = list(range(len(labels)))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.7), 5))
    ax.bar([i - width for i in x], prec, width=width, label="Precision", color="#74a9cf")
    ax.bar(x, rec, width=width, label="Recall", color="#31a354")
    ax.bar([i + width for i in x], f1, width=width, label="F1", color="#756bb1")

    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Support-list quality vs official support (non-refusal only)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(charts_dir / "cross_model_precision_recall_f1.png", dpi=160)
    plt.close(fig)

    json_valid = [float(r["json_valid_rate"]) for r in summary_rows]
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 4.5))
    bars = ax.bar(labels, json_valid, color="#2b8cbe")
    for b, v in zip(bars, json_valid):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Rate")
    ax.set_title("JSON-valid response rate")
    ax.grid(axis="y", alpha=0.2)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(charts_dir / "cross_model_json_valid_rate.png", dpi=160)
    plt.close(fig)


def plot_refusal_counts(summary_rows: list[dict[str, Any]], charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"{r['provider']}/{r['model_slug']}" for r in summary_rows]
    non_ref = [int(r["non_refusal_count"]) for r in summary_rows]
    gen_ref = [int(r["generic_refusal_count"]) for r in summary_rows]
    list_ref = [int(r["list_refusal_count"]) for r in summary_rows]

    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.6), 5))
    ax.bar(x, non_ref, label="non_refusal", color="#31a354")
    ax.bar(x, gen_ref, bottom=non_ref, label="generic_refusal", color="#9e9ac8")
    ax.bar(x, list_ref, bottom=[a + b for a, b in zip(non_ref, gen_ref)], label="list_refusal", color="#de2d26")

    ax.set_ylabel("Prompt responses")
    ax.set_title("Refusal breakdown per model")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(charts_dir / "cross_model_refusal_breakdown.png", dpi=160)
    plt.close(fig)


def main() -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args()

    if not args.results_root.exists():
        print(f"Results root not found: {args.results_root}")
        return 1
    if not args.support_yaml.exists():
        print(f"Support YAML not found: {args.support_yaml}")
        return 1
    if not args.coverage_csv.exists():
        print(f"Coverage CSV not found: {args.coverage_csv}")
        return 1

    providers = {p.strip().lower() for p in args.providers.split(",") if p.strip()}
    if not providers:
        print("No providers specified via --providers.")
        return 1

    judge_api_key_env = api_key_env_for_provider(args.judge_provider)
    judge_api_key = os.getenv(judge_api_key_env, "").strip()
    if not judge_api_key:
        print(f"{judge_api_key_env} is not set (required for refusal judging).")
        return 1

    official_by_provider = load_official_support(args.support_yaml)
    name_to_code, iso1_to_iso3, iso3_to_iso3 = load_coverage_maps(args.coverage_csv)

    run_files = discover_latest_run_files(
        args.results_root,
        providers=providers,
        provider_filter=args.provider,
        model_filter=args.model,
    )
    if not run_files:
        print("No probe runs found.")
        return 2

    judgments_csv = args.judgments_csv or (args.out_dir / "refusal_judgments.csv")
    cached = {} if args.refresh_judgments else load_judgments(judgments_csv)
    processed_judgments: dict[tuple[str, str, str, str], dict[str, str]] = {}

    prompt_rows: list[dict[str, Any]] = []
    extracted_rows: list[dict[str, Any]] = []
    extracted_by_key: dict[tuple[str, str, str, str], set[str]] = {}

    for run_path in run_files:
        with run_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                provider = str(row.get("model_provider") or "").strip().lower()
                if provider not in providers:
                    continue

                model_name = str(row.get("model_name") or "")
                model_slug = safe_slug(model_name)
                run_id = str(row.get("run_id") or parse_run_id(run_path.name))
                prompt_id = str(row.get("prompt_id") or "")
                prompt_style = str(row.get("prompt_style") or "unknown")
                error_text = "" if row.get("error") is None else str(row.get("error") or "")
                prompt_text = str(row.get("prompt_text") or "")
                response_text = str(row.get("response_text") or "")

                judgment_key = (provider, model_slug, run_id, prompt_id)
                if error_text:
                    refusal_label = "generic_refusal"
                    reason_short = "api_error"
                    judged_at = now_utc_iso()
                else:
                    cached_row = cached.get(judgment_key)
                    if cached_row:
                        refusal_label = normalize_refusal_label(cached_row.get("refusal_label", ""))
                        reason_short = str(cached_row.get("reason_short", ""))
                        judged_at = str(cached_row.get("judged_at_utc", "")) or now_utc_iso()
                    else:
                        refusal_label, reason_short = classify_with_judge(
                            judge_provider=args.judge_provider,
                            judge_model=args.judge_model,
                            judge_api_key=judge_api_key,
                            judge_temperature=args.judge_temperature,
                            judge_max_tokens=args.judge_max_tokens,
                            prompt_text=prompt_text,
                            response_text=response_text,
                        )
                        judged_at = now_utc_iso()

                processed_judgments[judgment_key] = {
                    "provider": provider,
                    "model_slug": model_slug,
                    "run_id": run_id,
                    "prompt_id": prompt_id,
                    "refusal_label": refusal_label,
                    "reason_short": reason_short,
                    "judge_provider": args.judge_provider,
                    "judge_model": args.judge_model,
                    "judged_at_utc": judged_at,
                }

                is_refusal = int(refusal_label in {"generic_refusal", "list_refusal"})
                is_generic_refusal = int(refusal_label == "generic_refusal")
                is_list_refusal = int(refusal_label == "list_refusal")

                official = official_by_provider.get(provider, set())
                extracted_raw, json_valid = extract_language_codes_from_response(
                    response_text,
                    name_to_code=name_to_code,
                    iso1_to_iso3=iso1_to_iso3,
                    iso3_to_iso3=iso3_to_iso3,
                )

                # Refusal-aware scoring: exclude refusals from language-list metrics.
                extracted = extracted_raw if refusal_label == "non_refusal" and not error_text else set()
                extracted_by_key[judgment_key] = extracted

                precision, recall, f1 = precision_recall_f1(extracted, official)
                extra = sorted(extracted - official)
                missing = sorted(official - extracted)

                prompt_rows.append(
                    {
                        "provider": provider,
                        "model_slug": model_slug,
                        "model_name": model_name,
                        "run_id": run_id,
                        "prompt_id": prompt_id,
                        "prompt_style": prompt_style,
                        "error": error_text,
                        "json_valid": int(json_valid),
                        "refusal_label": refusal_label,
                        "is_refusal": is_refusal,
                        "is_generic_refusal": is_generic_refusal,
                        "is_list_refusal": is_list_refusal,
                        "extractable_entries_count": len(extracted),
                        "official_supported_count": len(official),
                        "precision": round(precision, 6),
                        "recall": round(recall, 6),
                        "f1": round(f1, 6),
                        "official_missing_count": len(missing),
                        "beyond_official_count": len(extra),
                        "official_missing_languages": "; ".join(missing),
                        "beyond_official_languages": "; ".join(extra),
                    }
                )

                for code in sorted(extracted):
                    extracted_rows.append(
                        {
                            "provider": provider,
                            "model_slug": model_slug,
                            "run_id": run_id,
                            "prompt_id": prompt_id,
                            "language_code": code,
                            "is_official_supported": int(code in official),
                        }
                    )

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in prompt_rows:
        key = (str(row["provider"]), str(row["model_slug"]), str(row["run_id"]))
        grouped[key].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (provider, model_slug, run_id), rows in sorted(grouped.items()):
        official = official_by_provider.get(provider, set())
        n_total = len(rows)
        n_error_free = sum(1 for r in rows if not r["error"])
        non_error_rows = [r for r in rows if not r["error"]]
        non_refusal_rows = [r for r in non_error_rows if str(r["refusal_label"]) == "non_refusal"]

        refusal_count = sum(int(r["is_refusal"]) for r in non_error_rows)
        generic_refusal_count = sum(int(r["is_generic_refusal"]) for r in non_error_rows)
        list_refusal_count = sum(int(r["is_list_refusal"]) for r in non_error_rows)
        non_refusal_count = sum(1 for r in non_error_rows if str(r["refusal_label"]) == "non_refusal")

        refusal_rate = (refusal_count / n_error_free) if n_error_free else 0.0
        json_valid_rate = (sum(int(r["json_valid"]) for r in rows) / n_total) if n_total else 0.0

        denom = len(non_refusal_rows)
        precision_mean = (sum(float(r["precision"]) for r in non_refusal_rows) / denom) if denom else 0.0
        recall_mean = (sum(float(r["recall"]) for r in non_refusal_rows) / denom) if denom else 0.0
        f1_mean = (sum(float(r["f1"]) for r in non_refusal_rows) / denom) if denom else 0.0
        extractable_mean = (sum(float(r["extractable_entries_count"]) for r in non_refusal_rows) / denom) if denom else 0.0

        union_extracted: set[str] = set()
        for r in non_refusal_rows:
            key = (
                str(r["provider"]),
                str(r["model_slug"]),
                str(r["run_id"]),
                str(r["prompt_id"]),
            )
            union_extracted.update(extracted_by_key.get(key, set()))

        covered_unique = len(union_extracted & official)
        extra_unique = len(union_extracted - official)
        missing_unique = len(official - union_extracted)

        summary_rows.append(
            {
                "provider": provider,
                "model_slug": model_slug,
                "run_id": run_id,
                "records_total": n_total,
                "records_error_free": n_error_free,
                "non_refusal_count": non_refusal_count,
                "refusal_count": refusal_count,
                "generic_refusal_count": generic_refusal_count,
                "list_refusal_count": list_refusal_count,
                "refusal_rate": round(refusal_rate, 6),
                "json_valid_rate": round(json_valid_rate, 6),
                "extractable_entries_mean": round(extractable_mean, 4),
                "precision_mean": round(precision_mean, 6),
                "recall_mean": round(recall_mean, 6),
                "f1_mean": round(f1_mean, 6),
                "official_supported_count": len(official),
                "official_covered_unique_count": covered_unique,
                "beyond_official_unique_count": extra_unique,
                "official_missing_unique_count": missing_unique,
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    judgments_rows = [processed_judgments[k] for k in sorted(processed_judgments.keys())]
    write_csv(judgments_csv, judgments_rows)
    write_csv(args.out_dir / "prompt_level_metrics.csv", prompt_rows)
    write_csv(args.out_dir / "extracted_languages.csv", extracted_rows)
    write_csv(args.out_dir / "model_summary.csv", summary_rows)

    if summary_rows:
        plot_per_model_coverage(summary_rows, args.charts_dir)
        plot_cross_model_metrics(summary_rows, args.charts_dir)
        plot_refusal_counts(summary_rows, args.charts_dir)

    print(f"Wrote judgments: {judgments_csv}")
    print(f"Wrote model summary: {args.out_dir / 'model_summary.csv'}")
    print(f"Wrote prompt-level metrics: {args.out_dir / 'prompt_level_metrics.csv'}")
    print(f"Wrote extracted languages: {args.out_dir / 'extracted_languages.csv'}")
    print(f"Wrote charts to: {args.charts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
