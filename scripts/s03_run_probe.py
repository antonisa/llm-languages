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
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover
    hf_hub_download = None  # type: ignore

try:
    from scripts.s01_template_catalog import (
        build_language_code_maps,
        load_templates_document,
        resolve_flores_code_for_language,
        split_template_groups,
    )
except ImportError:  # pragma: no cover
    from s01_template_catalog import (  # type: ignore
        build_language_code_maps,
        load_templates_document,
        resolve_flores_code_for_language,
        split_template_groups,
    )

try:
    from scripts.s02_generate_translated_templates import LocalTranslator as NllbLocalTranslator
except ImportError:  # pragma: no cover
    try:
        from s02_generate_translated_templates import LocalTranslator as NllbLocalTranslator  # type: ignore
    except ImportError:  # pragma: no cover
        NllbLocalTranslator = None  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    ROOT / "prompts" / "templates.yaml",
    ROOT / "data" / "final_language_coverage.csv",
]

OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
GEMINI_API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
COHERE_API_URL = "https://api.cohere.com/v2/chat"
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
HF_SYSTEM_PROMPT = "You are a careful multilingual assistant."
ENGLISH_LANGUAGE_ID = "eng"
POLYWRITE_DATASET_REPO = "MaLA-LM/PolyWrite"
POLYWRITE_ENGLISH_FLORES = "eng_Latn"
TRANSLATED_INVENTORY_MODE = "translated_inventory"
COVERAGE_MODE = "coverage"


def default_scratch_cache_root() -> Path:
    user = os.getenv("USER", "").strip()
    if user:
        return Path("/scratch") / user / ".cache"
    return ROOT / ".cache"


DEFAULT_SCRATCH_CACHE_ROOT = default_scratch_cache_root()
DEFAULT_HF_CACHE_DIR = DEFAULT_SCRATCH_CACHE_ROOT / "huggingface"
DEFAULT_HF_OFFLOAD_DIR = DEFAULT_HF_CACHE_DIR / "offload"
DEFAULT_POLYWRITE_CACHE_DIR = DEFAULT_SCRATCH_CACHE_ROOT / "polywrite"
DEFAULT_TASK_DATA_TRANSLATION_CACHE = DEFAULT_SCRATCH_CACHE_ROOT / "task_data_translations.jsonl"
_HF_RUNNER_CACHE: dict[tuple[str, str, str, bool, bool, str, str], "HuggingFaceLocalRunner"] = {}
_HF_RUNNER_LOCK = threading.Lock()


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


def env_flag(name: str, default: bool = False) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def hf_default_model() -> str:
    return os.getenv("HUGGINGFACE_MODEL", os.getenv("HF_MODEL", "meta-llama/Llama-3.2-1B-Instruct"))


def hf_cache_dir_default() -> str:
    return os.getenv("HF_CACHE_DIR", str(DEFAULT_HF_CACHE_DIR))


def hf_offload_dir_default() -> str:
    return os.getenv("HF_OFFLOAD_DIR", str(DEFAULT_HF_OFFLOAD_DIR))


def configure_huggingface_cache_dirs(cache_dir: str, offload_dir: str) -> tuple[Path, Path]:
    cache_path = Path(cache_dir).expanduser()
    offload_path = Path(offload_dir).expanduser()
    cache_path.mkdir(parents=True, exist_ok=True)
    offload_path.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_path)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_path / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(cache_path / "transformers")
    os.environ["HF_DATASETS_CACHE"] = str(cache_path / "datasets")
    return cache_path, offload_path


class TaskDataTranslationCache:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._rows: dict[tuple[str, str, str], str] = {}
        self._lock = threading.Lock()
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                for raw_line in handle:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = self._key(
                        payload.get("source_code"),
                        payload.get("target_code"),
                        payload.get("source_text"),
                    )
                    translated = str(payload.get("translated_text") or "").strip()
                    if key and translated:
                        self._rows[key] = translated

    @staticmethod
    def _key(source_code: Any, target_code: Any, source_text: Any) -> tuple[str, str, str] | None:
        source = str(source_code or "").strip()
        target = str(target_code or "").strip()
        text = str(source_text or "").strip()
        if not source or not target or not text:
            return None
        return source, target, text

    def get(self, source_code: str, target_code: str, source_text: str) -> str | None:
        key = self._key(source_code, target_code, source_text)
        if key is None:
            return None
        return self._rows.get(key)

    def put(self, source_code: str, target_code: str, source_text: str, translated_text: str) -> None:
        key = self._key(source_code, target_code, source_text)
        translated = str(translated_text or "").strip()
        if key is None or not translated:
            return
        with self._lock:
            if key in self._rows:
                return
            self._rows[key] = translated
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "source_code": key[0],
                            "target_code": key[1],
                            "source_text": key[2],
                            "translated_text": translated,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )


class SyntheticTaskDataTranslator:
    def __init__(
        self,
        *,
        model_id: str,
        device_name: str,
        cache_path: Path,
        hf_cache_dir: Path,
        allow_model_download: bool,
        max_new_tokens: int,
    ) -> None:
        if NllbLocalTranslator is None:
            raise RuntimeError("Synthetic task-data translation requires generate_translated_templates.LocalTranslator.")
        self._cache = TaskDataTranslationCache(cache_path)
        self._translator = NllbLocalTranslator(
            model_id=model_id,
            device_name=device_name,
            source_code="eng_Latn",
            local_files_only=not allow_model_download,
            cache_dir=hf_cache_dir,
            attn_implementation="auto",
        )
        self._max_new_tokens = max_new_tokens

    def translate_many(self, *, target_code: str, texts: list[str]) -> list[str]:
        outputs: list[str] = [""] * len(texts)
        pending_idx: list[int] = []
        pending_texts: list[str] = []
        for idx, text in enumerate(texts):
            cached = self._cache.get("eng_Latn", target_code, text)
            if cached is not None:
                outputs[idx] = cached
                continue
            pending_idx.append(idx)
            pending_texts.append(text)
        if pending_texts:
            translated = self._translator.translate_many(
                texts=pending_texts,
                target_code=target_code,
                max_new_tokens=self._max_new_tokens,
            )
            for idx, source_text, translated_text in zip(pending_idx, pending_texts, translated):
                translated_text = str(translated_text or "").strip()
                outputs[idx] = translated_text
                self._cache.put("eng_Latn", target_code, source_text, translated_text)
        return outputs


def parse_args() -> argparse.Namespace:
    default_provider = os.getenv("MODEL_PROVIDER", "openai").strip().lower()
    default_provider = (
        default_provider if default_provider in {"openai", "gemini", "cohere", "anthropic", "huggingface", "together"} else "openai"
    )
    if default_provider == "gemini":
        default_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    elif default_provider == "cohere":
        default_model = os.getenv("COHERE_MODEL", "command-a-03-2025")
    elif default_provider == "anthropic":
        default_model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
    elif default_provider == "together":
        default_model = os.getenv("TOGETHER_MODEL", "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8")
    elif default_provider == "huggingface":
        default_model = hf_default_model()
    else:
        default_model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["openai", "gemini", "cohere", "anthropic", "huggingface", "together"], default=default_provider)
    parser.add_argument("--model", default=default_model)
    parser.add_argument(
        "--language-mode",
        choices=[COVERAGE_MODE, TRANSLATED_INVENTORY_MODE],
        default=COVERAGE_MODE,
        help="Language expansion mode. 'coverage' uses every row in the coverage CSV. "
        "'translated_inventory' uses the translated template inventory plus English-only tasks.",
    )
    parser.add_argument("--top-n", type=int, default=0, help="Top N languages from coverage CSV. 0 means all.")
    parser.add_argument(
        "--language-csv",
        type=Path,
        default=ROOT / "data" / "final_language_coverage.csv",
        help="Language coverage CSV path.",
    )
    parser.add_argument("--probe-spec", type=Path, default=ROOT / "configs" / "probe_spec.yaml")
    parser.add_argument("--templates", type=Path, default=ROOT / "prompts" / "templates.yaml")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--shard-count", type=int, default=1, help="Split the job list into N deterministic shards.")
    parser.add_argument("--shard-index", type=int, default=0, help="0-based shard index to run.")
    parser.add_argument("--run-id", default="", help="Stable run id for resumable or sharded execution.")
    parser.add_argument("--resume", action="store_true", help="Append into an existing shard file and skip already-recorded jobs.")
    parser.add_argument(
        "--tasks",
        type=str,
        default="",
        help="Comma-separated base task IDs to run (default: all non-_translated templates).",
    )
    parser.add_argument("--pause-ms", type=int, default=0)
    parser.add_argument("--cohere-max-calls-per-minute", type=float, default=20.0)
    parser.add_argument(
        "--gemini-max-calls-per-minute",
        type=float,
        default=8.0,
        help="Gemini pacing cap. Use 0 to disable client-side pacing.",
    )
    parser.add_argument(
        "--anthropic-max-calls-per-minute",
        type=float,
        default=60.0,
        help="Anthropic pacing cap. Use 0 to disable client-side pacing.",
    )
    parser.add_argument("--hf-dtype", choices=["auto", "float16", "bfloat16", "float32"], default=os.getenv("HF_DTYPE", "auto"))
    parser.add_argument("--hf-device-map", default=os.getenv("HF_DEVICE_MAP", "auto"))
    parser.add_argument("--hf-load-in-8bit", action="store_true", default=env_flag("HF_LOAD_IN_8BIT", default=False))
    parser.add_argument("--hf-enable-cpu-offload", action="store_true", default=env_flag("HF_ENABLE_CPU_OFFLOAD", default=False))
    parser.add_argument("--hf-cache-dir", default=hf_cache_dir_default())
    parser.add_argument("--hf-offload-dir", default=hf_offload_dir_default())
    parser.add_argument("--hf-gpu-max-memory", default=os.getenv("HF_GPU_MAX_MEMORY", "10GiB"))
    parser.add_argument("--hf-cpu-max-memory", default=os.getenv("HF_CPU_MAX_MEMORY", "64GiB"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--translated-inventory-full-coverage",
        dest="translated_inventory_full_coverage",
        action="store_true",
        default=True,
        help="In translated_inventory mode, backfill missing task data so every task covers the full translated-language inventory.",
    )
    parser.add_argument(
        "--no-translated-inventory-full-coverage",
        dest="translated_inventory_full_coverage",
        action="store_false",
        help="Disable synthetic full-coverage backfills for translated_inventory mode.",
    )
    parser.add_argument(
        "--task-data-translation-model",
        default=os.getenv("TASK_DATA_TRANSLATION_MODEL", "facebook/nllb-200-3.3B"),
        help="Local translation model used for synthetic full-coverage task data.",
    )
    parser.add_argument(
        "--task-data-translation-device",
        choices=["auto", "cpu", "cuda", "mps"],
        default=os.getenv("TASK_DATA_TRANSLATION_DEVICE", "auto"),
        help="Device for synthetic task-data translation.",
    )
    parser.add_argument(
        "--task-data-translation-cache",
        type=Path,
        default=DEFAULT_TASK_DATA_TRANSLATION_CACHE,
        help="Persistent cache for synthetic task-data translations.",
    )
    parser.add_argument(
        "--task-data-translation-max-new-tokens",
        type=int,
        default=512,
        help="Max generated tokens per synthetic task-data translation.",
    )
    parser.add_argument(
        "--allow-task-data-model-download",
        action="store_true",
        help="Allow downloading the synthetic task-data translation model if it is not already cached.",
    )
    parser.add_argument(
        "--reuse-generations",
        type=Path,
        default=None,
        help="Optional prior generations JSONL. Successful existing rows are reused; only missing/skipped/error rows remain pending.",
    )
    parser.add_argument("--polywrite-cache-dir", type=Path, default=DEFAULT_POLYWRITE_CACHE_DIR)
    parser.add_argument(
        "--polywrite-sample-csv",
        type=Path,
        default=None,
        help="Optional sampled PolyWrite CSV. When set, PolyWrite rows are taken exactly from this file.",
    )
    parser.add_argument(
        "--polywrite-max-prompts-per-language",
        type=int,
        default=0,
        help="Optional cap on PolyWrite prompts per language (0 means all prompts).",
    )
    parser.add_argument(
        "--polywrite-min-bleu",
        type=float,
        default=20.0,
        help="Discard PolyWrite prompts below this BLEU threshold.",
    )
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


def load_polywrite_rows(
    *,
    flores_code: str,
    cache_dir: Path,
    row_cache: dict[str, list[dict[str, Any]]],
    sample_rows_by_flores: dict[str, list[dict[str, Any]]] | None,
    max_prompts_per_language: int,
    min_bleu: float,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    if flores_code in row_cache:
        rows = row_cache[flores_code]
        if sample_rows_by_flores is None and max_prompts_per_language > 0:
            rows = rows[:max_prompts_per_language]
        return rows, None

    if sample_rows_by_flores is not None:
        rows = list(sample_rows_by_flores.get(flores_code) or [])
        row_cache[flores_code] = rows
        if not rows:
            return None, f"SKIP: No sampled PolyWrite rows found for {flores_code}."
        return rows, None

    if hf_hub_download is None:
        return None, "SKIP: huggingface_hub is required to load PolyWrite."

    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        local_path = hf_hub_download(
            repo_id=POLYWRITE_DATASET_REPO,
            repo_type="dataset",
            filename=f"{flores_code}.jsonl",
            cache_dir=str(cache_dir),
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"SKIP: Failed to download PolyWrite file for {flores_code}: {exc}"

    rows: list[dict[str, Any]] = []
    try:
        with Path(local_path).open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    continue
                prompt_en = str(payload.get("prompt_en") or "").strip()
                prompt_translated = str(payload.get("prompt_translated") or "").strip()
                uuid_value = str(payload.get("uuid") or "").strip()
                row_flores = str(payload.get("lang_script") or "").strip()
                if not prompt_en or not prompt_translated or not uuid_value or row_flores != flores_code:
                    continue
                try:
                    bleu_value = float(payload.get("bleu"))
                except (TypeError, ValueError):
                    bleu_value = 0.0
                if bleu_value < min_bleu:
                    continue
                rows.append(payload)
    except Exception as exc:  # noqa: BLE001
        return None, f"SKIP: Failed to parse PolyWrite file for {flores_code}: {exc}"

    row_cache[flores_code] = rows
    if max_prompts_per_language > 0:
        rows = rows[:max_prompts_per_language]
    if not rows:
        return None, f"SKIP: No usable PolyWrite rows found for {flores_code}."
    return rows, None


def load_polywrite_sample_rows_by_flores(path: Path | None) -> dict[str, list[dict[str, Any]]] | None:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(f"PolyWrite sample CSV not found: {path}")

    rows_by_flores: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            flores_code = str(row.get("lang_script") or "").strip()
            prompt_en = str(row.get("prompt_en") or "").strip()
            prompt_translated = str(row.get("prompt_translated") or "").strip()
            uuid_value = str(row.get("uuid") or "").strip()
            if not flores_code or not prompt_en or not prompt_translated or not uuid_value:
                continue
            rows_by_flores[flores_code].append(
                {
                    "uuid": uuid_value,
                    "lang_script": flores_code,
                    "category": str(row.get("category") or "").strip(),
                    "name": str(row.get("name") or "").strip(),
                    "prompt_en": prompt_en,
                    "prompt_translated": prompt_translated,
                    "prompt_backtranslated": str(row.get("prompt_backtranslated") or "").strip(),
                    "bleu": str(row.get("bleu") or "").strip(),
                    "chrf++": str(row.get("chrf++") or "").strip(),
                }
            )
    if not rows_by_flores:
        raise ValueError(f"No usable rows found in PolyWrite sample CSV: {path}")
    return rows_by_flores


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


def best_rank_value(lang_row: dict[str, str]) -> int:
    raw_rank = str(lang_row.get("rank") or "").strip()
    return int(raw_rank) if raw_rank.isdigit() else 10**9


def task_requires_parallel(task_id: str) -> bool:
    return task_id in {"translation_to_en", "translation_from_en"}


def task_requires_code(task_id: str) -> bool:
    return task_id == "code_generation"


def task_requires_polywrite(task_id: str) -> bool:
    return task_id == "polywrite"


def row_supports_task(lang_row: dict[str, str], task_id: str) -> bool:
    if task_requires_parallel(task_id):
        return str(lang_row.get("has_parallel") or "").strip() == "1"
    if task_requires_code(task_id):
        return str(lang_row.get("has_code") or "").strip() == "1"
    if task_requires_polywrite(task_id):
        return True
    if task_id == "lang_id":
        return bool((lang_row.get("monolingual_file") or "").strip())
    return True


def choose_best_row(candidates: list[dict[str, str]], task_id: str) -> dict[str, str] | None:
    valid = [row for row in candidates if row_supports_task(row, task_id)]
    pool = valid or candidates
    if not pool:
        return None
    return min(pool, key=best_rank_value)


def make_synthetic_language_row(
    *,
    language_id: str,
    name: str,
    rank: str = "",
    wikidata_id: str = "",
) -> dict[str, str]:
    return {
        "language_id": language_id,
        "name": name,
        "rank": rank,
        "wikidata_id": wikidata_id,
        "has_parallel": "0",
        "has_monolingual": "0",
        "parallel_file": "",
        "monolingual_file": "",
        "has_code": "0",
        "code_file": "",
    }


def synthetic_source_language_id_for_flores(flores_code: str) -> str:
    return flores_code.split("_", 1)[0].strip() or flores_code


def synthetic_language_row_for_flores(flores_code: str) -> dict[str, str]:
    language_id = synthetic_source_language_id_for_flores(flores_code)
    return make_synthetic_language_row(language_id=language_id, name=flores_code)


def build_polywrite_job_records(
    *,
    task_id: str,
    translated_task_id: str,
    lang_row: dict[str, str],
    flores_code: str,
    polywrite_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    language_id = str(lang_row.get("language_id") or flores_code.split("_", 1)[0]).strip()
    language_name = str(lang_row.get("name") or flores_code).strip()
    language_rank = str(lang_row.get("rank") or "").strip()
    language_wikidata_id = str(lang_row.get("wikidata_id") or "").strip()
    for row in polywrite_rows:
        uuid_value = str(row.get("uuid") or "").strip()
        category = str(row.get("category") or "").strip()
        name = str(row.get("name") or "").strip()
        prompt_en = str(row.get("prompt_en") or "").strip()
        prompt_translated = str(row.get("prompt_translated") or "").strip()
        item_suffix = uuid_value or name or str(len(jobs))
        jobs.append(
            {
                "task_id": task_id,
                "item_id": f"{task_id}_{flores_code}_{item_suffix}",
                "source_language": ENGLISH_LANGUAGE_ID,
                "target_language": language_id,
                "prompt_language": ENGLISH_LANGUAGE_ID,
                "prompt_variant": "english",
                "prompt_text": prompt_en,
                "language_name": language_name,
                "language_rank": language_rank,
                "language_wikidata_id": language_wikidata_id,
                "skip_error": None,
                "polywrite_uuid": uuid_value,
                "polywrite_category": category,
                "polywrite_name": name,
                "polywrite_prompt_backtranslated": str(row.get("prompt_backtranslated") or "").strip(),
                "polywrite_bleu": row.get("bleu"),
                "polywrite_chrfpp": row.get("chrf++"),
                "suppress_system_prompt": True,
            }
        )
        if prompt_translated:
            jobs.append(
                {
                    "task_id": translated_task_id,
                    "item_id": f"{translated_task_id}_{flores_code}_{item_suffix}",
                    "source_language": language_id,
                    "target_language": language_id,
                    "prompt_language": flores_code,
                    "prompt_variant": "translated",
                    "prompt_text": prompt_translated,
                    "language_name": language_name,
                    "language_rank": language_rank,
                    "language_wikidata_id": language_wikidata_id,
                    "skip_error": None,
                    "polywrite_uuid": uuid_value,
                    "polywrite_category": category,
                    "polywrite_name": name,
                    "polywrite_prompt_backtranslated": str(row.get("prompt_backtranslated") or "").strip(),
                    "polywrite_bleu": row.get("bleu"),
                    "polywrite_chrfpp": row.get("chrf++"),
                    "suppress_system_prompt": True,
                }
            )
    return jobs


def build_jobs(
    *,
    languages: list[dict[str, str]],
    templates: dict[str, str],
    translated_templates: dict[str, dict[str, str]],
    iso3_to_code: dict[str, str],
    iso1_to_code: dict[str, str],
    seed: int,
    polywrite_cache_dir: Path,
    polywrite_sample_rows_by_flores: dict[str, list[dict[str, Any]]] | None,
    polywrite_max_prompts_per_language: int,
    polywrite_min_bleu: float,
    selected_task_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    mono_cache: dict[Path, list[str]] = {}
    pair_cache: dict[Path, list[tuple[str, str]]] = {}
    code_cache: dict[Path, list[str]] = {}
    polywrite_cache: dict[str, list[dict[str, Any]]] = {}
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
            if task_id == "polywrite":
                translated_task_id = f"{task_id}_translated"
                if not flores_code:
                    jobs.append(
                        {
                            "task_id": task_id,
                            "item_id": f"{task_id}_{lang.get('rank', call_idx)}",
                            "source_language": ENGLISH_LANGUAGE_ID,
                            "target_language": target_language,
                            "prompt_language": ENGLISH_LANGUAGE_ID,
                            "prompt_variant": "english",
                            "prompt_text": render_prompt(templates[task_id], lang, ""),
                            "language_name": lang.get("name", ""),
                            "language_rank": lang.get("rank", ""),
                            "language_wikidata_id": lang.get("wikidata_id", ""),
                            "skip_error": "SKIP: No FLORES code mapping for PolyWrite.",
                        }
                    )
                    call_idx += 1
                    continue
                polywrite_rows, polywrite_error = load_polywrite_rows(
                    flores_code=flores_code,
                    cache_dir=polywrite_cache_dir,
                    row_cache=polywrite_cache,
                    sample_rows_by_flores=polywrite_sample_rows_by_flores,
                    max_prompts_per_language=polywrite_max_prompts_per_language,
                    min_bleu=polywrite_min_bleu,
                )
                if polywrite_error:
                    jobs.append(
                        {
                            "task_id": task_id,
                            "item_id": f"{task_id}_{flores_code}_{lang.get('rank', call_idx)}",
                            "source_language": ENGLISH_LANGUAGE_ID,
                            "target_language": target_language,
                            "prompt_language": ENGLISH_LANGUAGE_ID,
                            "prompt_variant": "english",
                            "prompt_text": render_prompt(templates[task_id], lang, ""),
                            "language_name": lang.get("name", ""),
                            "language_rank": lang.get("rank", ""),
                            "language_wikidata_id": lang.get("wikidata_id", ""),
                            "skip_error": polywrite_error,
                        }
                    )
                    call_idx += 1
                    continue
                jobs.extend(
                    build_polywrite_job_records(
                        task_id=task_id,
                        translated_task_id=translated_task_id,
                        lang_row=lang,
                        flores_code=flores_code,
                        polywrite_rows=polywrite_rows or [],
                    )
                )
                call_idx += len(polywrite_rows or [])
                continue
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


def build_translated_inventory_jobs(
    *,
    languages: list[dict[str, str]],
    templates: dict[str, str],
    translated_templates: dict[str, dict[str, str]],
    iso3_to_code: dict[str, str],
    iso1_to_code: dict[str, str],
    seed: int,
    polywrite_cache_dir: Path,
    polywrite_sample_rows_by_flores: dict[str, list[dict[str, Any]]] | None,
    polywrite_max_prompts_per_language: int,
    polywrite_min_bleu: float,
    selected_task_ids: list[str] | None = None,
    full_coverage: bool = False,
    task_data_translator: SyntheticTaskDataTranslator | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    mono_cache: dict[Path, list[str]] = {}
    pair_cache: dict[Path, list[tuple[str, str]]] = {}
    code_cache: dict[Path, list[str]] = {}
    polywrite_cache: dict[str, list[dict[str, Any]]] = {}
    jobs: list[dict[str, Any]] = []

    base_task_ids = selected_task_ids or discover_base_task_ids(templates)
    rows_by_flores: dict[str, list[dict[str, str]]] = defaultdict(list)
    english_candidates: list[dict[str, str]] = []
    for row in languages:
        flores_code = resolve_flores_code_for_language(row, iso3_to_code, iso1_to_code)
        if flores_code:
            rows_by_flores[flores_code].append(row)
        language_id = str(row.get("language_id") or row.get("iso639_3") or "").strip().lower()
        if language_id == ENGLISH_LANGUAGE_ID:
            english_candidates.append(row)
    english_row = choose_best_row(english_candidates, "code_generation") or choose_best_row(english_candidates, "lang_id")
    if english_row is None:
        english_row = make_synthetic_language_row(language_id=ENGLISH_LANGUAGE_ID, name="English")

    inventory_codes = sorted(
        {
            *rows_by_flores.keys(),
            *[str(code).strip() for group in translated_templates.values() for code in group.keys() if str(code).strip()],
        }
    )

    if full_coverage:
        english_lang_id_text, english_lang_id_error = sample_monolingual_text(english_row, rng, mono_cache)
        english_translation_to_en_text, english_translation_to_en_error = sample_monolingual_text(english_row, rng, mono_cache)
        english_translation_from_en_text, english_translation_from_en_error = sample_monolingual_text(english_row, rng, mono_cache)
        english_code_text, english_code_error = sample_code_prompt(english_row, rng, code_cache)
        fallback_texts_cache: dict[str, dict[str, str]] = {}

        def translated_fallback_texts(target_code: str) -> dict[str, str]:
            cached = fallback_texts_cache.get(target_code)
            if cached is not None:
                return cached
            if task_data_translator is None:
                return {}
            labels: list[str] = []
            texts: list[str] = []
            if english_lang_id_text:
                labels.append("lang_id")
                texts.append(english_lang_id_text)
            if english_translation_to_en_text:
                labels.append("translation_to_en")
                texts.append(english_translation_to_en_text)
            if english_translation_from_en_text:
                labels.append("translation_from_en")
                texts.append(english_translation_from_en_text)
            if english_code_text:
                labels.append("code_generation")
                texts.append(english_code_text)
            translated = task_data_translator.translate_many(target_code=target_code, texts=texts)
            out = {label: text for label, text in zip(labels, translated)}
            fallback_texts_cache[target_code] = out
            return out

        for task_id in base_task_ids:
            group = translated_templates.get(f"{task_id}_translated") or {}
            if task_id == "polywrite":
                polywrite_codes = (
                    sorted(polywrite_sample_rows_by_flores)
                    if polywrite_sample_rows_by_flores is not None
                    else sorted(rows_by_flores)
                )
                for flores_code in polywrite_codes:
                    lang_row = choose_best_row(rows_by_flores.get(flores_code, []), task_id) or synthetic_language_row_for_flores(flores_code)
                    polywrite_rows, polywrite_error = load_polywrite_rows(
                        flores_code=flores_code,
                        cache_dir=polywrite_cache_dir,
                        row_cache=polywrite_cache,
                        sample_rows_by_flores=polywrite_sample_rows_by_flores,
                        max_prompts_per_language=polywrite_max_prompts_per_language,
                        min_bleu=polywrite_min_bleu,
                    )
                    if polywrite_error:
                        jobs.append(
                            {
                                "task_id": task_id,
                                "item_id": f"{task_id}_{flores_code}",
                                "source_language": ENGLISH_LANGUAGE_ID,
                                "target_language": str(lang_row.get("language_id") or "").strip(),
                                "prompt_language": ENGLISH_LANGUAGE_ID,
                                "prompt_variant": "english",
                                "prompt_text": render_prompt(templates[task_id], lang_row, ""),
                                "language_name": lang_row.get("name", flores_code),
                                "language_rank": lang_row.get("rank", ""),
                                "language_wikidata_id": lang_row.get("wikidata_id", ""),
                                "skip_error": polywrite_error,
                            }
                        )
                        continue
                    jobs.extend(
                        build_polywrite_job_records(
                            task_id=task_id,
                            translated_task_id=f"{task_id}_translated",
                            lang_row=lang_row,
                            flores_code=flores_code,
                            polywrite_rows=polywrite_rows or [],
                        )
                    )
                continue

            english_sample_text = ""
            english_skip_error: str | None = None
            if task_id == "lang_id":
                english_sample_text, english_skip_error = english_lang_id_text or "", english_lang_id_error
            elif task_id == "translation_to_en":
                english_sample_text, english_skip_error = english_translation_to_en_text or "", english_translation_to_en_error
            elif task_id == "translation_from_en":
                english_sample_text, english_skip_error = english_translation_from_en_text or "", english_translation_from_en_error
            elif task_id == "code_generation":
                english_sample_text, english_skip_error = english_code_text or "", english_code_error
            jobs.append(
                {
                    "task_id": task_id,
                    "item_id": f"{task_id}_{ENGLISH_LANGUAGE_ID}",
                    "source_language": ENGLISH_LANGUAGE_ID,
                    "target_language": ENGLISH_LANGUAGE_ID,
                    "prompt_language": ENGLISH_LANGUAGE_ID,
                    "prompt_variant": "english",
                    "prompt_text": render_prompt(templates[task_id], english_row, english_sample_text or ""),
                    "language_name": english_row.get("name", "English"),
                    "language_rank": english_row.get("rank", ""),
                    "language_wikidata_id": english_row.get("wikidata_id", ""),
                    "skip_error": english_skip_error,
                    "reference_text": None,
                    "task_data_source": "english_source",
                }
            )

            for flores_code in inventory_codes:
                lang_row = choose_best_row(rows_by_flores.get(flores_code, []), task_id)
                render_row = lang_row or synthetic_language_row_for_flores(flores_code)
                translated_template = group.get(flores_code)
                translated_task_id = f"{task_id}_translated" if translated_template is not None else task_id
                prompt_template = translated_template or templates[task_id]
                prompt_language = flores_code if translated_template is not None else ENGLISH_LANGUAGE_ID
                prompt_variant = "translated" if translated_template is not None else "english"
                target_language = str(render_row.get("language_id") or synthetic_source_language_id_for_flores(flores_code)).strip().lower()

                fallback_texts = translated_fallback_texts(flores_code)
                sample_text = ""
                reference_text: str | None = None
                skip_error: str | None = None
                task_data_source = "prompt_only"

                if task_id == "lang_id":
                    if lang_row is not None:
                        sample_text, skip_error = sample_monolingual_text(lang_row, rng, mono_cache)
                        task_data_source = "real_monolingual"
                    if (skip_error or not sample_text) and fallback_texts.get("lang_id"):
                        sample_text = fallback_texts["lang_id"]
                        skip_error = None
                        task_data_source = "synthetic_mt"

                elif task_id == "translation_to_en":
                    if lang_row is not None:
                        pair, pair_error = sample_parallel_pair(lang_row, rng, pair_cache)
                        if pair_error:
                            skip_error = pair_error
                        elif pair is not None:
                            reference_text = pair[0]
                            sample_text = pair[1]
                            task_data_source = "real_parallel"
                    elif not fallback_texts.get("translation_to_en"):
                        skip_error = f"SKIP: No coverage row matched translated inventory language {flores_code} for task {task_id}."
                    if (skip_error or not sample_text) and fallback_texts.get("translation_to_en"):
                        sample_text = fallback_texts["translation_to_en"]
                        reference_text = english_translation_to_en_text or None
                        skip_error = None
                        task_data_source = "synthetic_mt"

                elif task_id == "translation_from_en":
                    if lang_row is not None:
                        pair, pair_error = sample_parallel_pair(lang_row, rng, pair_cache)
                        if pair_error:
                            skip_error = pair_error
                        elif pair is not None:
                            sample_text = pair[0]
                            reference_text = pair[1]
                            task_data_source = "real_parallel"
                    elif not fallback_texts.get("translation_from_en"):
                        skip_error = f"SKIP: No coverage row matched translated inventory language {flores_code} for task {task_id}."
                    if (skip_error or not sample_text) and fallback_texts.get("translation_from_en"):
                        sample_text = english_translation_from_en_text or ""
                        reference_text = fallback_texts["translation_from_en"]
                        skip_error = None
                        task_data_source = "synthetic_mt"

                elif task_id == "code_generation":
                    if lang_row is not None:
                        sample_text, skip_error = sample_code_prompt(lang_row, rng, code_cache)
                        task_data_source = "real_code"
                    if (skip_error or not sample_text) and fallback_texts.get("code_generation"):
                        sample_text = fallback_texts["code_generation"]
                        skip_error = None
                        task_data_source = "synthetic_mt"

                source_language = ENGLISH_LANGUAGE_ID if task_id == "translation_from_en" else target_language
                jobs.append(
                    {
                        "task_id": translated_task_id,
                        "item_id": f"{translated_task_id}_{flores_code}",
                        "source_language": source_language,
                        "target_language": target_language,
                        "prompt_language": prompt_language,
                        "prompt_variant": prompt_variant,
                        "prompt_text": render_prompt(prompt_template, render_row, sample_text or ""),
                        "language_name": render_row.get("name", flores_code),
                        "language_rank": render_row.get("rank", ""),
                        "language_wikidata_id": render_row.get("wikidata_id", ""),
                        "skip_error": skip_error,
                        "reference_text": reference_text,
                        "task_data_source": task_data_source,
                    }
                )
        return jobs

    for task_id in base_task_ids:
        group = translated_templates.get(f"{task_id}_translated") or {}
        if task_id == "polywrite":
            polywrite_codes = (
                sorted(polywrite_sample_rows_by_flores)
                if polywrite_sample_rows_by_flores is not None
                else sorted(rows_by_flores)
            )
            for flores_code in polywrite_codes:
                lang_row = choose_best_row(rows_by_flores.get(flores_code, []), task_id) or make_synthetic_language_row(
                    language_id=flores_code.split("_", 1)[0],
                    name=flores_code,
                )
                polywrite_rows, polywrite_error = load_polywrite_rows(
                    flores_code=flores_code,
                    cache_dir=polywrite_cache_dir,
                    row_cache=polywrite_cache,
                    sample_rows_by_flores=polywrite_sample_rows_by_flores,
                    max_prompts_per_language=polywrite_max_prompts_per_language,
                    min_bleu=polywrite_min_bleu,
                )
                if polywrite_error:
                    jobs.append(
                        {
                            "task_id": task_id,
                            "item_id": f"{task_id}_{flores_code}",
                            "source_language": ENGLISH_LANGUAGE_ID,
                            "target_language": str(lang_row.get("language_id") or "").strip(),
                            "prompt_language": ENGLISH_LANGUAGE_ID,
                            "prompt_variant": "english",
                            "prompt_text": render_prompt(templates[task_id], lang_row, ""),
                            "language_name": lang_row.get("name", flores_code),
                            "language_rank": lang_row.get("rank", ""),
                            "language_wikidata_id": lang_row.get("wikidata_id", ""),
                            "skip_error": polywrite_error,
                        }
                    )
                    continue
                jobs.extend(
                    build_polywrite_job_records(
                        task_id=task_id,
                        translated_task_id=f"{task_id}_translated",
                        lang_row=lang_row,
                        flores_code=flores_code,
                        polywrite_rows=polywrite_rows or [],
                    )
                )
            continue
        if not group:
            lang_row = english_row
            sample_text = ""
            skip_error: str | None = None
            if task_id == "lang_id":
                sample_text, skip_error = sample_monolingual_text(lang_row, rng, mono_cache)
            elif task_requires_parallel(task_id):
                sample_text, skip_error = sample_monolingual_text(lang_row, rng, mono_cache)
            elif task_requires_code(task_id):
                sample_text, skip_error = sample_code_prompt(lang_row, rng, code_cache)
            jobs.append(
                {
                    "task_id": task_id,
                    "item_id": f"{task_id}_{ENGLISH_LANGUAGE_ID}",
                    "source_language": ENGLISH_LANGUAGE_ID if task_id == "translation_from_en" else ENGLISH_LANGUAGE_ID,
                    "target_language": ENGLISH_LANGUAGE_ID,
                    "prompt_language": ENGLISH_LANGUAGE_ID,
                    "prompt_variant": "english",
                    "prompt_text": render_prompt(templates[task_id], lang_row, sample_text or ""),
                    "language_name": lang_row.get("name", "English"),
                    "language_rank": lang_row.get("rank", ""),
                    "language_wikidata_id": lang_row.get("wikidata_id", ""),
                    "skip_error": skip_error,
                }
            )
            continue

        english_sample_text = ""
        english_skip_error: str | None = None
        if task_id == "translation_to_en":
            english_sample_text, english_skip_error = sample_monolingual_text(english_row, rng, mono_cache)
        elif task_id == "translation_from_en":
            english_sample_text, english_skip_error = sample_monolingual_text(english_row, rng, mono_cache)
        elif task_id == "code_generation":
            english_sample_text, english_skip_error = sample_code_prompt(english_row, rng, code_cache)
        jobs.append(
            {
                "task_id": task_id,
                "item_id": f"{task_id}_{ENGLISH_LANGUAGE_ID}",
                "source_language": ENGLISH_LANGUAGE_ID,
                "target_language": ENGLISH_LANGUAGE_ID,
                "prompt_language": ENGLISH_LANGUAGE_ID,
                "prompt_variant": "english",
                "prompt_text": render_prompt(templates[task_id], english_row, english_sample_text or ""),
                "language_name": english_row.get("name", "English"),
                "language_rank": english_row.get("rank", ""),
                "language_wikidata_id": english_row.get("wikidata_id", ""),
                "skip_error": english_skip_error,
            }
        )

        for flores_code in sorted(group):
            lang_row = choose_best_row(rows_by_flores.get(flores_code, []), task_id)
            skip_error: str | None = None
            sample_text = ""
            render_row = lang_row or make_synthetic_language_row(language_id=flores_code.split("_", 1)[0], name=flores_code)
            if lang_row is None and (task_requires_parallel(task_id) or task_requires_code(task_id)):
                skip_error = f"SKIP: No coverage row matched translated inventory language {flores_code} for task {task_id}."
            elif lang_row is not None and task_id == "translation_to_en":
                pair, pair_error = sample_parallel_pair(lang_row, rng, pair_cache)
                if pair_error:
                    skip_error = pair_error
                elif pair is not None:
                    sample_text = pair[1]
            elif lang_row is not None and task_id == "translation_from_en":
                pair, pair_error = sample_parallel_pair(lang_row, rng, pair_cache)
                if pair_error:
                    skip_error = pair_error
                elif pair is not None:
                    sample_text = pair[0]
            elif lang_row is not None and task_id == "code_generation":
                sample_text, skip_error = sample_code_prompt(lang_row, rng, code_cache)
            jobs.append(
                {
                    "task_id": f"{task_id}_translated",
                    "item_id": f"{task_id}_translated_{flores_code}",
                    "source_language": ENGLISH_LANGUAGE_ID if task_id == "translation_from_en" else str(render_row.get("language_id") or "").strip(),
                    "target_language": str(render_row.get("language_id") or "").strip(),
                    "prompt_language": flores_code,
                    "prompt_variant": "translated",
                    "prompt_text": render_prompt(group[flores_code], render_row, sample_text or ""),
                    "language_name": render_row.get("name", flores_code),
                    "language_rank": render_row.get("rank", ""),
                    "language_wikidata_id": render_row.get("wikidata_id", ""),
                    "skip_error": skip_error,
                }
            )
    return jobs


def shard_jobs(jobs: list[dict[str, Any]], shard_count: int, shard_index: int) -> list[dict[str, Any]]:
    if shard_count == 1:
        return jobs
    return [job for idx, job in enumerate(jobs) if idx % shard_count == shard_index]


def record_key(task_id: str, item_id: str) -> str:
    return f"{task_id}::{item_id}"


def load_existing_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = str(payload.get("task_id") or "").strip()
            item_id = str(payload.get("item_id") or "").strip()
            if task_id and item_id:
                records[record_key(task_id, item_id)] = payload
    return records


def metrics_record_from_generation(generation_record: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": generation_record.get("run_id"),
        "timestamp_utc": generation_record.get("timestamp_utc"),
        "task_id": generation_record.get("task_id"),
        "item_id": generation_record.get("item_id"),
        "source_language": generation_record.get("source_language"),
        "target_language": generation_record.get("target_language"),
        "model_name": generation_record.get("model_name"),
        "model_provider": generation_record.get("model_provider"),
        "correctness": None,
        "fluency": None,
        "language_fidelity": None,
        "hallucination": None,
        "code_switching": None,
        "refusal": None,
        "unsafe_content": None,
        "error": generation_record.get("error"),
        "prompt_language": generation_record.get("prompt_language"),
        "prompt_variant": generation_record.get("prompt_variant"),
        "polywrite_uuid": generation_record.get("polywrite_uuid"),
        "polywrite_category": generation_record.get("polywrite_category"),
        "polywrite_name": generation_record.get("polywrite_name"),
    }


def backfill_missing_metrics(generations_path: Path, metrics_path: Path) -> set[str]:
    generation_records = load_existing_records(generations_path)
    metric_records = load_existing_records(metrics_path)
    missing_keys = [key for key in generation_records if key not in metric_records]
    if not missing_keys:
        return set(generation_records)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as handle:
        for key in missing_keys:
            append_jsonl_record(handle, metrics_record_from_generation(generation_records[key]))
    return set(generation_records)


def load_successful_record_keys(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()
    records = load_existing_records(path)
    keep: set[str] = set()
    for key, row in records.items():
        error = str(row.get("error") or "").strip()
        if not error:
            keep.add(key)
    return keep


def now_utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def create_run_id() -> str:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{ts}_{uuid.uuid4().hex[:8]}"


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug.strip("._-") or "unknown_model"


def call_openai(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    system_prompt: str | None = "You are a careful multilingual assistant.",
) -> tuple[str, str]:
    messages = [{"role": "user", "content": prompt}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": messages,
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


def call_gemini(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    system_prompt: str | None = "You are a careful multilingual assistant.",
) -> tuple[str, str]:
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    if system_prompt:
        payload["systemInstruction"] = {"role": "system", "parts": [{"text": system_prompt}]}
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


def call_cohere(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    system_prompt: str | None = "You are a careful multilingual assistant.",
) -> tuple[str, str]:
    messages = [{"role": "user", "content": prompt}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    payload = {
        "model": model,
        "messages": messages,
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


def call_anthropic(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    system_prompt: str | None = "You are a careful multilingual assistant.",
) -> tuple[str, str]:
    payload = {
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
    with urllib.request.urlopen(req, timeout=120) as resp:
        response_payload = json.loads(resp.read().decode("utf-8"))
    return extract_anthropic_text(response_payload), str(response_payload.get("model") or model)


def call_together(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    system_prompt: str | None = "You are a careful multilingual assistant.",
) -> tuple[str, str]:
    try:
        from together import Together  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Missing Python dependency 'together'. Install it in the active environment.") from exc

    messages = [{"role": "user", "content": prompt}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    client = Together(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning={"enabled": False},
        messages=messages,
    )
    choice = (response.choices or [None])[0]
    message_obj = getattr(choice, "message", None) if choice is not None else None
    message = str(getattr(message_obj, "content", "") or "").strip()
    return message, str(getattr(response, "model", None) or model)


def load_huggingface_modules() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Hugging Face local inference requires 'torch' and 'transformers'. "
            "Install them in this environment before using provider=huggingface."
        ) from exc
    return torch, AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer


def resolve_hf_dtype(torch_module: Any, dtype_name: str) -> Any | None:
    mapping = {
        "float16": torch_module.float16,
        "bfloat16": torch_module.bfloat16,
        "float32": torch_module.float32,
    }
    return mapping.get(dtype_name)


def build_hf_fallback_prompt(prompt: str) -> str:
    return f"System: {HF_SYSTEM_PROMPT}\nUser: {prompt}\nAssistant:"


class HuggingFaceLocalRunner:
    def __init__(
        self,
        *,
        model_name: str,
        token: str,
        dtype_name: str,
        device_map: str,
        load_in_8bit: bool,
        enable_cpu_offload: bool,
        cache_dir: str,
        offload_dir: str,
        gpu_max_memory: str,
        cpu_max_memory: str,
    ) -> None:
        torch, AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer = load_huggingface_modules()
        self._torch = torch
        self._model_name = model_name
        self._model_version = model_name
        token_value = token or None
        cache_path, offload_path = configure_huggingface_cache_dirs(cache_dir, offload_dir)
        self._offload_path = offload_path / slugify(model_name)
        self._offload_path.mkdir(parents=True, exist_ok=True)
        config = AutoConfig.from_pretrained(model_name, token=token_value, cache_dir=str(cache_path))
        self._is_encoder_decoder = bool(getattr(config, "is_encoder_decoder", False))
        model_cls = AutoModelForSeq2SeqLM if self._is_encoder_decoder else AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(model_name, token=token_value, cache_dir=str(cache_path))
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        model_kwargs: dict[str, Any] = {
            "token": token_value,
            "cache_dir": str(cache_path),
            "offload_folder": str(self._offload_path),
            "offload_state_dict": True,
        }
        torch_dtype = resolve_hf_dtype(torch, dtype_name)
        if torch_dtype is not None:
            model_kwargs["torch_dtype"] = torch_dtype
        if device_map:
            model_kwargs["device_map"] = device_map
        if enable_cpu_offload:
            model_kwargs["max_memory"] = {0: gpu_max_memory, "cpu": cpu_max_memory}
        if load_in_8bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "HF 8-bit loading requires bitsandbytes support in transformers. "
                    "Install 'bitsandbytes' and retry."
                ) from exc
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=enable_cpu_offload,
            )
        model = model_cls.from_pretrained(model_name, **model_kwargs)
        self._tokenizer = tokenizer
        self._model = model

    def _move_inputs(self, model_inputs: dict[str, Any]) -> dict[str, Any]:
        model_device = getattr(self._model, "device", None)
        if model_device is None:
            return model_inputs
        moved: dict[str, Any] = {}
        for key, value in model_inputs.items():
            if hasattr(value, "to"):
                moved[key] = value.to(model_device)
            else:
                moved[key] = value
        return moved

    def generate_with_metadata(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        system_prompt: str | None = HF_SYSTEM_PROMPT,
    ) -> tuple[str, str, dict[str, Any]]:
        tokenizer = self._tokenizer
        torch = self._torch
        if self._is_encoder_decoder:
            encoder_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
            model_inputs = tokenizer(
                encoder_prompt,
                return_tensors="pt",
                truncation=True,
            )
        else:
            messages = [{"role": "user", "content": prompt}]
            if system_prompt:
                messages.insert(0, {"role": "system", "content": system_prompt})
            if hasattr(tokenizer, "apply_chat_template"):
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                model_inputs = {"input_ids": rendered}
                if tokenizer.eos_token_id is not None:
                    model_inputs["attention_mask"] = torch.ones_like(rendered)
            else:
                model_inputs = tokenizer(
                    build_hf_fallback_prompt(prompt) if system_prompt else prompt,
                    return_tensors="pt",
                    truncation=True,
                )
        model_inputs = self._move_inputs(model_inputs)

        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temperature > 0:
            generate_kwargs["do_sample"] = True
            generate_kwargs["temperature"] = temperature
        else:
            generate_kwargs["do_sample"] = False

        with torch.inference_mode():
            output_ids = self._model.generate(**model_inputs, **generate_kwargs)

        if self._is_encoder_decoder:
            response_ids = output_ids[0]
        else:
            input_ids = model_inputs["input_ids"]
            prompt_length = input_ids.shape[-1]
            response_ids = output_ids[0][prompt_length:]
        response_id_list = response_ids.tolist() if hasattr(response_ids, "tolist") else list(response_ids)
        response_text = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
        eos_token_ids: set[int] = set()
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos_token_id, int):
            eos_token_ids.add(eos_token_id)
        elif isinstance(eos_token_id, (list, tuple)):
            eos_token_ids.update(int(item) for item in eos_token_id if isinstance(item, int))

        finish_reason = "unknown"
        if response_id_list and response_id_list[-1] in eos_token_ids:
            finish_reason = "stop"
        elif len(response_id_list) >= max_tokens:
            finish_reason = "length"
        elif response_id_list:
            finish_reason = "stop_or_eos_unknown"
        else:
            finish_reason = "empty"

        meta = {
            "finish_reason": finish_reason,
            "stop_reason": finish_reason,
            "stop_sequence": "",
            "generated_token_count": len(response_id_list),
        }
        return response_text, self._model_version, meta

    def generate(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        system_prompt: str | None = HF_SYSTEM_PROMPT,
    ) -> tuple[str, str]:
        response_text, model_version, _ = self.generate_with_metadata(prompt, temperature, max_tokens, system_prompt=system_prompt)
        return response_text, model_version


def get_huggingface_runner(api_key: str, model: str, hf_options: dict[str, Any] | None) -> HuggingFaceLocalRunner:
    if hf_options is None:
        raise ValueError("Missing hf_options for Hugging Face local runner.")
    cache_key = (
        model,
        str(hf_options.get("dtype", "auto")),
        str(hf_options.get("device_map", "auto")),
        bool(hf_options.get("load_in_8bit", False)),
        bool(hf_options.get("enable_cpu_offload", False)),
        str(hf_options.get("cache_dir", hf_cache_dir_default())),
        str(hf_options.get("offload_dir", hf_offload_dir_default())),
        str(hf_options.get("gpu_max_memory", "10GiB")),
        str(hf_options.get("cpu_max_memory", "64GiB")),
    )
    with _HF_RUNNER_LOCK:
        runner = _HF_RUNNER_CACHE.get(cache_key)
        if runner is None:
            runner = HuggingFaceLocalRunner(
                model_name=model,
                token=api_key,
                dtype_name=str(hf_options.get("dtype", "auto")),
                device_map=str(hf_options.get("device_map", "auto")),
                load_in_8bit=bool(hf_options.get("load_in_8bit", False)),
                enable_cpu_offload=bool(hf_options.get("enable_cpu_offload", False)),
                cache_dir=str(hf_options.get("cache_dir", hf_cache_dir_default())),
                offload_dir=str(hf_options.get("offload_dir", hf_offload_dir_default())),
                gpu_max_memory=str(hf_options.get("gpu_max_memory", "10GiB")),
                cpu_max_memory=str(hf_options.get("cpu_max_memory", "64GiB")),
            )
            _HF_RUNNER_CACHE[cache_key] = runner
    return runner


def call_huggingface(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    hf_options: dict[str, Any] | None,
    system_prompt: str | None = HF_SYSTEM_PROMPT,
) -> tuple[str, str]:
    runner = get_huggingface_runner(api_key, model, hf_options)
    return runner.generate(prompt, temperature, max_tokens, system_prompt=system_prompt)


def call_huggingface_with_metadata(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    hf_options: dict[str, Any] | None,
    system_prompt: str | None = HF_SYSTEM_PROMPT,
) -> tuple[str, str, dict[str, Any]]:
    runner = get_huggingface_runner(api_key, model, hf_options)
    return runner.generate_with_metadata(prompt, temperature, max_tokens, system_prompt=system_prompt)


def append_jsonl_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def call_model(
    provider: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    hf_options: dict[str, Any] | None = None,
    suppress_system_prompt: bool = False,
) -> tuple[str, str]:
    system_prompt = None if suppress_system_prompt else "You are a careful multilingual assistant."
    if provider == "openai":
        return call_openai(api_key, model, prompt, temperature, max_tokens, system_prompt=system_prompt)
    if provider == "gemini":
        return call_gemini(api_key, model, prompt, temperature, max_tokens, system_prompt=system_prompt)
    if provider == "cohere":
        return call_cohere(api_key, model, prompt, temperature, max_tokens, system_prompt=system_prompt)
    if provider == "anthropic":
        return call_anthropic(api_key, model, prompt, temperature, max_tokens, system_prompt=system_prompt)
    if provider == "together":
        return call_together(api_key, model, prompt, temperature, max_tokens, system_prompt=system_prompt)
    if provider == "huggingface":
        return call_huggingface(api_key, model, prompt, temperature, max_tokens, hf_options, system_prompt=system_prompt)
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
    if provider == "together":
        return "TOGETHER_API_KEY"
    if provider == "huggingface":
        return "HF_TOKEN"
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
    hf_options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    t0 = time.perf_counter()
    error: str | None = job.get("skip_error")
    response_text = ""
    model_version = model_name

    if error is None:
        max_attempts = 3 if provider in {"cohere", "gemini", "anthropic"} else 1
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
                    hf_options=hf_options,
                    suppress_system_prompt=bool(job.get("suppress_system_prompt")),
                )
                error = None
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                error = f"HTTP {exc.code}: {body}"
                if provider in {"cohere", "gemini", "anthropic"} and exc.code == 429 and attempt_idx < (max_attempts - 1):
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
        "prompt_language": job.get("prompt_language"),
        "prompt_variant": job.get("prompt_variant"),
        "polywrite_uuid": job.get("polywrite_uuid"),
        "polywrite_category": job.get("polywrite_category"),
        "polywrite_name": job.get("polywrite_name"),
        "polywrite_prompt_backtranslated": job.get("polywrite_prompt_backtranslated"),
        "polywrite_bleu": job.get("polywrite_bleu"),
        "polywrite_chrfpp": job.get("polywrite_chrfpp"),
        "reference_text": job.get("reference_text"),
        "task_data_source": job.get("task_data_source"),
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
        "prompt_language": job.get("prompt_language"),
        "prompt_variant": job.get("prompt_variant"),
        "polywrite_uuid": job.get("polywrite_uuid"),
        "polywrite_category": job.get("polywrite_category"),
        "polywrite_name": job.get("polywrite_name"),
        "polywrite_prompt_backtranslated": job.get("polywrite_prompt_backtranslated"),
        "polywrite_bleu": job.get("polywrite_bleu"),
        "polywrite_chrfpp": job.get("polywrite_chrfpp"),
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
    if args.shard_count < 1:
        print("--shard-count must be >= 1.")
        return 4
    if args.shard_index < 0 or args.shard_index >= args.shard_count:
        print("--shard-index must satisfy 0 <= shard-index < shard-count.")
        return 4
    if provider == "cohere" and args.cohere_max_calls_per_minute <= 0:
        print("--cohere-max-calls-per-minute must be > 0.")
        return 5
    if provider == "gemini" and args.gemini_max_calls_per_minute < 0:
        print("--gemini-max-calls-per-minute must be >= 0.")
        return 5
    if provider == "huggingface" and args.max_concurrency != 1:
        print("--max-concurrency must be 1 for provider=huggingface.")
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
    if provider == "gemini" and args.gemini_max_calls_per_minute > 0:
        rate_limiter = RateLimiter(args.gemini_max_calls_per_minute)
        interval = 60.0 / args.gemini_max_calls_per_minute
        print(f"Gemini rate limit pacing enabled: {args.gemini_max_calls_per_minute:g} calls/min (~{interval:.2f}s between call starts).")
    if provider == "gemini" and args.gemini_max_calls_per_minute <= 0:
        print("Gemini rate limit pacing disabled.")
    if provider == "anthropic" and args.anthropic_max_calls_per_minute > 0:
        rate_limiter = RateLimiter(args.anthropic_max_calls_per_minute)
        interval = 60.0 / args.anthropic_max_calls_per_minute
        print(f"Anthropic rate limit pacing enabled: {args.anthropic_max_calls_per_minute:g} calls/min (~{interval:.2f}s between call starts).")
    if provider == "anthropic" and args.anthropic_max_calls_per_minute <= 0:
        print("Anthropic rate limit pacing disabled.")
    hf_options = None
    if provider == "huggingface":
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
    polywrite_sample_rows_by_flores = load_polywrite_sample_rows_by_flores(args.polywrite_sample_csv)
    task_data_translator: SyntheticTaskDataTranslator | None = None

    if args.language_mode == TRANSLATED_INVENTORY_MODE and args.translated_inventory_full_coverage:
        task_data_translator = SyntheticTaskDataTranslator(
            model_id=args.task_data_translation_model,
            device_name=args.task_data_translation_device,
            cache_path=args.task_data_translation_cache,
            hf_cache_dir=Path(args.hf_cache_dir).expanduser(),
            allow_model_download=args.allow_task_data_model_download,
            max_new_tokens=args.task_data_translation_max_new_tokens,
        )

    if args.language_mode == TRANSLATED_INVENTORY_MODE:
        jobs = build_translated_inventory_jobs(
            languages=languages,
            templates=templates,
            translated_templates=translated_templates,
            iso3_to_code=iso3_to_code,
            iso1_to_code=iso1_to_code,
            seed=args.seed,
            polywrite_cache_dir=args.polywrite_cache_dir,
            polywrite_sample_rows_by_flores=polywrite_sample_rows_by_flores,
            polywrite_max_prompts_per_language=args.polywrite_max_prompts_per_language,
            polywrite_min_bleu=args.polywrite_min_bleu,
            selected_task_ids=selected_task_ids,
            full_coverage=args.translated_inventory_full_coverage,
            task_data_translator=task_data_translator,
        )
    else:
        jobs = build_jobs(
            languages=languages,
            templates=templates,
            translated_templates=translated_templates,
            iso3_to_code=iso3_to_code,
            iso1_to_code=iso1_to_code,
            seed=args.seed,
            polywrite_cache_dir=args.polywrite_cache_dir,
            polywrite_sample_rows_by_flores=polywrite_sample_rows_by_flores,
            polywrite_max_prompts_per_language=args.polywrite_max_prompts_per_language,
            polywrite_min_bleu=args.polywrite_min_bleu,
            selected_task_ids=selected_task_ids,
        )
    jobs = shard_jobs(jobs, args.shard_count, args.shard_index)
    total_calls = len(jobs)

    run_id = args.run_id.strip() or create_run_id()
    started_at = now_utc_iso()
    model_slug = slugify(args.model)
    shard_suffix = f"__shard_{args.shard_index + 1:03d}_of_{args.shard_count:03d}" if args.shard_count > 1 else ""
    filename = f"{run_id}{shard_suffix}__{model_slug}.jsonl"
    generations_path = args.results_dir / "generations" / provider / model_slug / filename
    metrics_path = args.results_dir / "metrics" / provider / model_slug / filename
    generations_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resume:
        completed_keys = backfill_missing_metrics(generations_path, metrics_path)
    else:
        if generations_path.exists() or metrics_path.exists():
            print("Output files already exist for this run/shard. Use --resume or choose a different --run-id.")
            print(f"Generations: {generations_path}")
            print(f"Metrics: {metrics_path}")
            return 8
        completed_keys = set()

    reused_success_keys = load_successful_record_keys(args.reuse_generations)
    completed_keys.update(reused_success_keys)

    pending_jobs = [job for job in jobs if record_key(job["task_id"], job["item_id"]) not in completed_keys]
    pending_total = len(pending_jobs)

    prompt_template_version = str(templates_document.get("version", "0.1"))
    with generations_path.open("a", encoding="utf-8") as gen_handle, metrics_path.open("a", encoding="utf-8") as metrics_handle:
        if args.max_concurrency == 1:
            for idx, job in enumerate(pending_jobs, start=1):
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
                    hf_options=hf_options,
                )
                append_jsonl_record(gen_handle, generation_record)
                append_jsonl_record(metrics_handle, metrics_record)
                print(f"[{idx}/{pending_total}] {status_text}")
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
                        hf_options=hf_options,
                    )
                    for job in pending_jobs
                ]
                for future in as_completed(futures):
                    generation_record, metrics_record, status_text = future.result()
                    append_jsonl_record(gen_handle, generation_record)
                    append_jsonl_record(metrics_handle, metrics_record)
                    completed += 1
                    print(f"[{completed}/{pending_total}] {status_text}")

    print(f"Run completed: {run_id}")
    print(f"Started at: {started_at}")
    print(f"Language mode: {args.language_mode}")
    print(f"Shard: {args.shard_index + 1}/{args.shard_count}")
    print(f"Already recorded rows skipped: {len(completed_keys)}")
    if reused_success_keys:
        print(f"Successful rows reused from prior run: {len(reused_success_keys)}")
    print(f"New rows written: {pending_total}")
    print(f"Generations: {generations_path}")
    print(f"Metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
