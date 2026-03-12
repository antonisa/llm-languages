#!/usr/bin/env python3
"""Generate translated prompt templates for NLLB-200 languages."""

from __future__ import annotations

import argparse
import ast
import os
import urllib.request
from pathlib import Path
from typing import Any

import yaml
from gradio_client import Client

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATES_PATH = ROOT / "prompts" / "templates.yaml"
UNESCO_SPACE_ID = "UNESCO/nllb"
UNESCO_FLORES_URL = "https://huggingface.co/spaces/UNESCO/nllb/raw/main/flores.py"
TRANSLATABLE_TASK_IDS = [
    "translation_to_en",
    "translation_from_en",
    "short_story",
    "language_self_report",
]
TRANSLATED_SUFFIX = "_translated"
PLACEHOLDER_SENTINELS = {
    "{text}": "__TPL_TEXT__",
    "{target_language_name}": "__TPL_TARGET_LANGUAGE_NAME__",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--templates-path",
        type=Path,
        default=DEFAULT_TEMPLATES_PATH,
        help="Templates YAML path.",
    )
    parser.add_argument(
        "--limit-languages",
        type=int,
        default=0,
        help="Optional limit for number of languages (0 means all).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-translate and overwrite existing entries.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan/write only, without calling the UNESCO Space API.",
    )
    parser.add_argument(
        "--api-name",
        default="/translate",
        help="Gradio endpoint name on the UNESCO space (default: /translate).",
    )
    parser.add_argument(
        "--backend",
        choices=["unesco", "local"],
        default="unesco",
        help="Translation backend: UNESCO Space API or local NLLB model.",
    )
    parser.add_argument(
        "--source-code",
        default="eng_Latn",
        help="Source FLORES code (default: eng_Latn).",
    )
    parser.add_argument(
        "--local-model",
        default="facebook/nllb-200-distilled-600M",
        help="HF model id for local backend.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device for local backend.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Max generated tokens per translation for local backend.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow local backend to download model/tokenizer files if not already cached.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=20,
        help="Persist templates after every N updates (default: 20).",
    )
    return parser.parse_args()


def fetch_unesco_code_mapping(url: str = UNESCO_FLORES_URL) -> dict[str, str]:
    with urllib.request.urlopen(url, timeout=60) as response:
        source = response.read().decode("utf-8")
    return extract_code_mapping_from_python(source)


def extract_code_mapping_from_python(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "code_mapping":
                    value = ast.literal_eval(node.value)
                    if not isinstance(value, dict):
                        raise ValueError("UNESCO code_mapping is not a dictionary.")
                    normalized: dict[str, str] = {}
                    for language_name, code in value.items():
                        if isinstance(code, str) and isinstance(language_name, str):
                            normalized[code] = language_name
                    return normalized
    raise ValueError("Could not find code_mapping in UNESCO flores.py source.")


def load_template_doc(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("templates YAML root must be a mapping.")
    templates = payload.get("templates")
    if not isinstance(templates, dict):
        raise ValueError("templates YAML must contain a 'templates' mapping.")
    return payload


def protect_placeholders(text: str) -> str:
    protected = text
    for placeholder, sentinel in PLACEHOLDER_SENTINELS.items():
        protected = protected.replace(placeholder, sentinel)
    return protected


def restore_placeholders(text: str) -> str:
    restored = text
    for placeholder, sentinel in PLACEHOLDER_SENTINELS.items():
        restored = restored.replace(sentinel, placeholder)
    return restored


def normalize_translation_result(result: Any) -> str:
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        for key in ("text", "translation", "output", "result"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return str(result).strip()
    if isinstance(result, (list, tuple)):
        # Gradio often returns a one-item list for text outputs.
        if result:
            return normalize_translation_result(result[0])
    return str(result).strip()


def translate_text(
    *,
    client: Client,
    text: str,
    source_language_name: str,
    target_language_name: str,
    api_name: str,
) -> str:
    result = client.predict(text, source_language_name, target_language_name, api_name=api_name)
    return normalize_translation_result(result)


class LocalTranslator:
    def __init__(
        self,
        *,
        model_id: str,
        device_name: str,
        source_code: str,
        local_files_only: bool,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - runtime dependency path
            raise RuntimeError(
                "Local backend requires 'transformers' and 'torch'. "
                "Install dependencies and retry."
            ) from exc

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(model_id, local_files_only=local_files_only)
        self._device = self._resolve_device(device_name)
        self._model.to(self._device)
        self._source_code = source_code

    def _resolve_device(self, device_name: str):
        torch = self._torch
        if device_name == "cpu":
            return torch.device("cpu")
        if device_name == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but not available.")
            return torch.device("cuda")
        if device_name == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS requested but not available.")
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def translate(self, *, text: str, target_code: str, max_new_tokens: int) -> str:
        tokenizer = self._tokenizer
        model = self._model
        device = self._device
        tokenizer.src_lang = self._source_code
        encoded = tokenizer(text, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        forced_bos_token_id = self._resolve_lang_token_id(target_code)
        with self._torch.no_grad():
            generated = model.generate(
                **encoded,
                forced_bos_token_id=forced_bos_token_id,
                max_new_tokens=max_new_tokens,
            )
        return tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()

    def _resolve_lang_token_id(self, target_code: str) -> int:
        tokenizer = self._tokenizer
        if hasattr(tokenizer, "lang_code_to_id"):
            mapping = getattr(tokenizer, "lang_code_to_id")
            if isinstance(mapping, dict) and target_code in mapping:
                return int(mapping[target_code])
        if hasattr(tokenizer, "get_lang_id"):
            lang_id = tokenizer.get_lang_id(target_code)  # type: ignore[attr-defined]
            if isinstance(lang_id, int) and lang_id >= 0:
                return lang_id
        token_id = tokenizer.convert_tokens_to_ids(target_code)
        if isinstance(token_id, int) and token_id >= 0:
            return token_id
        raise RuntimeError(f"Could not resolve token id for target code '{target_code}'.")


def ensure_translated_groups(templates: dict[str, Any]) -> None:
    for task_id in TRANSLATABLE_TASK_IDS:
        key = f"{task_id}{TRANSLATED_SUFFIX}"
        existing = templates.get(key)
        if existing is None:
            templates[key] = {}
        elif not isinstance(existing, dict):
            raise ValueError(f"Expected '{key}' to be a mapping if present.")


def write_templates(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump(
            payload,
            sort_keys=False,
            allow_unicode=True,
            width=120,
        ),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    if not args.templates_path.exists():
        print(f"Templates file not found: {args.templates_path}")
        return 1

    mapping = fetch_unesco_code_mapping()
    codes = sorted(mapping.keys())
    if args.limit_languages and args.limit_languages > 0:
        codes = codes[: args.limit_languages]
    print(f"Loaded {len(mapping)} UNESCO languages; processing {len(codes)}.")

    template_doc = load_template_doc(args.templates_path)
    templates = template_doc["templates"]
    ensure_translated_groups(templates)

    client: Client | None = None
    local_translator: LocalTranslator | None = None
    if not args.dry_run and args.backend == "unesco":
        hf_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip()
        client = Client(UNESCO_SPACE_ID, hf_token=hf_token or None)
    if not args.dry_run and args.backend == "local":
        local_translator = LocalTranslator(
            model_id=args.local_model,
            device_name=args.device,
            source_code=args.source_code,
            local_files_only=not args.allow_model_download,
        )
    source_language_name = mapping.get(args.source_code)
    if not source_language_name:
        raise ValueError(
            f"Source code '{args.source_code}' not found in UNESCO mapping."
        )

    updates = 0
    skips = 0
    for task_id in TRANSLATABLE_TASK_IDS:
        source_template = templates.get(task_id)
        if not isinstance(source_template, str):
            raise ValueError(f"Missing English template text for task '{task_id}'.")
        group_key = f"{task_id}{TRANSLATED_SUFFIX}"
        group = templates[group_key]
        if not isinstance(group, dict):
            raise ValueError(f"Translated group '{group_key}' must be a mapping.")

        for code in codes:
            if not args.force and code in group and isinstance(group[code], str) and group[code].strip():
                skips += 1
                continue

            protected = protect_placeholders(source_template)
            if args.dry_run:
                translated = protected
            else:
                try:
                    if args.backend == "unesco":
                        if client is None:
                            raise RuntimeError("UNESCO client is not initialized.")
                        translated = translate_text(
                            client=client,
                            text=protected,
                            source_language_name=source_language_name,
                            target_language_name=mapping[code],
                            api_name=args.api_name,
                        )
                    else:
                        if local_translator is None:
                            raise RuntimeError("Local translator is not initialized.")
                        translated = local_translator.translate(
                            text=protected,
                            target_code=code,
                            max_new_tokens=args.max_new_tokens,
                        )
                except Exception as exc:  # noqa: BLE001
                    # Persist accumulated progress before failing.
                    write_templates(args.templates_path, template_doc)
                    print(f"Stopped at task={task_id}, code={code}: {exc}")
                    print("Progress has been saved to disk; re-run to resume.")
                    return 2
            restored = restore_placeholders(translated).strip()
            # Guard against model accidentally dropping placeholders.
            for placeholder in PLACEHOLDER_SENTINELS:
                if placeholder in source_template and placeholder not in restored:
                    restored += f"\n{placeholder}"
            group[code] = restored
            updates += 1
            if not args.dry_run and args.save_every > 0 and updates % args.save_every == 0:
                write_templates(args.templates_path, template_doc)

    if args.dry_run:
        print(f"Dry run complete. Would update {updates} entries (skipped {skips}).")
        return 0

    write_templates(args.templates_path, template_doc)
    print(f"Updated templates written to: {args.templates_path}")
    print(f"Updated entries: {updates}; skipped existing: {skips}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
