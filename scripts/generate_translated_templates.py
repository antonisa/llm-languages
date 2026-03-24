#!/usr/bin/env python3
"""Generate translated prompt templates locally with NLLB."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATES_PATH = ROOT / "prompts" / "templates.yaml"
TRANSLATABLE_TASK_IDS = [
    "translation_to_en",
    "translation_from_en",
    "short_story",
    "teacher_conversation",
    "code_generation",
]
TRANSLATED_SUFFIX = "_translated"
PLACEHOLDER_SENTINELS = {
    "{text}": "[[TPL_TEXT]]",
    "{target_language_name}": "[[TPL_TARGET_LANGUAGE_NAME]]",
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
        help="Plan/write only, without calling the local translation model.",
    )
    parser.add_argument(
        "--source-code",
        default="eng_Latn",
        help="Source FLORES code (default: eng_Latn).",
    )
    parser.add_argument(
        "--local-model",
        default="facebook/nllb-200-3.3B",
        help="HF model id for local translation.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device for local translation.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Max generated tokens per translation.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional Hugging Face cache directory. Prefer a scratch-backed path on the cluster.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="Number of task templates to translate together for one target language.",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=["auto", "sdpa", "eager"],
        default="auto",
        help="Optional transformers attention implementation override.",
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


class LocalTranslator:
    def __init__(
        self,
        *,
        model_id: str,
        device_name: str,
        source_code: str,
        local_files_only: bool,
        cache_dir: Path | None,
        attn_implementation: str,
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
        self._device = self._resolve_device(device_name)
        if self._device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            if getattr(torch.backends, "cudnn", None) is not None:
                torch.backends.cudnn.allow_tf32 = True
        cache_dir_str = str(cache_dir) if cache_dir else None
        tokenizer_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
        model_kwargs: dict[str, Any] = {
            "local_files_only": local_files_only,
            "low_cpu_mem_usage": True,
        }
        if cache_dir_str:
            tokenizer_kwargs["cache_dir"] = cache_dir_str
            model_kwargs["cache_dir"] = cache_dir_str
        if attn_implementation != "auto":
            model_kwargs["attn_implementation"] = attn_implementation
        if self._device.type in {"cuda", "mps"}:
            model_kwargs["torch_dtype"] = torch.float16
        self._tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(model_id, **model_kwargs)
        self._model.to(self._device)
        self._model.eval()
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

    def translate_many(self, *, texts: list[str], target_code: str, max_new_tokens: int) -> list[str]:
        if not texts:
            return []
        tokenizer = self._tokenizer
        model = self._model
        device = self._device
        tokenizer.src_lang = self._source_code
        encoded = tokenizer(texts, return_tensors="pt", padding=True)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        forced_bos_token_id = self._resolve_lang_token_id(target_code)
        with self._torch.inference_mode():
            generated = model.generate(
                **encoded,
                forced_bos_token_id=forced_bos_token_id,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
            )
        return [text.strip() for text in tokenizer.batch_decode(generated, skip_special_tokens=True)]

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


def collect_target_codes(templates: dict[str, Any]) -> list[str]:
    codes: set[str] = set()
    for key, value in templates.items():
        if not key.endswith(TRANSLATED_SUFFIX):
            continue
        if isinstance(value, dict):
            codes.update(str(code).strip() for code in value.keys() if str(code).strip())
    if not codes:
        raise ValueError("Could not infer target language codes. Seed the templates file with at least one translated group.")
    return sorted(codes)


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

    if args.cache_dir is not None:
        cache_root = args.cache_dir.expanduser().resolve()
        os.environ.setdefault("HF_HOME", str(cache_root))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_root / "hub"))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_root / "transformers"))
        os.environ.setdefault("HF_DATASETS_CACHE", str(cache_root / "datasets"))

    template_doc = load_template_doc(args.templates_path)
    templates = template_doc["templates"]
    ensure_translated_groups(templates)
    codes = collect_target_codes(templates)
    if args.limit_languages and args.limit_languages > 0:
        codes = codes[: args.limit_languages]
    print(f"Loaded {len(codes)} target languages from existing translated groups.")

    local_translator: LocalTranslator | None = None
    if not args.dry_run:
        local_translator = LocalTranslator(
            model_id=args.local_model,
            device_name=args.device,
            source_code=args.source_code,
            local_files_only=not args.allow_model_download,
            cache_dir=args.cache_dir,
            attn_implementation=args.attn_implementation,
        )

    updates = 0
    skips = 0
    task_specs: list[tuple[str, str, str, dict[str, Any]]] = []
    for task_id in TRANSLATABLE_TASK_IDS:
        source_template = templates.get(task_id)
        if not isinstance(source_template, str):
            raise ValueError(f"Missing English template text for task '{task_id}'.")
        group_key = f"{task_id}{TRANSLATED_SUFFIX}"
        group = templates[group_key]
        if not isinstance(group, dict):
            raise ValueError(f"Translated group '{group_key}' must be a mapping.")
        task_specs.append((task_id, source_template, protect_placeholders(source_template), group))

    for code in codes:
        pending_indices: list[int] = []
        batch_texts: list[str] = []
        for idx, (_task_id, _source_template, protected, group) in enumerate(task_specs):
            if not args.force and code in group and isinstance(group[code], str) and group[code].strip():
                skips += 1
                continue
            pending_indices.append(idx)
            batch_texts.append(protected)

        if not pending_indices:
            continue

        if args.dry_run:
            translated_batch = batch_texts
        else:
            if local_translator is None:
                raise RuntimeError("Local translator is not initialized.")
            translated_batch = []
            try:
                for start in range(0, len(batch_texts), max(1, args.batch_size)):
                    chunk = batch_texts[start : start + max(1, args.batch_size)]
                    translated_batch.extend(
                        local_translator.translate_many(
                            texts=chunk,
                            target_code=code,
                            max_new_tokens=args.max_new_tokens,
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                write_templates(args.templates_path, template_doc)
                print(f"Stopped at code={code}: {exc}")
                print("Progress has been saved to disk; re-run to resume.")
                return 2

        for offset, translated in zip(pending_indices, translated_batch):
            task_id, source_template, _protected_template, group = task_specs[offset]
            restored = restore_placeholders(translated).strip()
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
