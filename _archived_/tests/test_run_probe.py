import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from scripts.run_probe import (
    api_key_env_for_provider,
    backfill_missing_metrics,
    build_jobs,
    build_translated_inventory_jobs,
    discover_base_task_ids,
    extract_anthropic_text,
    metrics_record_from_generation,
    parse_args,
    record_key,
    shard_jobs,
)
from scripts.template_catalog import build_language_code_maps


class RunProbeJobBuildTests(unittest.TestCase):
    def test_discover_base_task_ids_excludes_translated(self):
        templates = {
            "lang_id": "a",
            "translation_to_en": "b",
            "teacher_conversation": "c",
            "translation_to_en_translated": "ignored",
        }
        task_ids = discover_base_task_ids(templates)
        self.assertEqual(task_ids, ["lang_id", "translation_to_en", "teacher_conversation"])

    def test_build_jobs_sampling_and_variants(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mono = tmp / "spa.txt"
            mono.write_text("uno\ndos\n", encoding="utf-8")
            parallel = tmp / "en-spa.tsv"
            parallel.write_text(
                "hello\thola\nbye\tadios\n",
                encoding="utf-8",
            )
            code = tmp / "spa_code.txt"
            code.write_text("Prompt A\nPrompt B\n", encoding="utf-8")

            templates = {
                "lang_id": "LID:{text}",
                "translation_to_en": "TO_EN:{text}",
                "translation_from_en": "FROM_EN:{text}",
                "short_story": "STORY:{target_language_name}",
                "language_self_report": "SELF:{target_language_name}",
                "teacher_conversation": "TEACH:{target_language_name}",
                "code_generation": "CODE:{text}",
            }
            translated_templates = {
                "translation_to_en_translated": {"spa_Latn": "TO_EN_TR:{text}"},
                "translation_from_en_translated": {"spa_Latn": "FROM_EN_TR:{text}"},
                "teacher_conversation_translated": {"spa_Latn": "TEACH_TR:{target_language_name}"},
            }
            iso3_to_code, iso1_to_code = build_language_code_maps({"spa_Latn"})
            language_row = {
                "rank": "5",
                "name": "Spanish",
                "language_id": "spa",
                "iso639_3": "spa",
                "has_parallel": "1",
                "monolingual_file": str(mono),
                "parallel_file": str(parallel),
                "has_code": "1",
                "code_file": str(code),
            }

            jobs = build_jobs(
                languages=[language_row],
                templates=templates,
                translated_templates=translated_templates,
                iso3_to_code=iso3_to_code,
                iso1_to_code=iso1_to_code,
                seed=42,
                polywrite_cache_dir=tmp,
                polywrite_max_prompts_per_language=0,
                polywrite_min_bleu=20.0,
            )
            task_ids = [job["task_id"] for job in jobs]
            self.assertIn("translation_to_en", task_ids)
            self.assertIn("translation_to_en_translated", task_ids)
            self.assertIn("translation_from_en", task_ids)
            self.assertIn("translation_from_en_translated", task_ids)
            self.assertIn("teacher_conversation_translated", task_ids)
            self.assertIn("code_generation", task_ids)

            to_en = [j for j in jobs if j["task_id"] == "translation_to_en"][0]
            to_en_tr = [j for j in jobs if j["task_id"] == "translation_to_en_translated"][0]
            from_en = [j for j in jobs if j["task_id"] == "translation_from_en"][0]
            from_en_tr = [j for j in jobs if j["task_id"] == "translation_from_en_translated"][0]

            self.assertEqual(to_en["prompt_text"].split(":", 1)[1], to_en_tr["prompt_text"].split(":", 1)[1])
            self.assertEqual(from_en["prompt_text"].split(":", 1)[1], from_en_tr["prompt_text"].split(":", 1)[1])
            code_job = [j for j in jobs if j["task_id"] == "code_generation"][0]
            self.assertIn(code_job["prompt_text"].split(":", 1)[1], {"Prompt A", "Prompt B"})

    def test_translation_jobs_marked_skipped_without_parallel(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mono = tmp / "eng.txt"
            mono.write_text("sample text\n", encoding="utf-8")

            templates = {
                "lang_id": "LID:{text}",
                "translation_to_en": "TO_EN:{text}",
                "translation_from_en": "FROM_EN:{text}",
                "short_story": "STORY",
                "language_self_report": "SELF",
                "teacher_conversation": "TEACH",
                "code_generation": "CODE:{text}",
            }
            translated_templates = {
                "translation_to_en_translated": {"eng_Latn": "TO_EN_TR:{text}"},
                "translation_from_en_translated": {"eng_Latn": "FROM_EN_TR:{text}"},
            }
            iso3_to_code, iso1_to_code = build_language_code_maps({"eng_Latn"})
            language_row = {
                "rank": "3",
                "name": "English",
                "language_id": "eng",
                "iso639_3": "eng",
                "has_parallel": "0",
                "monolingual_file": str(mono),
                "parallel_file": "",
                "has_code": "0",
                "code_file": "",
            }

            jobs = build_jobs(
                languages=[language_row],
                templates=templates,
                translated_templates=translated_templates,
                iso3_to_code=iso3_to_code,
                iso1_to_code=iso1_to_code,
                seed=42,
                polywrite_cache_dir=tmp,
                polywrite_max_prompts_per_language=0,
                polywrite_min_bleu=20.0,
            )
            translation_jobs = [j for j in jobs if j["task_id"].startswith("translation_")]
            self.assertTrue(translation_jobs)
            self.assertTrue(all(j.get("skip_error") for j in translation_jobs))
            code_job = [j for j in jobs if j["task_id"] == "code_generation"][0]
            self.assertTrue(code_job.get("skip_error"))

    def test_sampling_is_deterministic_with_seed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mono = tmp / "zho.txt"
            mono.write_text("line1\nline2\nline3\n", encoding="utf-8")
            parallel = tmp / "en-zho.tsv"
            parallel.write_text("a\t甲\nb\t乙\nc\t丙\n", encoding="utf-8")
            code = tmp / "zho_code.txt"
            code.write_text("P1\nP2\nP3\n", encoding="utf-8")

            templates = {
                "lang_id": "LID:{text}",
                "translation_to_en": "TO_EN:{text}",
                "translation_from_en": "FROM_EN:{text}",
                "short_story": "STORY",
                "language_self_report": "SELF",
                "teacher_conversation": "TEACH",
                "code_generation": "CODE:{text}",
            }
            translated_templates: dict[str, dict[str, str]] = {}
            iso3_to_code, iso1_to_code = build_language_code_maps(set())
            language_row = {
                "rank": "1",
                "name": "Chinese",
                "language_id": "zho",
                "iso639_3": "zho",
                "has_parallel": "1",
                "monolingual_file": str(mono),
                "parallel_file": str(parallel),
                "has_code": "1",
                "code_file": str(code),
            }

            jobs1 = build_jobs(
                languages=[language_row],
                templates=templates,
                translated_templates=translated_templates,
                iso3_to_code=iso3_to_code,
                iso1_to_code=iso1_to_code,
                seed=42,
                polywrite_cache_dir=tmp,
                polywrite_max_prompts_per_language=0,
                polywrite_min_bleu=20.0,
            )
            jobs2 = build_jobs(
                languages=[language_row],
                templates=templates,
                translated_templates=translated_templates,
                iso3_to_code=iso3_to_code,
                iso1_to_code=iso1_to_code,
                seed=42,
                polywrite_cache_dir=tmp,
                polywrite_max_prompts_per_language=0,
                polywrite_min_bleu=20.0,
            )
            self.assertEqual([j["prompt_text"] for j in jobs1], [j["prompt_text"] for j in jobs2])

    def test_build_jobs_respects_selected_task_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mono = tmp / "spa.txt"
            mono.write_text("uno\ndos\n", encoding="utf-8")
            parallel = tmp / "en-spa.tsv"
            parallel.write_text("hello\thola\n", encoding="utf-8")
            code = tmp / "spa_code.txt"
            code.write_text("Prompt A\nPrompt B\n", encoding="utf-8")

            templates = {
                "lang_id": "LID:{text}",
                "translation_to_en": "TO_EN:{text}",
                "translation_from_en": "FROM_EN:{text}",
                "short_story": "STORY:{target_language_name}",
                "language_self_report": "SELF:{target_language_name}",
                "teacher_conversation": "TEACH:{target_language_name}",
                "code_generation": "CODE:{text}",
            }
            translated_templates = {
                "translation_to_en_translated": {"spa_Latn": "TO_EN_TR:{text}"},
            }
            iso3_to_code, iso1_to_code = build_language_code_maps({"spa_Latn"})
            language_row = {
                "rank": "5",
                "name": "Spanish",
                "language_id": "spa",
                "iso639_3": "spa",
                "has_parallel": "1",
                "monolingual_file": str(mono),
                "parallel_file": str(parallel),
                "has_code": "1",
                "code_file": str(code),
            }

            jobs = build_jobs(
                languages=[language_row],
                templates=templates,
                translated_templates=translated_templates,
                iso3_to_code=iso3_to_code,
                iso1_to_code=iso1_to_code,
                seed=42,
                polywrite_cache_dir=tmp,
                polywrite_max_prompts_per_language=0,
                polywrite_min_bleu=20.0,
                selected_task_ids=["translation_to_en", "code_generation"],
            )
            task_ids = [job["task_id"] for job in jobs]
            self.assertEqual(task_ids, ["translation_to_en", "translation_to_en_translated", "code_generation"])

    def test_build_translated_inventory_jobs_uses_inventory_plus_english(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            eng_mono = tmp / "eng.txt"
            eng_mono.write_text("hello there\n", encoding="utf-8")
            spa_parallel = tmp / "en-spa.tsv"
            spa_parallel.write_text("hello\thola\n", encoding="utf-8")
            eng_code = tmp / "eng_code.txt"
            eng_code.write_text("Implement fizz buzz\n", encoding="utf-8")
            spa_code = tmp / "spa_code.txt"
            spa_code.write_text("Implementa fizz buzz\n", encoding="utf-8")

            templates = {
                "translation_to_en": "TO_EN:{text}",
                "code_generation": "CODE:{text}",
                "lang_id": "LID:{text}",
            }
            translated_templates = {
                "translation_to_en_translated": {"spa_Latn": "TO_EN_TR:{text}"},
                "code_generation_translated": {"spa_Latn": "CODE_TR:{text}"},
            }
            iso3_to_code, iso1_to_code = build_language_code_maps({"spa_Latn", "eng_Latn"})
            english_row = {
                "rank": "1",
                "name": "English",
                "language_id": "eng",
                "iso639_3": "eng",
                "monolingual_file": str(eng_mono),
                "has_parallel": "0",
                "parallel_file": "",
                "has_code": "1",
                "code_file": str(eng_code),
            }
            spanish_row = {
                "rank": "2",
                "name": "Spanish",
                "language_id": "spa",
                "iso639_3": "spa",
                "has_parallel": "1",
                "parallel_file": str(spa_parallel),
                "monolingual_file": str(eng_mono),
                "has_code": "1",
                "code_file": str(spa_code),
            }
            jobs = build_translated_inventory_jobs(
                languages=[english_row, spanish_row],
                templates=templates,
                translated_templates=translated_templates,
                iso3_to_code=iso3_to_code,
                iso1_to_code=iso1_to_code,
                seed=42,
                polywrite_cache_dir=tmp,
                polywrite_max_prompts_per_language=0,
                polywrite_min_bleu=20.0,
                selected_task_ids=["translation_to_en", "code_generation", "lang_id"],
            )
            task_ids = [job["task_id"] for job in jobs]
            self.assertEqual(
                task_ids,
                [
                    "translation_to_en",
                    "translation_to_en_translated",
                    "code_generation",
                    "code_generation_translated",
                    "lang_id",
                ],
            )
            self.assertEqual(jobs[0]["prompt_variant"], "english")
            self.assertEqual(jobs[1]["prompt_variant"], "translated")
            self.assertEqual(jobs[1]["prompt_language"], "spa_Latn")
            self.assertEqual(jobs[-1]["item_id"], "lang_id_eng")

    def test_build_translated_inventory_jobs_expands_polywrite_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            templates = {
                "polywrite": "{text}",
            }
            translated_templates = {}
            iso3_to_code, iso1_to_code = build_language_code_maps({"spa_Latn"})
            spanish_row = {
                "rank": "2",
                "name": "Spanish",
                "language_id": "spa",
                "iso639_3": "spa",
            }
            fake_rows = [
                {
                    "uuid": "u1",
                    "category": "Character",
                    "name": "Prompt 1",
                    "prompt_en": "Write a poem.",
                    "prompt_translated": "Escribe un poema.",
                },
                {
                    "uuid": "u2",
                    "category": "Conceptual",
                    "name": "Prompt 2",
                    "prompt_en": "Write a letter.",
                    "prompt_translated": "Escribe una carta.",
                },
            ]
            with patch("scripts.run_probe.load_polywrite_rows", return_value=(fake_rows, None)):
                jobs = build_translated_inventory_jobs(
                    languages=[spanish_row],
                    templates=templates,
                    translated_templates=translated_templates,
                    iso3_to_code=iso3_to_code,
                    iso1_to_code=iso1_to_code,
                    seed=42,
                    polywrite_cache_dir=tmp,
                    polywrite_max_prompts_per_language=0,
                    polywrite_min_bleu=20.0,
                    selected_task_ids=["polywrite"],
                )
            self.assertEqual([job["task_id"] for job in jobs], ["polywrite", "polywrite_translated", "polywrite", "polywrite_translated"])
            self.assertEqual(jobs[0]["prompt_language"], "eng")
            self.assertEqual(jobs[1]["prompt_language"], "spa_Latn")
            self.assertEqual(jobs[0]["prompt_text"], "Write a poem.")
            self.assertEqual(jobs[1]["prompt_text"], "Escribe un poema.")
            self.assertEqual(jobs[0]["polywrite_uuid"], "u1")
            self.assertEqual(jobs[1]["polywrite_category"], "Character")

    def test_shard_jobs_filters_deterministically(self):
        jobs = [
            {"task_id": "a", "item_id": "1"},
            {"task_id": "a", "item_id": "2"},
            {"task_id": "a", "item_id": "3"},
            {"task_id": "a", "item_id": "4"},
            {"task_id": "a", "item_id": "5"},
        ]
        shard = shard_jobs(jobs, shard_count=2, shard_index=1)
        self.assertEqual([job["item_id"] for job in shard], ["2", "4"])

    def test_backfill_missing_metrics_from_generations(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            generations = tmp / "gen.jsonl"
            metrics = tmp / "metrics.jsonl"
            generation_record = {
                "run_id": "r1",
                "timestamp_utc": "2026-01-01T00:00:00Z",
                "task_id": "short_story",
                "item_id": "short_story_eng",
                "source_language": "eng",
                "target_language": "eng",
                "model_name": "m",
                "model_provider": "openai",
                "error": None,
                "prompt_language": "eng",
                "prompt_variant": "english",
            }
            generations.write_text(json.dumps(generation_record) + "\n", encoding="utf-8")
            keys = backfill_missing_metrics(generations, metrics)
            self.assertEqual(keys, {record_key("short_story", "short_story_eng")})
            written = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(written), 1)
            self.assertEqual(written[0]["task_id"], "short_story")
            self.assertEqual(written[0]["prompt_variant"], "english")

    def test_metrics_record_from_generation_preserves_prompt_fields(self):
        record = metrics_record_from_generation(
            {
                "run_id": "r1",
                "timestamp_utc": "t",
                "task_id": "code_generation_translated",
                "item_id": "x",
                "source_language": "spa",
                "target_language": "spa",
                "model_name": "m",
                "model_provider": "huggingface",
                "error": None,
                "prompt_language": "spa_Latn",
                "prompt_variant": "translated",
            }
        )
        self.assertEqual(record["prompt_language"], "spa_Latn")
        self.assertEqual(record["prompt_variant"], "translated")


class RunProbeProviderTests(unittest.TestCase):
    def test_api_key_env_for_provider_anthropic(self):
        self.assertEqual(api_key_env_for_provider("anthropic"), "ANTHROPIC_API_KEY")

    def test_api_key_env_for_provider_huggingface(self):
        self.assertEqual(api_key_env_for_provider("huggingface"), "HF_TOKEN")

    def test_extract_anthropic_text_blocks(self):
        payload = {
            "content": [
                {"type": "text", "text": "hello "},
                {"type": "thinking", "text": "ignore"},
                {"type": "text", "text": "world"},
            ]
        }
        self.assertEqual(extract_anthropic_text(payload), "hello world")

    def test_parse_args_accepts_anthropic_provider(self):
        with patch(
            "sys.argv",
            [
                "run_probe.py",
                "--provider",
                "anthropic",
                "--model",
                "claude-3-5-haiku-latest",
                "--top-n",
                "3",
            ],
        ):
            args = parse_args()
        self.assertEqual(args.provider, "anthropic")

    def test_parse_args_accepts_huggingface_provider(self):
        with patch(
            "sys.argv",
            [
                "run_probe.py",
                "--provider",
                "huggingface",
                "--model",
                "meta-llama/Llama-3.2-1B-Instruct",
                "--hf-load-in-8bit",
            ],
        ):
            args = parse_args()
        self.assertEqual(args.provider, "huggingface")
        self.assertTrue(args.hf_load_in_8bit)


if __name__ == "__main__":
    unittest.main()
