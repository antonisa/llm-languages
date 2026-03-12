import tempfile
import unittest
from pathlib import Path

from scripts.run_probe import build_jobs, discover_base_task_ids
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
            )
            jobs2 = build_jobs(
                languages=[language_row],
                templates=templates,
                translated_templates=translated_templates,
                iso3_to_code=iso3_to_code,
                iso1_to_code=iso1_to_code,
                seed=42,
            )
            self.assertEqual([j["prompt_text"] for j in jobs1], [j["prompt_text"] for j in jobs2])


if __name__ == "__main__":
    unittest.main()
