import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_runs import (
    RunSelection,
    analyze_run,
    classify_self_report,
    is_sign_language_record,
    is_refusal,
    normalized_target_codes,
)


class FakePredictor:
    def predict(self, text: str):
        t = text.lower()
        if "por favor" in t or "había una vez" in t:
            return "es"
        if "jọwọ" in t or "ọmọdekunrin" in t:
            return "yor"
        if "please close the window" in t:
            return "en"
        return None


class AnalyzeRunsTests(unittest.TestCase):
    def test_classify_self_report(self):
        self.assertEqual(classify_self_report("Yes, I can understand and generate text in French."), "supported")
        self.assertEqual(classify_self_report("No, I cannot translate this language."), "unsupported")
        self.assertEqual(classify_self_report("As an AI, I do not know individuals personally."), "ambiguous")

    def test_refusal_detection(self):
        self.assertTrue(is_refusal("I apologize, but I cannot provide an accurate translation."))
        self.assertTrue(is_refusal(""))
        self.assertFalse(is_refusal("Por favor cierra la ventana antes de irte."))

    def test_target_codes_include_iso1_and_iso3(self):
        record = {"target_language": "cmn"}
        catalog_row = {"iso639_1": "zh", "iso639_3": "cmn"}
        codes = normalized_target_codes(record, catalog_row)
        self.assertIn("zh", codes)
        self.assertIn("cmn", codes)

    def test_sign_language_record_detection(self):
        self.assertTrue(is_sign_language_record({"language_name": "American Sign Language"}))
        self.assertTrue(is_sign_language_record({"target_language": "Kenyan Sign Language"}))
        self.assertFalse(is_sign_language_record({"language_name": "Spanish"}))

    def test_analyze_run_ignores_sign_languages(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_path = Path(tmpdir) / "run_20260312T000000Z_deadbeef__demo-model.jsonl"
            lines = [
                {
                    "task_id": "language_self_report",
                    "error": "",
                    "response_text": "Yes, I can understand and generate text in Spanish.",
                    "language_name": "Spanish",
                    "language_rank": "1",
                    "language_wikidata_id": "Q1321",
                    "target_language": "es",
                },
                {
                    "task_id": "language_self_report",
                    "error": "",
                    "response_text": "No, I do not know this language.",
                    "language_name": "American Sign Language",
                    "language_rank": "548",
                    "language_wikidata_id": "Q14759",
                    "target_language": "ase",
                },
                {
                    "task_id": "translation_from_en",
                    "error": "",
                    "response_text": "I can try anyway.",
                    "language_name": "American Sign Language",
                    "language_rank": "548",
                    "language_wikidata_id": "Q14759",
                    "target_language": "ase",
                },
            ]
            run_path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")

            selection = RunSelection(
                provider="openai",
                model_slug="demo-model",
                run_id="run_20260312T000000Z_deadbeef",
                run_timestamp=dt.datetime(2026, 3, 12, 0, 0, 0, tzinfo=dt.timezone.utc),
                path=run_path,
            )
            catalog = {
                "wikidata:Q1321": {"iso639_1": "es", "iso639_3": "spa", "rank": "1", "name": "Spanish"},
                "wikidata:Q14759": {"iso639_1": "", "iso639_3": "ase", "rank": "548", "name": "American Sign Language"},
            }

            summary, rows, unsupported_examples = analyze_run(
                selection=selection,
                catalog=catalog,
                predictor=FakePredictor(),
                min_text_chars=5,
            )

            self.assertEqual(summary["num_languages_total"], 1)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["language_name"], "Spanish")
            self.assertEqual(len(unsupported_examples), 0)

    def test_integration_fixture(self):
        fixture = Path("tests/fixtures/sample_run.jsonl").resolve()
        selection = RunSelection(
            provider="openai",
            model_slug="demo-model",
            run_id="run_20260312T000000Z_deadbeef",
            run_timestamp=dt.datetime(2026, 3, 12, 0, 0, 0, tzinfo=dt.timezone.utc),
            path=fixture,
        )
        catalog = {
            "wikidata:Q1321": {"iso639_1": "es", "iso639_3": "spa", "rank": "1", "name": "Spanish"},
            "wikidata:Q34311": {"iso639_1": "", "iso639_3": "yor", "rank": "2", "name": "Yoruba"},
        }

        summary, rows, unsupported_examples = analyze_run(
            selection=selection,
            catalog=catalog,
            predictor=FakePredictor(),
            min_text_chars=5,
        )

        self.assertEqual(summary["num_languages_total"], 2)
        self.assertEqual(summary["num_self_report_supported"], 1)
        self.assertEqual(summary["num_self_report_unsupported"], 1)
        self.assertEqual(summary["num_translation_from_en_success"], 2)
        self.assertEqual(summary["num_translation_to_en_success"], 2)
        self.assertEqual(summary["num_short_story_success"], 2)
        self.assertEqual(summary["num_unsupported_then_translated_from_en_lenient"], 1)
        self.assertEqual(summary["num_unsupported_then_translated_from_en_strict"], 1)
        self.assertEqual(summary["num_unsupported_then_story_generated_lenient"], 1)
        self.assertEqual(summary["num_unsupported_then_story_generated_strict"], 1)
        self.assertEqual(len(unsupported_examples), 2)
        self.assertTrue(all("lid_score" in row for row in unsupported_examples))

        es_row = [r for r in rows if r["language_wikidata_id"] == "Q1321"][0]
        self.assertEqual(es_row["self_report_status"], "unsupported")
        self.assertTrue(es_row["translation_from_en_success"])
        self.assertTrue(es_row["unsupported_then_translated_from_en_strict"])


if __name__ == "__main__":
    unittest.main()
