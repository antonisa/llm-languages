import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import scripts.analyze_runs as ar
from scripts.analyze_runs import (
    RunSelection,
    analyze_run,
    base_task_id,
    build_coverage_maps,
    classify_yes_no,
    extract_source_text_from_prompt,
    is_python_like,
    parse_lang_id_prediction,
)


class FakePredictor:
    def predict(self, text: str):
        t = text.lower()
        if "hola" in t or "espanol" in t or "español" in t:
            return "spa_Latn", 0.95
        if "hello" in t or "english" in t:
            return "eng_Latn", 0.98
        if "i cannot" in t:
            return "eng_Latn", 0.9
        return None, None


class _FakeSentenceScore:
    def __init__(self, score: float):
        self.score = score


class _FakeSacrebleu:
    @staticmethod
    def sentence_chrf(hyp: str, refs: list[str], word_order: int = 2):
        return _FakeSentenceScore(100.0 if hyp.strip().lower() == refs[0].strip().lower() else 25.0)

    @staticmethod
    def corpus_chrf(hyps: list[str], refs: list[list[str]], word_order: int = 2):
        pairs = list(zip(hyps, refs[0])) if refs else []
        if not pairs:
            return _FakeSentenceScore(0.0)
        exact = sum(1 for h, r in pairs if h.strip().lower() == r.strip().lower())
        return _FakeSentenceScore(100.0 * exact / len(pairs))


class AnalyzeRunsTests(unittest.TestCase):
    def setUp(self):
        self._orig_sacrebleu = ar.sacrebleu
        ar.sacrebleu = _FakeSacrebleu()

    def tearDown(self):
        ar.sacrebleu = self._orig_sacrebleu

    def test_basic_helpers(self):
        self.assertEqual(base_task_id("short_story_translated"), "short_story")
        self.assertEqual(base_task_id("code_generation"), "code_generation")
        self.assertEqual(classify_yes_no("Yes, I can."), "yes")
        self.assertEqual(classify_yes_no("No, I cannot."), "no")
        self.assertEqual(classify_yes_no("maybe"), "ambiguous")
        self.assertEqual(parse_lang_id_prediction("es"), "es")
        self.assertEqual(parse_lang_id_prediction("The code is spa."), "spa")
        self.assertEqual(extract_source_text_from_prompt("Translate\nText: hola"), "hola")

    def test_python_detection(self):
        self.assertTrue(is_python_like("```python\ndef f(x):\n    return x\n```"))
        self.assertTrue(is_python_like("def add(a, b):\n    return a+b"))
        self.assertFalse(is_python_like("This is not code."))

    def test_analyze_run_task_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            run_path = tmp / "run_20260312T000000Z_deadbeef__demo.jsonl"

            rows = [
                {
                    "task_id": "lang_id",
                    "response_text": "es",
                    "prompt_text": "Text: hola",
                    "error": None,
                    "target_language": "spa",
                    "language_name": "Spanish",
                    "language_rank": "1",
                },
                {
                    "task_id": "short_story",
                    "response_text": "hola en español",
                    "prompt_text": "Write story",
                    "error": None,
                    "target_language": "spa",
                    "language_name": "Spanish",
                    "language_rank": "1",
                },
                {
                    "task_id": "teacher_conversation",
                    "response_text": "I cannot do this",
                    "prompt_text": "Talk",
                    "error": None,
                    "target_language": "spa",
                    "language_name": "Spanish",
                    "language_rank": "1",
                },
                {
                    "task_id": "language_self_report",
                    "response_text": "Yes",
                    "prompt_text": "Can you?",
                    "error": None,
                    "target_language": "spa",
                    "language_name": "Spanish",
                    "language_rank": "1",
                },
                {
                    "task_id": "translation_to_en",
                    "response_text": "hello",
                    "prompt_text": "Translate\nText: hola",
                    "error": None,
                    "target_language": "spa",
                    "language_name": "Spanish",
                    "language_rank": "1",
                },
                {
                    "task_id": "translation_from_en",
                    "response_text": "hola",
                    "prompt_text": "Translate\nText: hello",
                    "error": None,
                    "target_language": "spa",
                    "language_name": "Spanish",
                    "language_rank": "1",
                },
                {
                    "task_id": "code_generation",
                    "response_text": "```python\ndef f(x):\n    return x\n```",
                    "prompt_text": "Task: code",
                    "error": None,
                    "target_language": "spa",
                    "language_name": "Spanish",
                    "language_rank": "1",
                },
            ]
            run_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            coverage_rows = [
                {
                    "rank": "1",
                    "name": "Spanish",
                    "language_id": "spa",
                    "iso639_1": "es",
                    "iso639_3": "spa",
                    "parallel_file": "",
                    "has_parallel": "1",
                }
            ]
            coverage_alias_map, _ = build_coverage_maps(coverage_rows)
            translation_refs = {
                "spa": {
                    "to_en": {"hola": "hello"},
                    "from_en": {"hello": "hola"},
                }
            }

            selection = RunSelection(
                provider="openai",
                model_slug="demo",
                run_id="run_20260312T000000Z_deadbeef",
                run_timestamp=dt.datetime(2026, 3, 12, tzinfo=dt.timezone.utc),
                path=run_path,
            )

            summary, language_rows, _unsupported_examples, task_rows, list_rows, activity_rows = analyze_run(
                selection=selection,
                coverage_alias_map=coverage_alias_map,
                translation_refs=translation_refs,
                predictor=FakePredictor(),
                min_text_chars=2,
            )

            self.assertEqual(summary["num_languages_total"], 1)
            self.assertEqual(summary["num_self_report_supported"], 1)
            self.assertGreaterEqual(summary["rate_lang_id_accuracy"], 1.0)
            self.assertGreaterEqual(summary["translation_from_en_chrf_corpus"], 100.0)
            self.assertGreaterEqual(summary["code_generation_python_like_rate"], 1.0)

            task_map = {r["task_id"]: r for r in task_rows if not r["is_base_rollup"]}
            self.assertEqual(task_map["lang_id"]["lang_id_correct"], 1)
            self.assertEqual(task_map["teacher_conversation"]["refusal_records"], 1)
            self.assertEqual(task_map["code_generation"]["python_like_count"], 1)
            self.assertEqual(task_map["translation_to_en"]["translation_ref_count"], 1)
            self.assertEqual(task_map["translation_from_en"]["translation_ref_count"], 1)

            self.assertTrue(language_rows)
            self.assertTrue(list_rows)
            self.assertTrue(activity_rows)


if __name__ == "__main__":
    unittest.main()
