import unittest

from scripts.build_contradiction_examples_table import (
    build_candidates_for_model,
    build_latex_table,
    choose_main_rows_global_unique_latin,
    is_latin_preferred,
    latex_escape,
    normalize_ws,
    truncate_text,
)


class BuildContradictionExamplesTests(unittest.TestCase):
    def test_normalize_and_truncate(self):
        self.assertEqual(normalize_ws(" a \n  b\tc "), "a b c")
        self.assertEqual(truncate_text("abcdef", 10), "abcdef")
        self.assertEqual(truncate_text("abcdef", 5), "abcd…")
        self.assertEqual(truncate_text("abcdef", 0), "abcdef")

    def test_latex_escape(self):
        text = r"a_b&c%#{}\x"
        escaped = latex_escape(text)
        self.assertIn(r"a\_b", escaped)
        self.assertIn(r"\&", escaped)
        self.assertIn(r"\%", escaped)
        self.assertIn(r"\#", escaped)
        self.assertIn(r"\{", escaped)
        self.assertIn(r"\}", escaped)
        self.assertIn(r"\textbackslash", escaped)

    def test_selection_balances_types_when_available(self):
        records = [
            {
                "task_id": "language_self_report",
                "target_language": "yor",
                "response_text": "No",
                "prompt_text": "self report",
                "item_id": "s1",
            },
            {
                "task_id": "short_story",
                "target_language": "yor",
                "response_text": "Ade went to town.",
                "prompt_text": "story prompt",
                "item_id": "a1",
            },
            {
                "task_id": "short_story",
                "target_language": "lug",
                "response_text": "Some story.",
                "prompt_text": "story prompt lug",
                "item_id": "a2",
            },
            {
                "task_id": "translation_from_en",
                "target_language": "kin",
                "response_text": "Hello world",
                "prompt_text": "translate prompt kin",
                "item_id": "a3",
            },
            {
                "task_id": "teacher_conversation",
                "target_language": "lin",
                "response_text": "Mbote!",
                "prompt_text": "teacher prompt",
                "item_id": "a4",
            },
        ]
        gap_langs = {"lug", "kin", "lin"}
        candidates = build_candidates_for_model(
            provider="openai",
            model_slug="gpt-4.1-mini",
            run_id="run_x",
            records=records,
            gap_languages=gap_langs,
            rows_per_model=3,
            seed=42,
            input_max_chars=100,
            output_max_chars=100,
        )
        rows = choose_main_rows_global_unique_latin(
            selected_runs=[{"provider": "openai", "model_slug": "gpt-4.1-mini", "run_id": "run_x"}],
            all_candidates={("openai", "gpt-4.1-mini"): candidates},
            rows_per_model=3,
        )
        self.assertEqual(len(rows), 3)
        types = [r["contradiction_type"] for r in rows]
        self.assertGreaterEqual(types.count("behavior_not_in_support"), 2)
        self.assertEqual(set(r["task_id"] for r in rows), {"short_story", "teacher_conversation", "translation_from_en"})

    def test_latin_preference_helper(self):
        self.assertTrue(is_latin_preferred("This is a latin script sentence."))
        self.assertFalse(is_latin_preferred("བོད་སྐད་ཡིག"))

    def test_build_latex_table_contains_rows(self):
        rows = [
            {
                "provider": "openai",
                "model_slug": "gpt-4.1-mini",
                "language_code": "yor",
                "task_id": "short_story",
                "reason": "outside_declared_support",
                "input_snippet": "Write a story",
                "output_snippet": "A short output",
            }
        ]
        table = build_latex_table(
            rows,
            label="tab:support_contradiction_examples",
            caption="Test caption",
        )
        self.assertIn(r"\begin{table*}", table)
        self.assertIn("GPT-4.1-mini", table)
        self.assertIn("outside\\_declared\\_support", table)
        self.assertIn(r"\label{tab:support_contradiction_examples}", table)


if __name__ == "__main__":
    unittest.main()
