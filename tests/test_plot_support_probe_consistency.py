import unittest

from scripts.plot_support_probe_consistency import (
    choose_latest_error_free_judged_run,
    compute_consistency,
)


class SupportProbeConsistencyTests(unittest.TestCase):
    def test_choose_latest_error_free_judged_run(self):
        rows = [
            {
                "provider": "openai",
                "model_slug": "gpt-4.1-mini",
                "run_id": "run_20260316T100000Z_aaaaaaaa",
                "error": "",
                "refusal_label": "non_refusal",
            },
            {
                "provider": "openai",
                "model_slug": "gpt-4.1-mini",
                "run_id": "run_20260316T120000Z_bbbbbbbb",
                "error": "",
                "refusal_label": "generic_refusal",
            },
            {
                "provider": "openai",
                "model_slug": "gpt-4.1-mini",
                "run_id": "run_20260316T130000Z_cccccccc",
                "error": "HTTP 429",
                "refusal_label": "generic_refusal",
            },
        ]
        model_slug, run_id = choose_latest_error_free_judged_run(rows, "openai")
        self.assertEqual(model_slug, "gpt-4.1-mini")
        self.assertEqual(run_id, "run_20260316T120000Z_bbbbbbbb")

    def test_compute_consistency_set_math_and_refusal_counts(self):
        extracted_rows = [
            {"provider": "openai", "model_slug": "gpt-4.1-mini", "run_id": "run_1", "prompt_id": "p1", "language_code": "eng", "langid_confirmed": "1"},
            {"provider": "openai", "model_slug": "gpt-4.1-mini", "run_id": "run_1", "prompt_id": "p1", "language_code": "spa", "langid_confirmed": "1"},
            {"provider": "openai", "model_slug": "gpt-4.1-mini", "run_id": "run_1", "prompt_id": "p3", "language_code": "eng", "langid_confirmed": "1"},
            {"provider": "openai", "model_slug": "gpt-4.1-mini", "run_id": "run_1", "prompt_id": "p3", "language_code": "fra", "langid_confirmed": "0"},
        ]
        prompt_rows = [
            {"provider": "openai", "model_slug": "gpt-4.1-mini", "run_id": "run_1", "prompt_id": "p1", "refusal_label": "non_refusal", "error": ""},
            {"provider": "openai", "model_slug": "gpt-4.1-mini", "run_id": "run_1", "prompt_id": "p2", "refusal_label": "list_refusal", "error": ""},
            {"provider": "openai", "model_slug": "gpt-4.1-mini", "run_id": "run_1", "prompt_id": "p3", "refusal_label": "non_refusal", "error": ""},
        ]

        per_prompt, summary = compute_consistency(
            extracted_rows,
            prompt_rows,
            {"openai": ("gpt-4.1-mini", "run_1")},
            claim_source="langid_confirmed",
        )

        self.assertEqual(len(per_prompt), 2)
        self.assertEqual(len(summary), 1)

        row = summary[0]
        self.assertEqual(row["num_runs"], 3)
        self.assertEqual(row["non_refusal_runs_used"], 2)
        self.assertEqual(row["refusal_count"], 1)
        self.assertEqual(row["list_refusal_count"], 1)
        self.assertEqual(row["intersection_size"], 1)  # eng
        self.assertEqual(row["union_size"], 2)  # eng, spa
        self.assertLessEqual(row["intersection_size"], row["union_size"])


if __name__ == "__main__":
    unittest.main()
