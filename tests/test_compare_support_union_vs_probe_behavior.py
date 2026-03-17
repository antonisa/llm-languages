import unittest

from scripts.compare_support_union_vs_probe_behavior import (
    build_behavior_non_refusal_set,
    build_support_union,
    choose_latest_behavior_run,
    choose_latest_error_free_judged_support_run,
)


class CompareSupportUnionVsBehaviorTests(unittest.TestCase):
    def test_choose_latest_error_free_judged_support_run_prefers_canonical(self):
        rows = [
            {
                "provider": "openai",
                "model_slug": "other-model",
                "run_id": "run_20260316T130000Z_aaaaaaaa",
                "error": "",
                "refusal_label": "non_refusal",
            },
            {
                "provider": "openai",
                "model_slug": "gpt-4.1-mini",
                "run_id": "run_20260316T120000Z_bbbbbbbb",
                "error": "",
                "refusal_label": "non_refusal",
            },
        ]
        picked = choose_latest_error_free_judged_support_run(rows, "openai", "gpt-4.1-mini")
        self.assertEqual(picked, ("gpt-4.1-mini", "run_20260316T120000Z_bbbbbbbb"))

    def test_build_support_union_dedups(self):
        rows = [
            {"provider": "openai", "model_slug": "gpt-4.1-mini", "run_id": "run_1", "language_code": "eng"},
            {"provider": "openai", "model_slug": "gpt-4.1-mini", "run_id": "run_1", "language_code": "eng"},
            {"provider": "openai", "model_slug": "gpt-4.1-mini", "run_id": "run_1", "language_code": "spa"},
        ]
        out = build_support_union(rows, "openai", "gpt-4.1-mini", "run_1")
        self.assertEqual(out, {"eng", "spa"})

    def test_behavior_set_and_gap_math(self):
        activity_rows = [
            {
                "provider": "openai",
                "model_slug": "gpt-4.1-mini",
                "run_id": "run_2",
                "target_language": "eng",
                "non_refusal": "1",
            },
            {
                "provider": "openai",
                "model_slug": "gpt-4.1-mini",
                "run_id": "run_2",
                "target_language": "fra",
                "non_refusal": "2",
            },
            {
                "provider": "openai",
                "model_slug": "gpt-4.1-mini",
                "run_id": "run_2",
                "target_language": "spa",
                "non_refusal": "0",
            },
        ]
        run = choose_latest_behavior_run(activity_rows, "openai", "gpt-4.1-mini")
        self.assertEqual(run, "run_2")
        behavior = build_behavior_non_refusal_set(activity_rows, "openai", "gpt-4.1-mini", run)
        self.assertEqual(behavior, {"eng", "fra"})

        support_union = {"eng", "spa"}
        self.assertEqual(behavior - support_union, {"fra"})
        self.assertEqual(support_union - behavior, {"spa"})


if __name__ == "__main__":
    unittest.main()
