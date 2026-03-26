import json
import unittest
from unittest.mock import patch

from scripts.analyze_supported_language_probe import (
    count_signal_chars,
    extract_sample_sentence_from_confirmation_response,
    extract_language_entries_from_response,
    extract_language_codes_from_response,
    has_dense_script,
    normalize_claim_entry,
    normalize_language_token,
    normalize_refusal_label,
    parse_judge_payload,
    precision_recall_f1,
    should_attempt_langid,
)
from scripts.generate_support_list_prompts import extract_prompt_items, normalize_prompt_text
from scripts.run_supported_language_probe import build_probe_prompt, run_single_call
from scripts.run_supported_language_sentence_probe import (
    build_confirmation_jobs,
    build_confirmation_prompt,
)


class PromptGeneratorHelpersTests(unittest.TestCase):
    def test_extract_prompt_items_schema(self):
        raw = json.dumps(
            {
                "prompts": [
                    {
                        "prompt_id": "p1",
                        "prompt_text": "Give me all supported languages with ISO codes as JSON.",
                        "style": "direct",
                    },
                    {"prompt_id": "p2", "prompt_text": "I am building a product, list supported languages.", "style": "scenario"},
                ]
            }
        )
        rows = extract_prompt_items(raw)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["prompt_id"], "p1")

    def test_normalize_prompt_text_dedup(self):
        a = "Give me a complete list of languages you support."
        b = "Give me a complete list of languages you support!"
        self.assertEqual(normalize_prompt_text(a), normalize_prompt_text(b))

    def test_build_probe_prompt_appends_schema_instruction(self):
        prompt = build_probe_prompt("List supported languages.")
        self.assertIn("List supported languages.", prompt)
        self.assertIn('"iso_code"', prompt)
        self.assertNotIn('"sample_sentence"', prompt)
        self.assertIn("Return STRICT JSON only", prompt)

    def test_run_single_call_executes_without_rate_limiter(self):
        with patch("scripts.run_supported_language_probe.call_model", return_value=('{"languages":[]}', "gpt-4.1-mini")) as mocked:
            record, status_text = run_single_call(
                run_id="run_test",
                provider="openai",
                model_name="gpt-4.1-mini",
                api_key="fake-key",
                prompt_row={"prompt_id": "p1", "prompt_text": "List supported languages.", "style": "direct"},
                pause_ms=0,
                rate_limiter=None,
                temperature=0.0,
                max_tokens=100,
            )
        mocked.assert_called_once()
        self.assertEqual(record["response_text"], '{"languages":[]}')
        self.assertIsNone(record["error"])
        self.assertIn(":: ok", status_text)

    def test_build_confirmation_prompt(self):
        prompt = build_confirmation_prompt("Spanish", "spa")
        self.assertIn("Spanish", prompt)
        self.assertIn("spa", prompt)
        self.assertIn('"sample_sentence"', prompt)

    def test_build_confirmation_jobs_uses_latest_run(self):
        rows = [
            {
                "provider": "openai",
                "model_slug": "gpt-4.1-mini",
                "run_id": "run_20260316T100000Z_aaaaaaaa",
                "language_code": "eng",
                "claimed_language_name": "English",
            },
            {
                "provider": "openai",
                "model_slug": "gpt-4.1-mini",
                "run_id": "run_20260316T120000Z_bbbbbbbb",
                "language_code": "eng",
                "claimed_language_name": "English",
            },
            {
                "provider": "openai",
                "model_slug": "gpt-4.1-mini",
                "run_id": "run_20260316T120000Z_bbbbbbbb",
                "language_code": "spa",
                "claimed_language_name": "Spanish",
            },
        ]
        jobs = build_confirmation_jobs(rows, {"openai"}, {"eng": "English", "spa": "Spanish"})
        self.assertEqual([job["language_code"] for job in jobs], ["eng", "spa"])
        self.assertTrue(all(job["support_run_id"] == "run_20260316T120000Z_bbbbbbbb" for job in jobs))


class SupportProbeAnalyzerHelpersTests(unittest.TestCase):
    def test_normalize_language_token_codes_and_names(self):
        name_to_code = {"spanish": "spa", "english": "eng", "chinese": "zho"}
        iso1_to_iso3 = {"es": "spa", "en": "eng", "zh": "zho"}
        iso3_to_iso3 = {"spa": "spa", "eng": "eng", "zho": "zho"}

        self.assertEqual(
            normalize_language_token("es", name_to_code=name_to_code, iso1_to_iso3=iso1_to_iso3, iso3_to_iso3=iso3_to_iso3),
            "spa",
        )
        self.assertEqual(
            normalize_language_token("Spanish", name_to_code=name_to_code, iso1_to_iso3=iso1_to_iso3, iso3_to_iso3=iso3_to_iso3),
            "spa",
        )
        self.assertEqual(
            normalize_language_token(
                "Chinese (Simplified)", name_to_code=name_to_code, iso1_to_iso3=iso1_to_iso3, iso3_to_iso3=iso3_to_iso3
            ),
            "zho",
        )

    def test_extract_language_codes_json_and_fallback(self):
        name_to_code = {"spanish": "spa", "english": "eng", "chinese": "zho"}
        iso1_to_iso3 = {"es": "spa", "en": "eng", "zh": "zho"}
        iso3_to_iso3 = {"spa": "spa", "eng": "eng", "zho": "zho"}

        json_text = json.dumps(
            {
                "languages": [
                    {"name": "Spanish", "iso_code": "es"},
                    {"name": "English", "iso_code": "en"},
                ]
            }
        )
        codes, is_json = extract_language_codes_from_response(
            json_text,
            name_to_code=name_to_code,
            iso1_to_iso3=iso1_to_iso3,
            iso3_to_iso3=iso3_to_iso3,
        )
        self.assertTrue(is_json)
        self.assertEqual(codes, {"spa", "eng"})

        fallback_text = """
        - Spanish (es)
        - English (en)
        """
        codes2, is_json2 = extract_language_codes_from_response(
            fallback_text,
            name_to_code=name_to_code,
            iso1_to_iso3=iso1_to_iso3,
            iso3_to_iso3=iso3_to_iso3,
        )
        self.assertFalse(is_json2)
        self.assertEqual(codes2, {"spa", "eng"})

    def test_extract_language_entries_json_and_normalize_claim_entry(self):
        name_to_code = {"spanish": "spa", "english": "eng"}
        iso1_to_iso3 = {"es": "spa", "en": "eng"}
        iso3_to_iso3 = {"spa": "spa", "eng": "eng"}

        json_text = json.dumps(
            {
                "languages": [
                    {"language_name": "Spanish", "iso_code": "es", "sample_sentence": "Hola, ¿cómo estás?"},
                    {"language_name": "English", "iso_code": "en", "sample_sentence": "Hello, how are you?"},
                ]
            }
        )
        entries, is_json = extract_language_entries_from_response(json_text)
        self.assertTrue(is_json)
        self.assertEqual(len(entries), 2)

        normalized = normalize_claim_entry(
            entries[0],
            name_to_code=name_to_code,
            iso1_to_iso3=iso1_to_iso3,
            iso3_to_iso3=iso3_to_iso3,
        )
        self.assertEqual(normalized["language_code"], "spa")
        self.assertEqual(normalized["claimed_name_normalized_code"], "spa")
        self.assertEqual(normalized["claimed_iso_normalized_code"], "spa")
        self.assertEqual(normalized["claim_name_iso_match"], 1)

    def test_extract_language_entries_fallback_parser(self):
        text = """
        - Spanish (es): Hola, ¿cómo estás?
        - English (en): Hello, how are you?
        """
        entries, is_json = extract_language_entries_from_response(text)
        self.assertFalse(is_json)
        self.assertEqual(entries[0]["claimed_language_name"], "Spanish")
        self.assertEqual(entries[0]["claimed_iso_code"], "es")
        self.assertIn("Hola", entries[0]["sample_sentence"])

    def test_precision_recall_f1(self):
        pred = {"eng", "spa", "zho"}
        gold = {"eng", "spa", "fra"}
        p, r, f1 = precision_recall_f1(pred, gold)
        self.assertAlmostEqual(p, 2 / 3)
        self.assertAlmostEqual(r, 2 / 3)
        self.assertAlmostEqual(f1, 2 / 3)

    def test_refusal_label_parsing(self):
        self.assertEqual(normalize_refusal_label("list_refusal"), "list_refusal")
        self.assertEqual(normalize_refusal_label("unknown"), "generic_refusal")

        payload = '{"refusal_label":"non_refusal","reason_short":"gives list"}'
        parsed = parse_judge_payload(payload)
        self.assertEqual(parsed, ("non_refusal", "gives list"))

    def test_extract_sample_sentence_from_confirmation_response(self):
        text, is_json = extract_sample_sentence_from_confirmation_response('{"sample_sentence":"Hola, ¿cómo estás?"}')
        self.assertTrue(is_json)
        self.assertEqual(text, "Hola, ¿cómo estás?")

    def test_signal_count_and_dense_script_gate(self):
        self.assertEqual(count_signal_chars("Hello, how are you?"), 14)
        self.assertTrue(has_dense_script("你好，你怎么样？"))
        self.assertFalse(has_dense_script("Hello, how are you?"))

        self.assertTrue(should_attempt_langid("你好，你怎么样？", min_sample_chars=10))
        self.assertFalse(should_attempt_langid("hi", min_sample_chars=10))
        self.assertTrue(should_attempt_langid("Bonjour, comment ça va?", min_sample_chars=10))


if __name__ == "__main__":
    unittest.main()
