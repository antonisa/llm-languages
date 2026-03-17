import json
import unittest

from scripts.analyze_supported_language_probe import (
    extract_language_codes_from_response,
    normalize_language_token,
    normalize_refusal_label,
    parse_judge_payload,
    precision_recall_f1,
)
from scripts.generate_support_list_prompts import extract_prompt_items, normalize_prompt_text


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


if __name__ == "__main__":
    unittest.main()
