import unittest

from scripts.generate_translated_templates import (
    extract_code_mapping_from_python,
    protect_placeholders,
    restore_placeholders,
)
from scripts.template_catalog import (
    LANGUAGE_ID_TO_FLORES_OVERRIDES,
    build_language_code_maps,
    resolve_flores_code_for_language,
    select_template_for_language,
    split_template_groups,
)


class TemplateTranslationTests(unittest.TestCase):
    def test_split_template_groups(self):
        english, translated = split_template_groups(
            {
                "lang_id": "identify: {text}",
                "translation_to_en": "to en: {text}",
                "translation_to_en_translated": {"fra_Latn": "vers l'anglais: {text}"},
            }
        )
        self.assertIn("lang_id", english)
        self.assertIn("translation_to_en", english)
        self.assertIn("translation_to_en_translated", translated)
        self.assertIn("fra_Latn", translated["translation_to_en_translated"])

    def test_placeholder_round_trip(self):
        text = "Translate {text} to {target_language_name}."
        self.assertEqual(
            restore_placeholders(protect_placeholders(text)),
            text,
        )

    def test_iso3_match_uses_translated_template(self):
        english = {"translation_to_en": "en:{text}", "lang_id": "id:{text}"}
        translated = {"translation_to_en_translated": {"fra_Latn": "fr:{text}"}}
        iso3_to_code, iso1_to_code = build_language_code_maps({"fra_Latn"})
        selected = select_template_for_language(
            task_id="translation_to_en",
            english_templates=english,
            translated_templates=translated,
            lang_row={"iso639_3": "fra", "iso639_1": "fr"},
            iso3_to_code=iso3_to_code,
            iso1_to_code=iso1_to_code,
        )
        self.assertEqual(selected, "fr:{text}")

    def test_iso1_fallback_uses_translated_template(self):
        english = {"translation_to_en": "en:{text}"}
        translated = {"translation_to_en_translated": {"fra_Latn": "fr:{text}"}}
        iso3_to_code, iso1_to_code = build_language_code_maps({"fra_Latn"})
        selected = select_template_for_language(
            task_id="translation_to_en",
            english_templates=english,
            translated_templates=translated,
            lang_row={"iso639_3": "", "iso639_1": "fr"},
            iso3_to_code=iso3_to_code,
            iso1_to_code=iso1_to_code,
        )
        self.assertEqual(selected, "fr:{text}")

    def test_missing_mapping_falls_back_to_english(self):
        english = {"translation_to_en": "en:{text}"}
        translated = {"translation_to_en_translated": {"fra_Latn": "fr:{text}"}}
        iso3_to_code, iso1_to_code = build_language_code_maps({"fra_Latn"})
        selected = select_template_for_language(
            task_id="translation_to_en",
            english_templates=english,
            translated_templates=translated,
            lang_row={"iso639_3": "deu", "iso639_1": "de"},
            iso3_to_code=iso3_to_code,
            iso1_to_code=iso1_to_code,
        )
        self.assertEqual(selected, "en:{text}")

    def test_lang_id_always_uses_english(self):
        english = {"lang_id": "id:{text}"}
        translated = {"lang_id_translated": {"fra_Latn": "id-fr:{text}"}}
        iso3_to_code, iso1_to_code = build_language_code_maps({"fra_Latn"})
        selected = select_template_for_language(
            task_id="lang_id",
            english_templates=english,
            translated_templates=translated,
            lang_row={"iso639_3": "fra", "iso639_1": "fr"},
            iso3_to_code=iso3_to_code,
            iso1_to_code=iso1_to_code,
        )
        self.assertEqual(selected, "id:{text}")

    def test_language_id_override_resolution(self):
        self.assertEqual(LANGUAGE_ID_TO_FLORES_OVERRIDES.get("ara"), "arb_Arab")
        iso3_to_code, iso1_to_code = build_language_code_maps({"arb_Arab"})
        resolved = resolve_flores_code_for_language(
            {"language_id": "ara", "iso639_3": "", "iso639_1": ""},
            iso3_to_code,
            iso1_to_code,
        )
        self.assertEqual(resolved, "arb_Arab")

    def test_extract_unesco_mapping(self):
        source = """
code_mapping = {
    "English": "eng_Latn",
    "French": "fra_Latn",
}
"""
        mapping = extract_code_mapping_from_python(source)
        self.assertEqual(mapping["eng_Latn"], "English")
        self.assertEqual(len(mapping), 2)


if __name__ == "__main__":
    unittest.main()
