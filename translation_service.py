from __future__ import annotations

from google.cloud import translate_v2 as translate


class TranslationService:
    def __init__(self) -> None:
        self.client = translate.Client()

    def detect_language(self, text: str) -> str:
        if not text.strip():
            return "und"

        detection = self.client.detect_language(text)
        return detection.get("language", "und")

    def translate_text(self, text: str, target_language: str) -> str:
        if not text.strip():
            return ""

        target_language = target_language.lower()
        result = self.client.translate(text, target_language=target_language)
        return result["translatedText"]

