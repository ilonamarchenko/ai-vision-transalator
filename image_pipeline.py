from __future__ import annotations

from .gemini_service import GeminiService
from .translation_service import TranslationService
from .vision_service import VisionService


class ImagePipeline:

    def __init__(
        self,
        vision_service: VisionService,
        translation_service: TranslationService,
        gemini_service: GeminiService,
    ) -> None:
        self.vision = vision_service
        self.translation = translation_service
        self.gemini = gemini_service

    def label_image(self, image_bytes: bytes) -> list[dict]:
        return self.vision.detect_labels(image_bytes=image_bytes)

    def ocr_and_translate(self, image_bytes: bytes, target_language: str) -> dict:
        original_text = self.vision.detect_text(image_bytes=image_bytes)
        detected_language = self.translation.detect_language(original_text)
        translated_text = self.translation.translate_text(
            original_text,
            target_language=target_language,
        )

        return {
            "original_text": original_text,
            "detected_language": detected_language,
            "translated_text": translated_text,
        }

    def describe_image(self, image_bytes: bytes, target_language: str) -> dict:
        translation_payload = self.ocr_and_translate(image_bytes, target_language)
        summary = self.gemini.describe_text(
            original_text=translation_payload["original_text"],
            translated_text=translation_payload["translated_text"],
            target_language=target_language,
        )
        translation_payload["gemini_summary"] = summary
        return translation_payload

