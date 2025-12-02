from __future__ import annotations

import google.generativeai as genai


class GeminiService:

    def __init__(self, api_key: str, model_name: str) -> None:
        self.model_name = model_name
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    def describe_text(self, original_text: str, translated_text: str, target_language: str) -> str:
        prompt = (
            "You are helping to understand the content of text extracted from an image. "
            "Using the provided original text and its translation, write a concise, friendly summary "
            "highlighting the key information, intended audience, and actionable points. "
            f"Respond in the target language: {target_language}.\n\n"
            "Original text:\n"
            f"{original_text or 'N/A'}\n\n"
            "Translated text:\n"
            f"{translated_text or 'N/A'}"
        )

        response = self.model.generate_content(prompt)

        if response.text:
            return response.text.strip()

        for candidate in response.candidates or []:
            if candidate.content and candidate.content.parts:
                text_parts = [getattr(part, "text", "") for part in candidate.content.parts]
                summary = " ".join(filter(None, text_parts)).strip()
                if summary:
                    return summary

        return "Gemini could not generate a description for this image."

