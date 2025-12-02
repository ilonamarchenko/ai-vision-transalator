from __future__ import annotations

from typing import Sequence

from google.cloud import vision


class VisionService:

    def __init__(self) -> None:
        self.client = vision.ImageAnnotatorClient()

    def detect_labels(self, image_bytes: bytes, max_results: int = 10) -> list[dict]:
        image = vision.Image(content=image_bytes)
        response = self.client.label_detection(image=image, max_results=max_results)

        if response.error.message:
            raise RuntimeError(f"Vision API label_detection failed: {response.error.message}")

        return [
            {"description": annotation.description, "score": annotation.score}
            for annotation in response.label_annotations
        ]

    def detect_text(self, image_bytes: bytes) -> str:
        image = vision.Image(content=image_bytes)
        response = self.client.text_detection(image=image)

        if response.error.message:
            raise RuntimeError(f"Vision API text_detection failed: {response.error.message}")

        annotations: Sequence[vision.EntityAnnotation] = response.text_annotations
        if not annotations:
            return ""

        return annotations[0].description.strip()

