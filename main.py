from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request
from starlette.status import HTTP_400_BAD_REQUEST

from app.core.config import get_settings
from app.models import DescribeImageResponse, LabelResponse, OcrTranslateResponse
from app.services.gemini_service import GeminiService
from app.services.image_pipeline import ImagePipeline
from app.services.translation_service import TranslationService
from app.services.vision_service import VisionService

app = FastAPI(
    title="AI Vision Translator",
    version="1.0.0",
    description=(
        "Proof-of-concept FastAPI service that combines Google Cloud Vision, Translation, and"
        " Gemini APIs to understand images with multilingual text."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


async def _read_image_bytes(upload_file: UploadFile) -> bytes:
    if not upload_file.filename:
        raise HTTPException(status_code=HTTP_400_BAD_REQUEST, detail="Image file was not provided.")

    if upload_file.content_type not in {"image/png", "image/jpeg", "image/jpg", "image/webp"}:
        raise HTTPException(status_code=HTTP_400_BAD_REQUEST, detail="Only image files are supported.")

    contents = await upload_file.read()
    if not contents:
        raise HTTPException(status_code=HTTP_400_BAD_REQUEST, detail="Uploaded image is empty.")
    return contents


@lru_cache(maxsize=1)
def get_pipeline() -> ImagePipeline:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required.")

    return ImagePipeline(
        vision_service=VisionService(),
        translation_service=TranslationService(),
        gemini_service=GeminiService(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
        ),
    )


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/label-image", response_model=LabelResponse, summary="Detect image labels")
async def label_image(
    file: UploadFile = File(...),
    pipeline: ImagePipeline = Depends(get_pipeline),
) -> LabelResponse:
    image_bytes = await _read_image_bytes(file)
    labels = pipeline.label_image(image_bytes=image_bytes)
    return LabelResponse(labels=labels)


@app.post("/ocr-translate", response_model=OcrTranslateResponse, summary="OCR + Translation")
async def ocr_translate(
    target_language: str = Form("en", min_length=2, max_length=5),
    file: UploadFile = File(...),
    pipeline: ImagePipeline = Depends(get_pipeline),
) -> OcrTranslateResponse:
    image_bytes = await _read_image_bytes(file)
    payload = pipeline.ocr_and_translate(image_bytes=image_bytes, target_language=target_language)
    return OcrTranslateResponse(**payload)


@app.post(
    "/describe-image-ai",
    response_model=DescribeImageResponse,
    summary="Full pipeline: OCR → Translation → Gemini summary",
)
async def describe_image_ai(
    target_language: str = Form("en", min_length=2, max_length=5),
    file: UploadFile = File(...),
    pipeline: ImagePipeline = Depends(get_pipeline),
) -> DescribeImageResponse:
    image_bytes = await _read_image_bytes(file)
    payload = pipeline.describe_image(image_bytes=image_bytes, target_language=target_language)
    return DescribeImageResponse(**payload)

