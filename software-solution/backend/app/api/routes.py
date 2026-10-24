import asyncio
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.model import mock_model
from app.schemas import AnalyzeResponse, HealthResponse, ImageResult, RiskArea

ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg"}

router = APIRouter(prefix="/api/v1")


@router.get("/health")
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.post("/analyze")
async def analyze(files: Annotated[list[UploadFile], File()]) -> AnalyzeResponse:
    invalid = [f.filename for f in files if f.content_type not in ALLOWED_CONTENT_TYPES]
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PNG and JPEG images are supported. "
            f"Rejected: {', '.join(map(str, invalid))}",
        )

    # Simulate model inference time.
    await asyncio.sleep(mock_model.MOCK_DELAY_SECONDS)

    results = []
    for upload in files:
        prediction = mock_model.predict(await upload.read())
        results.append(
            ImageResult(
                filename=upload.filename or "unnamed",
                has_cancer=prediction.has_cancer,
                confidence=prediction.confidence,
                risk_areas=[RiskArea(**asdict(area)) for area in prediction.risk_areas],
            )
        )

    return AnalyzeResponse(model_version=mock_model.MODEL_VERSION, results=results)
