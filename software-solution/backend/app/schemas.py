from pydantic import BaseModel, Field


class RiskArea(BaseModel):
    """Risk area with coordinates normalized to [0, 1] relative to the image size."""

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(ge=0, le=1)
    height: float = Field(ge=0, le=1)


class ImageResult(BaseModel):
    filename: str
    has_cancer: bool
    confidence: float = Field(ge=0, le=1)
    risk_areas: list[RiskArea]


class AnalyzeResponse(BaseModel):
    model_version: str
    results: list[ImageResult]


class HealthResponse(BaseModel):
    status: str
