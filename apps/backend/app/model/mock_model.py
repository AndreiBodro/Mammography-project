"""Mocked breast cancer detection model.

This is NOT a real model. It returns hardcoded / random values so the rest of the
application can be developed before the actual AI model exists.
"""

import random
from dataclasses import dataclass, field

MODEL_VERSION = "mock-0.1"

# Simulated inference time, applied once per request.
MOCK_DELAY_SECONDS = 1.5

MOCK_CONFIDENCE = 0.99

# Fraction of the image width/height covered by the risk area.
RISK_AREA_SIZE = 0.2


@dataclass(frozen=True)
class BoundingBox:
    """Box with coordinates normalized to [0, 1] relative to the image size."""

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class Prediction:
    has_cancer: bool
    confidence: float
    risk_areas: list[BoundingBox] = field(default_factory=list)


CENTER_RISK_AREA = BoundingBox(
    x=(1 - RISK_AREA_SIZE) / 2,
    y=(1 - RISK_AREA_SIZE) / 2,
    width=RISK_AREA_SIZE,
    height=RISK_AREA_SIZE,
)


def predict(image_bytes: bytes) -> Prediction:
    """Return a mocked prediction: 50/50 verdict, fixed confidence, centered risk area."""
    del image_bytes  # the mock ignores the image content

    if random.random() < 0.5:
        return Prediction(
            has_cancer=True,
            confidence=MOCK_CONFIDENCE,
            risk_areas=[CENTER_RISK_AREA],
        )
    return Prediction(has_cancer=False, confidence=MOCK_CONFIDENCE)
