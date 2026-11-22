"""Request/response models for the inference API."""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class ClassScore(BaseModel):
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class PredictionResult(BaseModel):
    filename: Optional[str] = None
    label: str = Field(..., description="Most likely class")
    confidence: float = Field(..., ge=0.0, le=1.0)
    top_k: List[ClassScore]
    probabilities: Dict[str, float]


class PredictionResponse(PredictionResult):
    inference_ms: float


class BatchPredictionResponse(BaseModel):
    results: List[PredictionResult]
    inference_ms: float


class HealthResponse(BaseModel):
    status: str
    backend: str
    architecture: str


class ModelInfoResponse(BaseModel):
    architecture: str
    backend: str
    class_names: List[str]
    image_size: int
    mean: List[float]
    std: List[float]
