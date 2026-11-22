"""
CIFAR-10 inference API.

Run locally:
    uvicorn api.main:app --host 127.0.0.1 --port 8000

Environment variables:
    MODEL_DIR          Directory with model_meta.json + exported model (default: <repo>/models)
    MODEL_BACKEND      "onnx" (default, no torch needed) or "torchscript"
    INFERENCE_THREADS  CPU threads for the runtime (default: runtime decides)
    MAX_UPLOAD_BYTES   Max size per uploaded file (default: 5 MB)
    MAX_BATCH_SIZE     Max files per /predict/batch request (default: 16)
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from PIL import Image

from api.inference import InvalidImageError, Prediction, Predictor, decode_image, load_predictor
from api.schemas import (
    BatchPredictionResponse,
    ClassScore,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    PredictionResult,
)

logger = logging.getLogger("cifar10_api")

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    backend: str
    num_threads: int
    max_upload_bytes: int
    max_batch_size: int

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_dir=Path(os.getenv("MODEL_DIR", str(DEFAULT_MODEL_DIR))),
            backend=os.getenv("MODEL_BACKEND", "onnx"),
            num_threads=int(os.getenv("INFERENCE_THREADS", "0")),
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024))),
            max_batch_size=int(os.getenv("MAX_BATCH_SIZE", "16")),
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    predictor = load_predictor(settings.model_dir, settings.backend, settings.num_threads or None)
    logger.info(
        "Loaded %s model (%s backend) from %s",
        predictor.meta.architecture, predictor.backend, settings.model_dir,
    )
    app.state.settings = settings
    app.state.predictor = predictor
    yield


app = FastAPI(
    title="CIFAR-10 Inference API",
    description="Image classification (plane, car, bird, cat, deer, dog, frog, horse, ship, truck).",
    version="1.0.0",
    lifespan=lifespan,
)


def _predictor(request: Request) -> Predictor:
    return request.app.state.predictor


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _read_image(upload: UploadFile, max_bytes: int) -> Image.Image:
    data = upload.file.read(max_bytes + 1)
    name = upload.filename or "file"
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"{name}: file exceeds {max_bytes // (1024 * 1024)} MB limit"
        )
    if not data:
        raise HTTPException(status_code=400, detail=f"{name}: empty file")
    try:
        return decode_image(data)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=f"{name}: {exc}") from exc


def _to_result(prediction: Prediction, filename: str | None) -> PredictionResult:
    best_label, best_conf = prediction.top_k[0]
    return PredictionResult(
        filename=filename,
        label=best_label,
        confidence=best_conf,
        top_k=[ClassScore(label=l, confidence=c) for l, c in prediction.top_k],
        probabilities=prediction.probabilities,
    )


# Endpoints are sync `def` on purpose: FastAPI runs them in a thread pool, so the
# CPU-bound inference does not block the event loop.

@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(request: Request) -> HealthResponse:
    predictor = _predictor(request)
    return HealthResponse(
        status="ok", backend=predictor.backend, architecture=predictor.meta.architecture
    )


@app.get("/model", response_model=ModelInfoResponse, tags=["model"])
def model_info(request: Request) -> ModelInfoResponse:
    predictor = _predictor(request)
    meta = predictor.meta
    return ModelInfoResponse(
        architecture=meta.architecture,
        backend=predictor.backend,
        class_names=meta.class_names,
        image_size=meta.image_size,
        mean=meta.mean,
        std=meta.std,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(
    request: Request,
    file: UploadFile = File(..., description="PNG/JPEG/... image"),
    top_k: int = Query(3, ge=1, le=10, description="Number of top classes to return"),
) -> PredictionResponse:
    image = _read_image(file, _settings(request).max_upload_bytes)

    start = time.perf_counter()
    prediction = _predictor(request).predict([image], top_k=top_k)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    result = _to_result(prediction, file.filename)
    return PredictionResponse(**result.model_dump(), inference_ms=round(elapsed_ms, 3))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
def predict_batch(
    request: Request,
    files: List[UploadFile] = File(..., description="One or more images"),
    top_k: int = Query(3, ge=1, le=10),
) -> BatchPredictionResponse:
    settings = _settings(request)
    if len(files) > settings.max_batch_size:
        raise HTTPException(
            status_code=413,
            detail=f"Too many files: {len(files)} (max {settings.max_batch_size})",
        )
    images = [_read_image(f, settings.max_upload_bytes) for f in files]

    start = time.perf_counter()
    predictions = _predictor(request).predict(images, top_k=top_k)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return BatchPredictionResponse(
        results=[_to_result(p, f.filename) for p, f in zip(predictions, files)],
        inference_ms=round(elapsed_ms, 3),
    )
