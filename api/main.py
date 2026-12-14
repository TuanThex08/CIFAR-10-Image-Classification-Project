"""
REST API for CIFAR-10 image classification.

Run (from the project root):
    uvicorn api.main:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health   - liveness + whether the model is loaded
    POST /predict  - multipart upload field `file` (an image), optional ?top_k=1..10
    GET  /docs     - interactive Swagger UI

Environment variables:
    MODEL_PATH     - model to load (default: models/best_model.pt). A .onnx file
                     (from export_onnx.py) runs on ONNX Runtime CPU, faster than
                     PyTorch on CPU-only servers.
    DEVICE         - "cuda" or "cpu" for .pt models (default: cuda if available)
    MAX_UPLOAD_MB  - upload size limit in MB (default: 10)
"""
import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from src.config import config
from src.inference import CLASS_NAMES, CLASS_NAMES_VI, load_model, predict

MODEL_PATH = Path(os.environ.get('MODEL_PATH', config.MODEL_DIR / 'best_model.pt'))
MAX_UPLOAD_BYTES = int(float(os.environ.get('MAX_UPLOAD_MB', '10')) * 1024 * 1024)
# Guards against decompression bombs (a tiny file that decodes to a huge image).
Image.MAX_IMAGE_PIXELS = 50_000_000


def pick_device() -> torch.device:
    wanted = os.environ.get('DEVICE', 'cuda')
    return torch.device('cuda' if wanted == 'cuda' and torch.cuda.is_available() else 'cpu')


# Filled in at startup; the API stays up (with /health reporting the error)
# even if the model fails to load, so a broken deploy is easy to diagnose.
state = {'model': None, 'arch': None, 'device': None, 'error': None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # ONNX models run on ONNX Runtime's CPU provider, whatever DEVICE says.
    is_onnx = MODEL_PATH.suffix.lower() == '.onnx'
    state['device'] = torch.device('cpu') if is_onnx else pick_device()
    try:
        state['model'], state['arch'] = load_model(MODEL_PATH, state['device'])
        state['error'] = None
    except Exception as e:  # missing, corrupt or mismatched file: report it via /health
        state['model'], state['arch'], state['error'] = None, None, f'{type(e).__name__}: {e}'
    yield
    state['model'] = None


app = FastAPI(
    title='CIFAR-10 Classifier API',
    version='1.0.0',
    description='Classify an image into one of the 10 CIFAR-10 classes.',
    lifespan=lifespan,
)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    architecture: Optional[str]
    device: Optional[str]
    error: Optional[str]


class Prediction(BaseModel):
    class_index: int
    label: str
    label_vi: str
    probability: float


class PredictResponse(BaseModel):
    filename: Optional[str]
    architecture: str
    top_k: List[Prediction]
    inference_ms: float


@app.get('/health', response_model=HealthResponse)
def health():
    loaded = state['model'] is not None
    return HealthResponse(
        status='ok' if loaded else 'degraded',
        model_loaded=loaded,
        architecture=state['arch'],
        device=str(state['device']) if state['device'] else None,
        error=state['error'],
    )


# A plain `def` (not async) so FastAPI runs the blocking torch call in a threadpool.
@app.post('/predict', response_model=PredictResponse)
def predict_image(
    file: UploadFile = File(..., description='Image file (PNG, JPEG, ...)'),
    top_k: int = Query(3, ge=1, le=len(CLASS_NAMES)),
):
    model = state['model']
    if model is None:
        raise HTTPException(503, detail=f'Model not loaded: {state["error"]}')

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, detail=f'File larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB')
    if not data:
        raise HTTPException(400, detail='Empty file')

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, detail='File is not a valid image')

    start = time.perf_counter()
    ranked = predict(model, state['device'], image, top_k=top_k)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return PredictResponse(
        filename=file.filename,
        architecture=state['arch'],
        top_k=[
            Prediction(class_index=i, label=CLASS_NAMES[i], label_vi=CLASS_NAMES_VI[i], probability=p)
            for i, p in ranked
        ],
        inference_ms=round(elapsed_ms, 2),
    )
