"""
Model loading, preprocessing and prediction.

This module deliberately avoids importing torch/torchvision at module level so the
ONNX backend can run on a server with only numpy, Pillow and onnxruntime installed.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

META_FILENAME = "model_meta.json"
BACKENDS = ("onnx", "torchscript")

# Reject absurdly large images before decoding them fully (decompression bombs).
Image.MAX_IMAGE_PIXELS = 40_000_000


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as an image."""


@dataclass(frozen=True)
class ModelMeta:
    architecture: str
    class_names: List[str]
    image_size: int
    mean: List[float]
    std: List[float]
    files: Dict[str, str]

    @classmethod
    def load(cls, model_dir: Path) -> "ModelMeta":
        path = model_dir / META_FILENAME
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Export the model first: python export_model.py"
            )
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            architecture=raw["architecture"],
            class_names=list(raw["class_names"]),
            image_size=int(raw["image_size"]),
            mean=[float(v) for v in raw["mean"]],
            std=[float(v) for v in raw["std"]],
            files=dict(raw["files"]),
        )


@dataclass(frozen=True)
class Prediction:
    top_k: List[tuple]  # [(label, confidence), ...] sorted by confidence desc
    probabilities: Dict[str, float]


def decode_image(data: bytes) -> Image.Image:
    """Decode raw bytes into an RGB PIL image."""
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise InvalidImageError("file is not a valid or supported image") from exc
    return image.convert("RGB")


def preprocess(images: Sequence[Image.Image], meta: ModelMeta) -> np.ndarray:
    """
    Resize + normalize to an (N, 3, H, W) float32 batch.

    Equivalent to torchvision's
    Compose([Resize((S, S)), ToTensor(), Normalize(mean, std)]) on PIL images.
    """
    size = meta.image_size
    mean = np.asarray(meta.mean, dtype=np.float32)
    std = np.asarray(meta.std, dtype=np.float32)
    batch = np.empty((len(images), 3, size, size), dtype=np.float32)
    for i, image in enumerate(images):
        resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        batch[i] = ((arr - mean) / std).transpose(2, 0, 1)
    return batch


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class Predictor:
    """Backend-agnostic predictor. Subclasses implement `_logits`."""

    backend = "base"

    def __init__(self, meta: ModelMeta):
        self.meta = meta

    def _logits(self, batch: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, images: Sequence[Image.Image], top_k: int = 3) -> List[Prediction]:
        if not images:
            return []
        probs = softmax(self._logits(preprocess(images, self.meta)).astype(np.float32))
        names = self.meta.class_names
        k = max(1, min(top_k, len(names)))
        results = []
        for row in probs:
            order = np.argsort(row)[::-1][:k]
            results.append(
                Prediction(
                    top_k=[(names[i], float(row[i])) for i in order],
                    probabilities={names[i]: float(p) for i, p in enumerate(row)},
                )
            )
        return results


class OnnxPredictor(Predictor):
    backend = "onnx"

    def __init__(self, meta: ModelMeta, model_path: Path, num_threads: Optional[int] = None):
        super().__init__(meta)
        import onnxruntime as ort

        options = ort.SessionOptions()
        if num_threads:
            options.intra_op_num_threads = num_threads
            options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def _logits(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: batch})[0]


class TorchScriptPredictor(Predictor):
    backend = "torchscript"

    def __init__(self, meta: ModelMeta, model_path: Path, num_threads: Optional[int] = None):
        super().__init__(meta)
        import torch

        if num_threads:
            torch.set_num_threads(num_threads)
        self._torch = torch
        self.module = torch.jit.load(str(model_path), map_location="cpu").eval()

    def _logits(self, batch: np.ndarray) -> np.ndarray:
        with self._torch.inference_mode():
            return self.module(self._torch.from_numpy(batch)).numpy()


def load_predictor(
    model_dir: Path, backend: str = "onnx", num_threads: Optional[int] = None
) -> Predictor:
    backend = backend.lower()
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend '{backend}'. Choose one of: {', '.join(BACKENDS)}")

    meta = ModelMeta.load(model_dir)
    model_path = model_dir / meta.files[backend]
    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_path} not found. Export the model first: python export_model.py"
        )

    cls = OnnxPredictor if backend == "onnx" else TorchScriptPredictor
    return cls(meta, model_path, num_threads=num_threads)
