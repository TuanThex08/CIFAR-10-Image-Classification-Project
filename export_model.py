"""
Export the trained PyTorch checkpoint to ONNX and TorchScript for deployment.

The exported files are what the inference API (`api/`) loads, so the server
does not need PyTorch when it runs the ONNX backend.

Outputs (in --out-dir, default: models/):
    model.onnx            ONNX graph, dynamic batch dimension, outputs logits
    model.torchscript.pt  Traced TorchScript module, outputs logits
    model_meta.json       Architecture, class names and preprocessing parameters

Usage:
    python export_model.py                       # auto-detect architecture
    python export_model.py --arch resnet18
    python export_model.py --checkpoint models/best_model.pt --out-dir models
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.config import config
from src.model import SimpleCNN, resnet18

CLASS_NAMES = [
    "plane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
# Must match the normalization used during training (src/dataset.py).
MEAN = [0.4914, 0.4822, 0.4465]
STD = [0.2023, 0.1994, 0.2010]

ARCHITECTURES = {
    "resnet18": resnet18,
    "simplecnn": SimpleCNN,
}

ONNX_FILENAME = "model.onnx"
TORCHSCRIPT_FILENAME = "model.torchscript.pt"
META_FILENAME = "model_meta.json"
INPUT_NAME = "input"
OUTPUT_NAME = "logits"


def load_checkpoint(path: Path, arch: str | None = None) -> tuple[nn.Module, str]:
    """Load a state_dict checkpoint, detecting the architecture if not given."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    candidates = [arch] if arch else list(ARCHITECTURES)
    errors = {}
    for name in candidates:
        model = ARCHITECTURES[name](num_classes=config.NUM_CLASSES)
        try:
            model.load_state_dict(state)
        except RuntimeError as exc:
            errors[name] = str(exc).splitlines()[0]
            continue
        model.eval()
        return model, name

    details = "\n".join(f"  {k}: {v}" for k, v in errors.items())
    raise RuntimeError(f"Checkpoint {path} does not match any architecture:\n{details}")


def dummy_input(batch_size: int = 1) -> torch.Tensor:
    return torch.randn(batch_size, config.INPUT_CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE)


def export_onnx(model: nn.Module, path: Path, opset: int = 17) -> None:
    kwargs = dict(
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
        opset_version=opset,
    )
    # Use the TorchScript-based exporter: it is stable for plain CNNs and does not
    # need onnxscript. The `dynamo` flag only exists on torch >= 2.5.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*legacy TorchScript-based ONNX export.*")
        torch.onnx.export(model, dummy_input(), str(path), **kwargs)

    import onnx

    onnx.checker.check_model(onnx.load(str(path)))


def export_torchscript(model: nn.Module, path: Path) -> None:
    with torch.no_grad():
        traced = torch.jit.trace(model, dummy_input())
    traced.save(str(path))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_metadata(out_dir: Path, arch: str, checkpoint: Path | None, opset: int) -> dict:
    meta = {
        "architecture": arch,
        "num_classes": config.NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "image_size": config.IMAGE_SIZE,
        "mean": MEAN,
        "std": STD,
        "input_name": INPUT_NAME,
        "output_name": OUTPUT_NAME,
        "output": "logits",
        "onnx_opset": opset,
        "files": {"onnx": ONNX_FILENAME, "torchscript": TORCHSCRIPT_FILENAME},
        "source_checkpoint": checkpoint.name if checkpoint else None,
        "source_sha256": sha256(checkpoint) if checkpoint else None,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch_version": torch.__version__,
    }
    (out_dir / META_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def verify(model: nn.Module, out_dir: Path, atol: float = 1e-4) -> dict:
    """Check that ONNX Runtime and TorchScript reproduce the PyTorch logits."""
    import onnxruntime as ort

    x = dummy_input(batch_size=4)
    with torch.no_grad():
        expected = model(x).numpy()

    session = ort.InferenceSession(
        str(out_dir / ONNX_FILENAME), providers=["CPUExecutionProvider"]
    )
    onnx_out = session.run(None, {INPUT_NAME: x.numpy()})[0]

    ts_model = torch.jit.load(str(out_dir / TORCHSCRIPT_FILENAME), map_location="cpu")
    with torch.no_grad():
        ts_out = ts_model(x).numpy()

    diffs = {
        "onnx": float(np.max(np.abs(onnx_out - expected))),
        "torchscript": float(np.max(np.abs(ts_out - expected))),
    }
    for name, diff in diffs.items():
        if diff > atol:
            raise AssertionError(f"{name} output differs from PyTorch by {diff:.2e} (> {atol})")
    return diffs


def export_all(
    model: nn.Module,
    arch: str,
    out_dir: Path,
    checkpoint: Path | None = None,
    opset: int = 17,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    export_onnx(model, out_dir / ONNX_FILENAME, opset=opset)
    export_torchscript(model, out_dir / TORCHSCRIPT_FILENAME)
    meta = write_metadata(out_dir, arch, checkpoint, opset)
    meta["max_abs_diff"] = verify(model, out_dir)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model to ONNX and TorchScript")
    parser.add_argument("--checkpoint", type=Path, default=config.MODEL_DIR / "best_model.pt")
    parser.add_argument("--arch", choices=list(ARCHITECTURES), default=None,
                        help="Model architecture (auto-detected if omitted)")
    parser.add_argument("--out-dir", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}. Train first: python main.py train")

    model, arch = load_checkpoint(args.checkpoint, args.arch)
    print(f"[*] Loaded {args.checkpoint} as '{arch}'")

    meta = export_all(model, arch, args.out_dir, checkpoint=args.checkpoint, opset=args.opset)

    for key in ("onnx", "torchscript"):
        path = args.out_dir / meta["files"][key]
        print(f"[✓] {key:<11} {path}  ({path.stat().st_size / 1e6:.1f} MB, "
              f"max |diff| vs PyTorch = {meta['max_abs_diff'][key]:.1e})")
    print(f"[✓] metadata    {args.out_dir / META_FILENAME}")


if __name__ == "__main__":
    main()
