import io
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from export_model import export_all  # noqa: E402
from src.model import SimpleCNN  # noqa: E402


@pytest.fixture(scope="session")
def exported_model_dir(tmp_path_factory) -> Path:
    """Export a randomly initialised SimpleCNN so tests don't depend on a trained checkpoint."""
    torch.manual_seed(0)
    model = SimpleCNN(num_classes=10).eval()
    out_dir = tmp_path_factory.mktemp("models")
    export_all(model, "simplecnn", out_dir)
    return out_dir


def make_image_bytes(size=(48, 40), color=(200, 30, 60), fmt="PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()
