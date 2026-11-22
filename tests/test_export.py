import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from api.inference import ModelMeta, load_predictor, preprocess
from export_model import META_FILENAME, export_all
from src.model import resnet18


def test_export_writes_all_artifacts(exported_model_dir):
    meta = ModelMeta.load(exported_model_dir)
    assert meta.architecture == "simplecnn"
    assert len(meta.class_names) == 10
    assert (exported_model_dir / meta.files["onnx"]).exists()
    assert (exported_model_dir / meta.files["torchscript"]).exists()
    assert (exported_model_dir / META_FILENAME).exists()


def test_resnet18_export_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    meta = export_all(resnet18(num_classes=10).eval(), "resnet18", tmp_path)
    assert meta["max_abs_diff"]["onnx"] < 1e-4
    assert meta["max_abs_diff"]["torchscript"] < 1e-4


def test_preprocess_matches_torchvision(exported_model_dir):
    """The API's numpy preprocessing must equal the torchvision pipeline used before."""
    meta = ModelMeta.load(exported_model_dir)
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, size=(57, 83, 3), dtype=np.uint8))

    reference = transforms.Compose([
        transforms.Resize((meta.image_size, meta.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(meta.mean, meta.std),
    ])(image).numpy()

    ours = preprocess([image], meta)[0]
    assert ours.shape == reference.shape
    np.testing.assert_allclose(ours, reference, atol=1e-5)


def test_onnx_and_torchscript_backends_agree(exported_model_dir):
    rng = np.random.default_rng(1)
    images = [
        Image.fromarray(rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)) for _ in range(3)
    ]
    onnx_preds = load_predictor(exported_model_dir, "onnx").predict(images, top_k=10)
    ts_preds = load_predictor(exported_model_dir, "torchscript").predict(images, top_k=10)
    for a, b in zip(onnx_preds, ts_preds):
        assert [l for l, _ in a.top_k] == [l for l, _ in b.top_k]
        for label in a.probabilities:
            assert a.probabilities[label] == pytest.approx(b.probabilities[label], abs=1e-5)


def test_unknown_backend_rejected(exported_model_dir):
    with pytest.raises(ValueError):
        load_predictor(exported_model_dir, "tensorrt")
