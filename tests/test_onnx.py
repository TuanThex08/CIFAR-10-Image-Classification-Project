"""ONNX export + ONNX Runtime backend tests, using a tiny random SimpleCNN."""
import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')

from export_onnx import export, verify  # noqa: E402
from src.inference import OnnxClassifier, load_model, predict  # noqa: E402
from src.model import SimpleCNN  # noqa: E402


@pytest.fixture(scope='module')
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = SimpleCNN(num_classes=10).eval()
    path = export(model, 'SimpleCNN', tmp_path_factory.mktemp('onnx') / 'm.onnx')
    return model, path


def test_export_matches_torch(exported):
    model, path = exported
    max_diff, agreement = verify(model, path)
    assert max_diff < 1e-3
    assert agreement == 1.0


def test_dynamic_batch(exported):
    _, path = exported
    clf = OnnxClassifier(path)
    for bs in (1, 5):
        assert clf(torch.randn(bs, 3, 32, 32)).shape == (bs, 10)


def test_load_model_reads_metadata(exported):
    _, path = exported
    model, arch = load_model(path, torch.device('cpu'))
    assert isinstance(model, OnnxClassifier)
    assert arch == 'SimpleCNN (ONNX)'


def test_predict_same_ranking_as_torch(exported):
    model, path = exported
    onnx_model, _ = load_model(path, torch.device('cpu'))
    image = Image.new('RGB', (50, 40), (10, 120, 200))
    cpu = torch.device('cpu')
    ref = predict(model, cpu, image, top_k=10)
    out = predict(onnx_model, cpu, image, top_k=10)
    assert [i for i, _ in ref] == [i for i, _ in out]
    assert [p for _, p in ref] == pytest.approx([p for _, p in out], abs=1e-5)


def test_api_serves_onnx_model(exported, monkeypatch):
    import api.main as api_main
    _, path = exported
    monkeypatch.setattr(api_main, 'MODEL_PATH', path)
    monkeypatch.setenv('DEVICE', 'cuda')  # must be ignored for ONNX
    buf = io.BytesIO()
    Image.new('RGB', (32, 32), (0, 200, 0)).save(buf, format='PNG')
    with TestClient(api_main.app) as client:
        health = client.get('/health').json()
        assert health['architecture'] == 'SimpleCNN (ONNX)'
        assert health['device'] == 'cpu'
        r = client.post('/predict', files={'file': ('g.png', buf.getvalue(), 'image/png')})
        assert r.status_code == 200
        assert len(r.json()['top_k']) == 3


def test_api_reports_corrupt_onnx(tmp_path, monkeypatch):
    import api.main as api_main
    bad = tmp_path / 'bad.onnx'
    bad.write_bytes(b'not a model')
    monkeypatch.setattr(api_main, 'MODEL_PATH', bad)
    with TestClient(api_main.app) as client:
        health = client.get('/health').json()
        assert health['model_loaded'] is False
        assert health['error']
        assert client.post('/predict', files={'file': ('a.png', b'x', 'image/png')}).status_code == 503
