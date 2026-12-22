"""Tests for the FastAPI app. They use a tiny random SimpleCNN checkpoint,
so they do not need models/best_model.pt or a GPU."""
import io
import os

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.model import SimpleCNN


def png_bytes(size=(64, 48), color=(200, 30, 30)):
    buf = io.BytesIO()
    Image.new('RGB', size, color).save(buf, format='PNG')
    return buf.getvalue()


def make_client(monkeypatch, model_path):
    import api.main as api_main
    monkeypatch.setattr(api_main, 'MODEL_PATH', model_path)
    monkeypatch.setenv('DEVICE', 'cpu')
    return TestClient(api_main.app)


@pytest.fixture
def client(tmp_path, monkeypatch):
    path = tmp_path / 'model.pt'
    torch.save(SimpleCNN(num_classes=10).state_dict(), path)
    with make_client(monkeypatch, path) as c:  # `with` runs the lifespan (model load)
        yield c


def test_health_ok(client):
    r = client.get('/health')
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'ok'
    assert body['model_loaded'] is True
    assert body['architecture'] == 'SimpleCNN'
    assert body['device'] == 'cpu'


def test_predict_returns_sorted_top_k(client):
    r = client.post('/predict?top_k=5', files={'file': ('red.png', png_bytes(), 'image/png')})
    assert r.status_code == 200
    body = r.json()
    assert body['filename'] == 'red.png'
    probs = [p['probability'] for p in body['top_k']]
    assert len(probs) == 5
    assert probs == sorted(probs, reverse=True)
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert {'class_index', 'label', 'label_vi'} <= body['top_k'][0].keys()


def test_predict_all_classes_sum_to_one(client):
    r = client.post('/predict?top_k=10', files={'file': ('a.png', png_bytes(), 'image/png')})
    assert r.status_code == 200
    assert sum(p['probability'] for p in r.json()['top_k']) == pytest.approx(1.0, abs=1e-4)


def test_predict_grayscale_image(client):
    buf = io.BytesIO()
    Image.new('L', (32, 32), 128).save(buf, format='JPEG')
    r = client.post('/predict', files={'file': ('g.jpg', buf.getvalue(), 'image/jpeg')})
    assert r.status_code == 200


def test_predict_rejects_non_image(client):
    r = client.post('/predict', files={'file': ('x.txt', b'not an image', 'text/plain')})
    assert r.status_code == 400


def test_predict_rejects_empty_file(client):
    r = client.post('/predict', files={'file': ('e.png', b'', 'image/png')})
    assert r.status_code == 400


def test_predict_rejects_bad_top_k(client):
    r = client.post('/predict?top_k=11', files={'file': ('a.png', png_bytes(), 'image/png')})
    assert r.status_code == 422


def test_predict_rejects_oversized_file(client, monkeypatch):
    import api.main as api_main
    monkeypatch.setattr(api_main, 'MAX_UPLOAD_BYTES', 100)
    r = client.post('/predict', files={'file': ('a.png', png_bytes((256, 256)), 'image/png')})
    assert r.status_code == 413


def test_missing_model_degrades(tmp_path, monkeypatch):
    with make_client(monkeypatch, tmp_path / 'missing.pt') as c:
        health = c.get('/health').json()
        assert health['status'] == 'degraded'
        assert health['model_loaded'] is False
        assert 'not found' in health['error']
        r = c.post('/predict', files={'file': ('a.png', png_bytes(), 'image/png')})
        assert r.status_code == 503
