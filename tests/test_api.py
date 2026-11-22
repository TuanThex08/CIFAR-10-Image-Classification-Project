import pytest
from fastapi.testclient import TestClient

from api.main import app
from tests.conftest import make_image_bytes


@pytest.fixture(params=["onnx", "torchscript"])
def client(request, exported_model_dir, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(exported_model_dir))
    monkeypatch.setenv("MODEL_BACKEND", request.param)
    monkeypatch.setenv("MAX_UPLOAD_BYTES", str(64 * 1024))
    monkeypatch.setenv("MAX_BATCH_SIZE", "4")
    with TestClient(app) as c:  # `with` runs the lifespan (model loading)
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["backend"] in ("onnx", "torchscript")
    assert body["architecture"] == "simplecnn"


def test_model_info(client):
    body = client.get("/model").json()
    assert body["class_names"][0] == "plane"
    assert len(body["class_names"]) == 10
    assert body["image_size"] == 32


@pytest.mark.parametrize("fmt,mime", [("PNG", "image/png"), ("JPEG", "image/jpeg")])
def test_predict_single(client, fmt, mime):
    files = {"file": (f"img.{fmt.lower()}", make_image_bytes(fmt=fmt), mime)}
    resp = client.post("/predict", files=files, params={"top_k": 5})
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert len(body["top_k"]) == 5
    confidences = [s["confidence"] for s in body["top_k"]]
    assert confidences == sorted(confidences, reverse=True)
    assert body["label"] == body["top_k"][0]["label"]
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert body["filename"] == f"img.{fmt.lower()}"
    assert body["inference_ms"] >= 0


def test_predict_grayscale_and_rgba_are_converted(client):
    import io

    from PIL import Image

    for mode in ("L", "RGBA", "P"):
        buf = io.BytesIO()
        Image.new(mode, (20, 20)).save(buf, format="PNG")
        resp = client.post("/predict", files={"file": ("x.png", buf.getvalue(), "image/png")})
        assert resp.status_code == 200, (mode, resp.text)


def test_predict_rejects_non_image(client):
    resp = client.post("/predict", files={"file": ("a.txt", b"not an image", "text/plain")})
    assert resp.status_code == 400
    assert "not a valid" in resp.json()["detail"]


def test_predict_rejects_empty_file(client):
    resp = client.post("/predict", files={"file": ("a.png", b"", "image/png")})
    assert resp.status_code == 400


def test_predict_rejects_oversized_file(client):
    big = make_image_bytes(size=(1024, 1024), fmt="BMP")  # ~3 MB > 64 KB limit
    resp = client.post("/predict", files={"file": ("big.bmp", big, "image/bmp")})
    assert resp.status_code == 413


def test_predict_validates_top_k(client):
    files = {"file": ("img.png", make_image_bytes(), "image/png")}
    assert client.post("/predict", files=files, params={"top_k": 0}).status_code == 422
    assert client.post("/predict", files=files, params={"top_k": 11}).status_code == 422


def test_predict_requires_file(client):
    assert client.post("/predict").status_code == 422


def test_predict_batch(client):
    files = [
        ("files", ("a.png", make_image_bytes(color=(255, 0, 0)), "image/png")),
        ("files", ("b.png", make_image_bytes(color=(0, 0, 255)), "image/png")),
    ]
    resp = client.post("/predict/batch", files=files, params={"top_k": 2})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [r["filename"] for r in body["results"]] == ["a.png", "b.png"]
    assert all(len(r["top_k"]) == 2 for r in body["results"])


def test_predict_batch_matches_single(client):
    img = make_image_bytes(color=(10, 120, 240))
    single = client.post("/predict", files={"file": ("x.png", img, "image/png")}).json()
    batch = client.post(
        "/predict/batch",
        files=[("files", ("x.png", img, "image/png")), ("files", ("y.png", img, "image/png"))],
    ).json()
    for result in batch["results"]:
        assert result["label"] == single["label"]
        assert result["confidence"] == pytest.approx(single["confidence"], abs=1e-5)


def test_predict_batch_limit(client):
    files = [("files", (f"{i}.png", make_image_bytes(), "image/png")) for i in range(5)]
    assert client.post("/predict/batch", files=files).status_code == 413
