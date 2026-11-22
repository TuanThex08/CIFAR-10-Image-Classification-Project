"""
Streamlit front-end for the CIFAR-10 classifier.

All inference happens in the FastAPI service (api/main.py); this app only uploads
the image and renders the result, so it does not need PyTorch.

Run:
    uvicorn api.main:app --port 8000      # terminal 1
    streamlit run streamlit_app.py        # terminal 2

Environment variables:
    API_URL   Base URL of the inference API (default: http://localhost:8000)
"""
import os

import requests
import streamlit as st
from PIL import Image

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT = 15  # seconds


@st.cache_data(ttl=30, show_spinner=False)
def get_api_health(api_url: str):
    """Return (health_json, error_message). Cached per URL for a few seconds."""
    try:
        resp = requests.get(f"{api_url}/health", timeout=5)
        resp.raise_for_status()
        return resp.json(), None
    except requests.RequestException as exc:
        return None, str(exc)


def call_predict(filename: str, data: bytes, mime: str, top_k: int = 3):
    resp = requests.post(
        f"{API_URL}/predict",
        files={"file": (filename, data, mime or "application/octet-stream")},
        params={"top_k": top_k},
        timeout=REQUEST_TIMEOUT,
    )
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(f"API trả về lỗi {resp.status_code}: {detail}")
    return resp.json()


# ---------------- UI ----------------
st.set_page_config(page_title="CIFAR-10 Classifier", page_icon="📷", layout="centered")

st.title("CIFAR-10 Image Classification")
st.write("Tải ảnh lên để mô hình CNN dự đoán lớp CIFAR-10 (qua Inference API).")

st.sidebar.header("Hướng dẫn")
st.sidebar.write(
    "1. Tải ảnh lên (PNG/JPG).\n"
    "2. Bấm **Dự đoán**.\n"
    "3. Xem top dự đoán và độ tin cậy."
)

health, error = get_api_health(API_URL)
if health is None:
    st.error(
        f"Không kết nối được Inference API tại `{API_URL}`.\n\n"
        f"Chạy API bằng: `uvicorn api.main:app --port 8000`\n\nChi tiết: {error}"
    )
    st.stop()

st.sidebar.markdown("---")
st.sidebar.caption(
    f"API: `{API_URL}`  \nModel: `{health['architecture']}`  \nBackend: `{health['backend']}`"
)

uploaded_file = st.file_uploader("Chọn ảnh để dự đoán", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    st.image(Image.open(uploaded_file), caption="Ảnh đầu vào")

    if st.button("Dự đoán"):
        with st.spinner("Đang suy luận..."):
            try:
                result = call_predict(uploaded_file.name, image_bytes, uploaded_file.type)
            except (requests.RequestException, RuntimeError) as exc:
                st.error(f"Dự đoán thất bại: {exc}")
                st.stop()

        st.subheader("Kết quả dự đoán")
        for item in result["top_k"]:
            st.write(f"- **{item['label']}**: {item['confidence'] * 100:.2f}%")
        st.caption(f"Thời gian suy luận: {result['inference_ms']:.1f} ms")

        st.markdown("---")
        st.subheader("Xác suất của 10 lớp")
        probs = result["probabilities"]
        st.table({
            "Class": list(probs.keys()),
            "Confidence": [f"{p * 100:.2f}%" for p in probs.values()],
        })
