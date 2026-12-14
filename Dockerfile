# Mot image dung cho ca 2 container tren EC2:
#   - mac dinh (CMD):  Streamlit, cong 8501
#   - ghi de lenh:     uvicorn api.main:app --host 0.0.0.0 --port 8000
# Model KHONG nam trong image: EC2 tai tu S3 roi mount vao /app/models.

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*


# 1) PyTorch ban CPU: nho hon nhieu so voi ban CUDA (>2 GB), giu image duoi 500 MB free tier ECR
RUN pip install torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cpu

# 2) Thu vien con lai. Copy requirements truoc code de Docker cache lop nay
COPY requirements-deploy.txt .
RUN pip install -r requirements-deploy.txt

# 3) Chay bang user thuong, khong chay bang root
RUN useradd --create-home --uid 1000 app

# 4) Chi copy nhung gi app can luc chay
COPY --chown=app:app src/ src/
COPY --chown=app:app api/ api/
COPY --chown=app:app streamlit_app.py .
COPY --chown=app:app .streamlit/ .streamlit/
COPY --chown=app:app dataset_samples/ dataset_samples/

# src/config.py tu tao data/, models/, results/ khi import -> tao san va cap quyen
RUN mkdir -p data models results && chown app:app data models results

USER app

EXPOSE 8501 8000

CMD ["streamlit", "run", "streamlit_app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
