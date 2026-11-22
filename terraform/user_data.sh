#!/bin/bash
# NOTE: rendered by Terraform templatefile(). Dollar-brace placeholders are Terraform
# variables; plain "$VAR" (no braces) is used for shell variables.
set -euxo pipefail

export DEBIAN_FRONTEND=noninteractive

# --- 1. System packages ---
apt-get update
apt-get upgrade -y

# Add deadsnakes PPA for Python 3.12 (Ubuntu 22.04 ships 3.10)
apt-get install -y software-properties-common
add-apt-repository -y ppa:deadsnakes/ppa
apt-get update
apt-get install -y python3.12 python3.12-venv python3.12-dev git git-lfs

# --- 2. Clone repository ---
# Model files are stored with Git LFS. Skip LFS on clone, then pull only the
# artifacts the API needs (ONNX model); metadata JSON is a normal git file.
APP_DIR="/opt/cifar10-app"
git lfs install --system
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 ${github_repo_url} "$APP_DIR"
cd "$APP_DIR"
git lfs pull --include="models/model.onnx"
test -f models/model_meta.json
python3.12 -c "import sys; d=open('models/model.onnx','rb').read(64); sys.exit(1 if d.startswith(b'version https://git-lfs') else 0)"

# --- 3. Python virtual environment & dependencies ---
# ONNX Runtime backend: no PyTorch needed (~50 MB instead of ~200 MB+, far less RAM).
python3.12 -m venv venv
venv/bin/pip install --upgrade pip
venv/bin/pip install --no-cache-dir -r api/requirements.txt

# --- 4. Create dedicated system user ---
useradd --system --no-create-home --shell /bin/false cifar-app
chown -R cifar-app:cifar-app "$APP_DIR"

# --- 5. Inference API service (internal only, bound to localhost) ---
cat > /etc/systemd/system/cifar-api.service << 'UNIT'
[Unit]
Description=CIFAR-10 Inference API (FastAPI + ONNX Runtime)
After=network.target

[Service]
Type=simple
User=cifar-app
Group=cifar-app
WorkingDirectory=/opt/cifar10-app
Environment=MODEL_BACKEND=onnx
Environment=INFERENCE_THREADS=2
ExecStart=/opt/cifar10-app/venv/bin/uvicorn api.main:app \
    --host 127.0.0.1 \
    --port ${api_port} \
    --workers 1
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT

# --- 6. Streamlit front-end service (calls the API) ---
cat > /etc/systemd/system/streamlit.service << 'UNIT'
[Unit]
Description=CIFAR-10 Streamlit Front-end
After=network.target cifar-api.service
Wants=cifar-api.service

[Service]
Type=simple
User=cifar-app
Group=cifar-app
WorkingDirectory=/opt/cifar10-app
Environment=HOME=/opt/cifar10-app
Environment=API_URL=http://127.0.0.1:${api_port}
ExecStart=/opt/cifar10-app/venv/bin/streamlit run streamlit_app.py \
    --server.port=${app_port} \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT

# --- 7. Enable and start services ---
systemctl daemon-reload
systemctl enable --now cifar-api.service
systemctl enable --now streamlit.service

# --- 8. Wait for the API to become healthy, then mark completion ---
for i in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${api_port}/health"; then break; fi
  sleep 2
done
echo "Setup complete at $(date)" > /opt/cifar10-app/setup-complete.txt
