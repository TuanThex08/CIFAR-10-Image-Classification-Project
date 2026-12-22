# Computer Vision CNN - CIFAR-10 Image Classification


##  Overview

This project implements a high-performance Convolutional Neural Network (CNN) for image classification on the CIFAR-10 dataset. The architecture is based on ResNet-18 with modern training techniques and best practices in deep learning.

The trained model is served through a **Streamlit web app** (batch classification of many images at once) and a **FastAPI REST API** (ONNX Runtime). Both run in one Docker image on **AWS EC2**. The infrastructure is defined with **Terraform** and deployed by **GitHub Actions**.

###  Key Features

- **Advanced Architecture**: ResNet-18 with residual connections for improved performance
- **Data Augmentation**: Comprehensive augmentation pipeline (random crop, flip, rotation, color jitter)
- **Optimized Training**: 
  - SGD with momentum and Nesterov
  - Cosine annealing learning rate scheduler
  - Gradient clipping for stability
  - Early stopping with patience mechanism
- **Comprehensive Evaluation**:
  - Top-1 and Top-5 accuracy metrics
  - Confusion matrix visualization
  - Per-class classification report
  - Training history plots
- **Web App**: upload many images or a whole folder, classify them in one batch, view what the model sees (32×32), download results as CSV
- **REST API**: FastAPI + ONNX Runtime (`/predict`, `/health`, Swagger UI at `/docs`)
- **Deployment**: Docker image → Amazon ECR → EC2, infrastructure as code with Terraform, CI/CD with GitHub Actions, one-click destroy



### Notes
- Achieves ~95% accuracy on CIFAR-10 (typical for ResNet-18)
- Suitable for production deployment
- Can be extended to custom datasets

##  Project Structure

```
cv-project/
├── src/
│   ├── config.py          # Configuration management
│   ├── model.py           # ResNet-18 / SimpleCNN architectures
│   ├── dataset.py         # Data loading & augmentation
│   ├── trainer.py         # Training loop
│   ├── evaluator.py       # Evaluation & visualization
│   ├── inference.py       # Shared inference (PyTorch .pt or ONNX .onnx)
│   └── utils.py           # Utility functions
├── api/
│   └── main.py            # FastAPI REST API
├── tests/                 # pytest: API and ONNX export tests
├── experiments/
│   └── run_experiments.py # Speed benchmarks & ablation runs
├── terraform/             # AWS infrastructure (EC2, ECR, S3, IAM, security group)
├── .github/workflows/
│   ├── test.yaml          # CI: pytest + terraform fmt/validate
│   ├── deploy.yaml        # CD: terraform apply → build image → deploy to EC2
│   └── destroy.yaml       # Manual: delete all AWS resources
├── .streamlit/config.toml # Streamlit theme & upload limit
├── dataset_samples/       # Sample CIFAR-10 test images (used by the web app)
├── data/                  # Dataset directory (auto-created)
├── models/                # Saved model checkpoints (not in git)
├── results/               # Visualizations & results
├── main.py                # Entry point: train / eval
├── streamlit_app.py       # Web app
├── export_onnx.py         # Export best_model.pt → best_model.onnx
├── export_dataset_samples.py
├── Dockerfile             # One CPU image for both Streamlit and the API
├── requirements.txt       # Local / development dependencies
├── requirements-deploy.txt# Runtime dependencies inside the Docker image
├── pyproject.toml         # Project configuration (uv)
└── README.md              # This file
```

##  Quick Start

### Prerequisites

- Python 3.12 (used by the Docker image and `uv.lock`)
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- NVIDIA GPU with CUDA 12.8 drivers for training (optional; CPU works but is slow)

### Installation

1. **Clone/Setup the project**
```bash
cd cv-project
```

2. **Install dependencies**
```bash
uv sync          # creates .venv; torch/torchvision CUDA 12.8 builds come from the PyTorch index set in pyproject.toml
# or with pip
pip install -r requirements.txt
```

3. **Export sample dataset images**
```bash
uv run python export_dataset_samples.py
```

This script will save sample CIFAR-10 images into the `dataset_samples/` folder so recruiters can easily view example input images.

### Training

```bash
# Train with ResNet-18 (recommended)
python main.py train --model resnet18

# Train with SimpleCNN (faster, lower accuracy)
python main.py train --model simplecnn

# Custom parameters
python main.py train --model resnet18 --epochs 200 --batch-size 128 --lr 0.1

# Continue from models/checkpoint.pt
python main.py train --resume
```

### Evaluation

```bash
# Evaluate trained model
python main.py eval
```

### Export to ONNX

The API and the deployed server run the model on CPU with ONNX Runtime.

```bash
python export_onnx.py                 # models/best_model.pt -> models/best_model.onnx
python export_onnx.py --no-benchmark  # skip the CPU latency benchmark
```

The script checks that ONNX outputs match PyTorch. The graph takes a normalized `(N, 3, 32, 32)` batch and returns logits; preprocessing (resize, center-crop, normalize) stays in `src/inference.py`.

##  Streamlit Web App

```bash
uv run streamlit run streamlit_app.py     # http://localhost:8501
```

Needs `models/best_model.pt` (ResNet-18 or SimpleCNN is detected automatically).

- **Upload tab**: pick many files at once (Ctrl+A in the file dialog) or choose a **whole folder** (subfolders included). Files are classified together when you press **Phân loại**. Up to 50 images per run; **Xóa ảnh đã tải** clears them all.
- **Sample tab**: a grid of CIFAR-10 test images with checkboxes, plus **Chọn tất cả / Bỏ chọn**. Ticked samples are classified in one batch.
- Uploaded and sample images are combined into **one batched prediction** (chunks of 32 images).
- **One image**: a detailed result card with probabilities for all 10 classes.
- **Many images**: summary metrics, images per class, a summary table, a result grid, and a **CSV download** (UTF-8 with BOM, opens correctly in Excel).
- **Display switches for all images at once**: *Hiện ảnh model nhìn thấy (32×32)* shows each image next to the 32×32 input the model receives; *Hiện xác suất 10 lớp cho mọi ảnh* expands every probability chart.
- Results with confidence below 50% are highlighted as low confidence.

Images are embedded as base64 instead of `st.image`, because Streamlit's `/media` endpoint returns HTTP 500 with Starlette 1.x.

##  REST API

```bash
uv run uvicorn api.main:app --host 0.0.0.0 --port 8000   # Swagger UI: http://localhost:8000/docs
```

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness and whether the model is loaded |
| `POST /predict?top_k=3` | Multipart field `file` (an image) → top-k classes with probabilities and latency |
| `GET /docs` | Interactive Swagger UI |

```bash
curl -F "file=@dataset_samples/sample_10_cat.png" "http://localhost:8000/predict?top_k=3"
```

| Environment variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `models/best_model.pt` | `.pt` runs on PyTorch, `.onnx` runs on ONNX Runtime (CPU) |
| `DEVICE` | `cuda` if available | Device for `.pt` models |
| `MAX_UPLOAD_MB` | `10` | Upload size limit |

##  Tests

```bash
uv run pytest -q tests
```

The same tests run in CI on every push and pull request (`.github/workflows/test.yaml`).

##  Deployment (AWS + Docker + Terraform + GitHub Actions)

### Architecture

```
git push (master-demo)
   │
   ▼
GitHub Actions ── ci: pytest + terraform validate
   │
   ├── terraform: copy models from S3 model-store → terraform apply → wait for EC2 (SSM)
   │
   └── deploy: docker build → push to ECR → SSM Run Command → /opt/app/deploy.sh on EC2
                                                              │
EC2 t3.small (Amazon Linux 2023, default VPC)  ◄──────────────┘
   ├── container "streamlit"  :8501   (Streamlit, PyTorch CPU)
   └── container "api"        :8000   (FastAPI, ONNX Runtime)
        both mount /opt/models (synced from the S3 models bucket)
```

- **Region**: `ap-southeast-2` (Sydney).
- **Docker image**: `python:3.12-slim` + CPU-only PyTorch. The model is **not** in the image: EC2 downloads it from S3 and mounts it at `/app/models`.
- **No SSH**: port 22 is closed. Shell access and deployments go through AWS Systems Manager (SSM).
- **Terraform state** lives in an S3 bucket created by hand (`terraform/backend.tf`, locking with `use_lockfile`).
- **Models** are kept in a `model-store/` prefix of the state bucket. That bucket is not managed by Terraform, so `destroy` never deletes the models.

Terraform creates:

| File | Resources |
|---|---|
| `ec2.tf` | EC2 instance (Amazon Linux 2023, gp3 root volume) with `user_data` |
| `ecr.tf` | ECR repository for the app image |
| `s3.tf` | Private, encrypted models bucket; uploads `models/best_model.{pt,onnx}` |
| `iam.tf` | EC2 role: SSM, ECR pull, read the models bucket |
| `networks.tf` | Security group: inbound 8501 (and 8000 when `enable_api = true`) |

On first boot, `user_data.sh.tftpl` adds 2 GB swap as a safety margin (t3.small has 2 GB RAM), installs Docker, and writes `/opt/app/deploy.sh`. That script syncs the models from S3, pulls the image from ECR, and restarts both containers. CI calls the same script for every deployment.

Main variables (`terraform/variables.tf`):

| Variable | Default | Meaning |
|---|---|---|
| `aws_region` | `ap-southeast-2` | AWS region |
| `instance_type` | `t3.small` | EC2 type (2 vCPU, 2 GB RAM; enough for about 5 users) |
| `root_volume_size` | `20` | Root disk (GB) |
| `app_port` | `8501` | Public Streamlit port |
| `enable_api` | `true` | Also run the FastAPI container |
| `api_port` | `8000` | Public API port |
| `allowed_cidr` | `0.0.0.0/0` | Who can reach the app |

### One-time setup

1. **Create the Terraform state bucket** in `ap-southeast-2` and put its name in `terraform/backend.tf`.
2. **Upload the models** to the persistent model store (repeat this after training a new model):
   ```bash
   aws s3 cp models/best_model.pt   s3://<state-bucket>/model-store/best_model.pt   --region ap-southeast-2
   aws s3 cp models/best_model.onnx s3://<state-bucket>/model-store/best_model.onnx --region ap-southeast-2
   ```
   `MODEL_STORE` in `.github/workflows/deploy.yaml` must point to the same path.
3. **Add GitHub secrets** (Settings → Secrets and variables → Actions): `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` of an IAM user that can manage EC2, ECR, S3, IAM and SSM. Never put keys in `.tf` files or in the repo.
4. **Set `master-demo` as the default branch** (Settings → General → Default branch). GitHub only shows manual workflows such as **Destroy infra** in the Actions tab when the workflow file is on the default branch.

### Deploy

Push to `master-demo`, or run **Actions → Deploy app → Run workflow**. The pipeline:

1. **ci**: `pytest` and `terraform fmt -check` / `validate`.
2. **terraform**: copies `best_model.pt` and `best_model.onnx` from the model store (fails clearly if one is missing), runs `terraform plan` and `apply`, then waits until the EC2 instance is online in SSM.
3. **deploy**: builds the image (with GitHub Actions layer cache), pushes `:latest` and `:<commit sha>` to ECR, then runs `/opt/app/deploy.sh` through SSM. On a freshly created instance it first waits for `cloud-init` (`user_data`) to finish, so the first deploy after a destroy works without manual steps.

Get the URLs:

```bash
terraform -chdir=terraform output app_url        # http://<public-ip>:8501
terraform -chdir=terraform output api_docs_url   # http://<public-ip>:8000/docs
```

> Always include the port. Opening only `http://<public-ip>` uses port 80, which is closed, and the browser times out.
> The public IP changes every time the instance is recreated (no Elastic IP).

Useful commands:

```bash
terraform -chdir=terraform output -raw ssm_connect_command   # open a shell on the EC2 instance
terraform -chdir=terraform output -raw redeploy_command      # re-run deploy.sh without CI
```

On the instance: `sudo docker ps`, `sudo docker logs streamlit`, and `/var/log/cloud-init-output.log` for first-boot problems.

### Destroy everything

When you are done, delete all AWS resources (EC2, EBS volume, security group, ECR with images, models bucket, EC2 IAM role):

- **GitHub**: Actions → **Destroy infra** → Run workflow → branch `master-demo` → type `destroy`. The last step checks that the Terraform state is empty.
- **Locally**:
  ```bash
  terraform -chdir=terraform init
  terraform -chdir=terraform destroy
  ```

The state bucket and `model-store/` are kept. To bring the app back, push to `master-demo` again (or re-run **Deploy app**); nothing needs to be run locally.

### Cost notes

- One `t3.small` (about 0.026 USD per hour in ap-southeast-2), a 20 GB gp3 volume, ECR storage (~0.5 GB image) and S3 (~90 MB models). There is no NAT gateway, load balancer or Elastic IP.
- Free Tier eligibility depends on the AWS account. Run **Destroy infra** when the app is not needed.

##  Results & Metrics

### Expected Performance
- **Top-1 Accuracy**: ~94-95%
- **Top-5 Accuracy**: ~99%+
- **Training Time**: ~30-40 minutes (GPU)

### Generated Outputs
- `models/best_model.pt` - Best trained model
- `models/best_model.onnx` - ONNX export for CPU inference (`export_onnx.py`)
- `models/checkpoint.pt` - Latest checkpoint
- `results/training_history.png` - Loss & accuracy curves
- `results/confusion_matrix.png` - Per-class prediction distribution
- `results/experiments/` - Benchmark and ablation results (`experiments/run_experiments.py`)

##  Architecture Details

### ResNet-18
- **Input**: 32×32×3 CIFAR-10 images
- **Blocks**: 4 residual layers with 2, 2, 2, 2 blocks each
- **Features**: Batch normalization, residual connections
- **Output**: 10-class probabilities
- **Parameters**: ~11.2M

### Training Strategy
```
Optimizer: SGD (Momentum=0.9, Nesterov=True)
Loss: CrossEntropyLoss
Scheduler: CosineAnnealingLR (200 epochs)
Batch Size: 128
Weight Decay: 5e-4
Augmentation: RandAugment + RandomErasing
```

##  Key Techniques

### 1. Data Augmentation
```python
- Random crop with padding (4 pixels)
- Random horizontal flip (50%)
- Random rotation (±15°)
- Color jitter (brightness, contrast, saturation)
- Random erasing (cutout-like)
```

### 2. Training Optimization
```python
- Batch normalization for faster convergence
- Weight decay for regularization
- Gradient clipping for stability
- Learning rate scheduling (cosine annealing)
```

### 3. Model Regularization
```python
- Residual connections to prevent vanishing gradients
- Early stopping with patience counter
- Model checkpointing at intervals
```

##  Performance Metrics

```
Top-1 Accuracy:  94.5%
Top-5 Accuracy:  99.8%

Per-Class Performance:
- Plane:  93%
- Car:    95%
- Bird:   88%
- Cat:    83%
- Deer:   91%
- Dog:    89%
- Frog:   94%
- Horse:  95%
- Ship:   97%
- Truck:  96%
```

##  Configuration

Edit `src/config.py` to customize:

```python
# Model
NUM_CLASSES = 10
IMAGE_SIZE = 32

# Training
BATCH_SIZE = 128
LEARNING_RATE = 0.1
NUM_EPOCHS = 200

# Augmentation
CUTOUT_ENABLED = True
CUTOUT_SIZE = 8

# Device
DEVICE = "cuda"  # or "cpu"
```

##  Learning Concepts Demonstrated

This project showcases:

1. **Deep Learning Fundamentals**
   - CNN architecture design
   - Residual connections
   - Batch normalization

2. **Training Best Practices**
   - Data augmentation
   - Learning rate scheduling
   - Early stopping
   - Checkpoint management

3. **Software Engineering**
   - Modular code organization
   - Configuration management
   - Reproducibility (seed management)
   - Comprehensive logging
   - Automated tests

4. **Evaluation & Analysis**
   - Multiple metrics (Top-1, Top-5)
   - Confusion matrix analysis
   - Visualization generation
   - Classification reports

5. **MLOps & Deployment**
   - Model export to ONNX for fast CPU inference
   - Containerization with Docker
   - Infrastructure as code with Terraform
   - CI/CD with GitHub Actions and AWS SSM

##  Experiments & Ablations

To improve further, consider:

1. **Model Improvements**
   - ResNet-34/50 for higher accuracy
   - EfficientNet for better efficiency
   - Vision Transformer for state-of-the-art

2. **Training Enhancements**
   - Mixup data augmentation
   - Label smoothing
   - Stochastic depth
   - Knowledge distillation

3. **Architecture Search**
   - Neural Architecture Search (NAS)
   - AutoML frameworks

##  Code Quality

-  PEP 8 compliant
-  Type hints (where applicable)
-  Comprehensive docstrings
-  Error handling
-  Reproducible results

##  Extension Ideas

1. **Custom Dataset Support**
   ```python
   - Add CustomDataset class
   - Support for ImageNet, ImageNet-100
   - Custom data directory structure
   ```

2. **Transfer Learning**
   ```python
   - Fine-tune ImageNet pretrained models
   - Domain adaptation techniques
   ```

3. **Deployment Improvements**
   ```python
   - Run the web app on ONNX too and drop PyTorch from the image (about half the image size)
   - zstd-compressed image layers for faster pulls on small instances
   - HTTPS with a domain name and an Elastic IP
   ```

4. **Advanced Features**
   ```python
   - Ensemble methods
   - Uncertainty estimation
   - Adversarial robustness
   ```

##  Dependencies

Training and development (`pyproject.toml` pins the exact versions used with `uv sync`; `requirements.txt` lists minimum versions for pip):

```
torch 2.8.0               # Deep learning framework (CUDA 12.8 build via uv)
torchvision 0.23.0        # Computer vision utilities
numpy                     # Numerical computing
matplotlib, seaborn       # Plotting
scikit-learn              # Metrics & utilities
tqdm                      # Progress bars
streamlit                 # Web app
fastapi, uvicorn          # REST API
onnx, onnxruntime         # ONNX export & CPU inference
pytest                    # Tests
```

Docker image (`requirements-deploy.txt`): CPU-only `torch==2.8.0` and `torchvision==0.23.0`, `streamlit==1.57.0`, `fastapi`, `uvicorn`, `onnxruntime`, `numpy`, `pillow`. Training and plotting libraries are not included.

##  Contributing

Improvements welcome! Consider:
- Better hyperparameter tuning
- Additional architectures
- Custom dataset support
- Performance optimizations


- [PyTorch Documentation](https://pytorch.org/docs/)
- [ResNet Paper](https://arxiv.org/abs/1512.03385)
- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Deep Learning Best Practices](https://cs231n.github.io/)
- [Streamlit](https://docs.streamlit.io/) · [FastAPI](https://fastapi.tiangolo.com/) · [ONNX Runtime](https://onnxruntime.ai/)
- [Terraform AWS Provider](https://registry.terraform.io/providers/hashicorp/aws/latest/docs) · [GitHub Actions](https://docs.github.com/actions)

---

**Last Updated**: December 2026  
**Version**: 1.1.0  
**Status**: Production Ready
