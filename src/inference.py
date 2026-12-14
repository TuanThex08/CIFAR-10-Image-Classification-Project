"""
Shared inference helpers: load a trained checkpoint and classify PIL images.

Used by the REST API (api/main.py). Preprocessing matches training:
resize short side to 32, center-crop 32x32, normalize with CIFAR-10 stats.
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.config import config
from src.model import SimpleCNN, resnet18

# Order must match the CIFAR-10 label indices used in training.
CLASS_NAMES = ('plane', 'car', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')
CLASS_NAMES_VI = ('Máy bay', 'Ô tô', 'Chim', 'Mèo', 'Hươu',
                  'Chó', 'Ếch', 'Ngựa', 'Tàu thủy', 'Xe tải')
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)

# A checkpoint may come from either architecture; ResNet-18 is tried first.
ARCHITECTURES = (('ResNet-18', resnet18), ('SimpleCNN', SimpleCNN))

PREPROCESS = transforms.Compose([
    transforms.Resize(config.IMAGE_SIZE),
    transforms.CenterCrop(config.IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
])


class OnnxClassifier:
    """ONNX Runtime model with the same call interface as the torch model:
    takes a normalized (N, 3, 32, 32) tensor, returns logits as a tensor.
    Built by export_onnx.py; runs on CPU, so torch/CUDA is only needed for preprocessing."""

    def __init__(self, path: Path):
        import onnxruntime as ort  # lazy: only needed for .onnx models

        self.session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map
        self.architecture = meta.get('architecture', 'unknown')

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.session.run(None, {self.input_name: x.detach().cpu().numpy()})[0]
        return torch.from_numpy(logits)


def load_model(path: Path, device: torch.device):
    """Load a model, detecting its format and architecture.

    `.onnx` files load into ONNX Runtime (CPU; `device` should be cpu).
    Anything else is treated as a torch state_dict checkpoint.

    Returns (model, arch_name). Raises FileNotFoundError if the file is missing
    and ValueError if it matches no known architecture.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Model file not found: {path}')

    if path.suffix.lower() == '.onnx':
        model = OnnxClassifier(path)
        return model, f'{model.architecture} (ONNX)'

    state_dict = torch.load(path, map_location='cpu', weights_only=True)
    errors = []
    for name, build in ARCHITECTURES:
        model = build(num_classes=config.NUM_CLASSES)
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as e:
            errors.append(f'{name}: {str(e).splitlines()[0]}')
            continue
        model.to(device).eval()
        return model, name

    raise ValueError(f'{path.name} matches no known architecture: ' + '; '.join(errors))


def predict(model, device: torch.device, image: Image.Image, top_k: int = 3):
    """Classify one image. Returns [(class_index, probability)] sorted, top_k long."""
    x = PREPROCESS(image.convert('RGB')).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = F.softmax(model(x), dim=1)[0].cpu()
    values, indices = probs.topk(min(top_k, len(probs)))
    return [(int(i), float(p)) for i, p in zip(indices, values)]
