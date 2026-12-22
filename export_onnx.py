"""
Export a trained checkpoint to ONNX, verify it against PyTorch, and benchmark CPU latency.

Usage:
    python export_onnx.py                                  # models/best_model.pt -> models/best_model.onnx
    python export_onnx.py --checkpoint models/x.pt --output models/x.onnx
    python export_onnx.py --no-benchmark

The exported graph takes a normalized float32 batch `input` of shape (N, 3, 32, 32)
(dynamic N) and returns raw `logits` of shape (N, 10). Preprocessing (resize, crop,
normalize) stays in Python: see src/inference.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

from src.config import config
from src.inference import CIFAR_MEAN, CIFAR_STD, CLASS_NAMES, PREPROCESS, load_model

OPSET = 17


def export(model: torch.nn.Module, arch: str, output: Path) -> Path:
    """Export `model` (on CPU, eval mode) to `output` and embed metadata."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, config.INPUT_CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE)

    torch.onnx.export(
        model, dummy, str(output),
        input_names=['input'], output_names=['logits'],
        dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,  # TorchScript exporter: no onnxscript dependency
    )

    proto = onnx.load(str(output))
    onnx.checker.check_model(proto)
    meta = {
        'architecture': arch,
        'class_names': json.dumps(CLASS_NAMES),
        'mean': json.dumps(CIFAR_MEAN),
        'std': json.dumps(CIFAR_STD),
        'image_size': str(config.IMAGE_SIZE),
    }
    for key, value in meta.items():
        entry = proto.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(proto, str(output))
    return output


def verify(model: torch.nn.Module, onnx_path: Path, samples_dir: Path = None, atol: float = 1e-3):
    """Compare ONNX Runtime and PyTorch logits on random input and sample images.

    Returns (max_abs_diff, top1_agreement). Raises AssertionError on mismatch.
    """
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    batches = [torch.randn(8, config.INPUT_CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE)]
    if samples_dir and samples_dir.is_dir():
        files = sorted(p for p in samples_dir.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
        if files:
            batches.append(torch.stack([PREPROCESS(Image.open(f).convert('RGB')) for f in files]))

    max_diff, agree, total = 0.0, 0, 0
    for x in batches:
        with torch.inference_mode():
            ref = model(x).numpy()
        out = sess.run(['logits'], {'input': x.numpy()})[0]
        max_diff = max(max_diff, float(np.abs(ref - out).max()))
        agree += int((ref.argmax(1) == out.argmax(1)).sum())
        total += len(x)

    assert max_diff < atol, f'ONNX output differs from PyTorch: max |diff| = {max_diff:.2e}'
    assert agree == total, f'Top-1 disagreement on {total - agree}/{total} inputs'
    return max_diff, agree / total


def _time_ms(fn, runs: int) -> float:
    for _ in range(max(3, runs // 10)):  # warm-up
        fn()
    start = time.perf_counter()
    for _ in range(runs):
        fn()
    return (time.perf_counter() - start) * 1000 / runs


def benchmark(model: torch.nn.Module, onnx_path: Path, batch_sizes=(1, 64), runs: int = 50):
    """Mean CPU latency per batch (ms) for PyTorch eager vs ONNX Runtime."""
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    rows = []
    for bs in batch_sizes:
        x = torch.randn(bs, config.INPUT_CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE)
        x_np = x.numpy()
        with torch.inference_mode():
            t_torch = _time_ms(lambda: model(x), runs)
        t_ort = _time_ms(lambda: sess.run(['logits'], {'input': x_np}), runs)
        rows.append((bs, t_torch, t_ort))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, default=config.MODEL_DIR / 'best_model.pt')
    parser.add_argument('--output', type=Path, default=None, help='default: checkpoint path with .onnx')
    parser.add_argument('--samples', type=Path, default=config.PROJECT_ROOT / 'dataset_samples')
    parser.add_argument('--no-benchmark', action='store_true')
    args = parser.parse_args()
    output = args.output or args.checkpoint.with_suffix('.onnx')

    model, arch = load_model(args.checkpoint, torch.device('cpu'))
    print(f'Loaded {arch} from {args.checkpoint}')

    export(model, arch, output)
    size_mb = output.stat().st_size / 1024 / 1024
    print(f'Exported -> {output} ({size_mb:.1f} MB, opset {OPSET})')

    max_diff, agreement = verify(model, output, args.samples)
    print(f'Verified: max |logit diff| = {max_diff:.2e}, top-1 agreement = {agreement:.0%}')

    if not args.no_benchmark:
        print(f'\nCPU latency per batch (torch threads = {torch.get_num_threads()}):')
        print(f'{"batch":>6} {"PyTorch ms":>11} {"ONNX RT ms":>11} {"speedup":>8}')
        for bs, t_torch, t_ort in benchmark(model, output):
            print(f'{bs:>6} {t_torch:>11.2f} {t_ort:>11.2f} {t_torch / t_ort:>7.2f}x')


if __name__ == '__main__':
    main()
