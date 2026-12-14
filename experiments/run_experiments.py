"""
Experiments for the thesis (Chapter 2.5.6 and Chapter 3.5-3.6).

  python experiments/run_experiments.py speed
      Table 2.10: seconds per epoch, throughput and peak GPU memory of ResNet-18
      (batch 256) as the speed-ups are added one at a time.

  python experiments/run_experiments.py train --epochs 30 [--only r18_base,cutout]
      Table 3.5 / 3.6: short training runs that change one factor at a time.
      Every run uses seed 42 and the same epoch budget; the LR schedule is
      stretched over that budget (cosine T_max = epochs, step size = epochs / 4).

Each experiment runs in its own subprocess, so torch.compile caches, cuDNN state and
GPU memory never leak from one run into the next. Results go to
results/experiments/<name>.json and logs to results/experiments/logs/<name>.log.
Finished experiments are skipped, so the command can be re-run after an interruption.
Nothing in models/ is touched.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "experiments"
LOGS = OUT / "logs"

# ----------------------------------------------------------------------------- specs
SPEED_CONFIGS = {
    "a_cpu_fp32": dict(loader="cpu", amp=False, channels_last=False, compile=False,
                       label="(a) DataLoader CPU + FP32"),
    "b_cpu_amp": dict(loader="cpu", amp=True, channels_last=False, compile=False,
                      label="(b) (a) + AMP"),
    "c_cpu_amp_cl": dict(loader="cpu", amp=True, channels_last=True, compile=False,
                         label="(c) (b) + channels_last"),
    "d_gpu_amp_cl": dict(loader="gpu", amp=True, channels_last=True, compile=False,
                         label="(d) (c) + data and augmentation on GPU"),
    "e_gpu_amp_cl_compile": dict(loader="gpu", amp=True, channels_last=True, compile=True,
                                 label="(e) (d) + torch.compile"),
    # extra rows: isolate channels_last (eager NHWC turned out ~5x slower on this GPU)
    "f_gpu_amp_nchw": dict(loader="gpu", amp=True, channels_last=False, compile=False,
                           label="(f) GPU data + AMP, NCHW (no channels_last)"),
    "g_gpu_amp_nchw_compile": dict(loader="gpu", amp=True, channels_last=False, compile=True,
                                   label="(g) (f) + torch.compile"),
}

TRAIN_CONFIGS = {
    "r18_base": dict(model="resnet18"),
    "simplecnn": dict(model="simplecnn"),
    "no_aug": dict(model="resnet18", AUGMENTATION_ENABLED=False),
    "cutout": dict(model="resnet18", CUTOUT_ENABLED=True, CUTOUT_SIZE=16),
    "step_lr": dict(model="resnet18", SCHEDULER_TYPE="step", STEP_SIZE="epochs/4"),
    "resnet34": dict(model="resnet34"),
    # eager runs use NCHW: eager channels_last is ~5x slower here (speed rows c, d vs b, f)
    "amp_nocompile": dict(model="resnet18", COMPILE_MODEL=False, CHANNELS_LAST=False),
    "fp32_nocompile": dict(model="resnet18", COMPILE_MODEL=False, USE_AMP=False, CHANNELS_LAST=False),
    # Table 3.4: baseline trained with the same 200-epoch budget as the main ResNet-18 run
    "simplecnn_200": dict(model="simplecnn", epochs=200),
}

CPU_WORKERS = 2  # 8 GB RAM laptop: each Windows worker re-imports torch (~1.6 GB commit)


# ----------------------------------------------------------------------------- helpers
def build_model(name):
    from src.model import resnet18, resnet34, SimpleCNN
    return {"resnet18": resnet18, "resnet34": resnet34, "simplecnn": SimpleCNN}[name](num_classes=10)


def gpu_info():
    import torch
    return dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__)


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"{name}.json.tmp"
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(OUT / f"{name}.json")


def cpu_train_loader(batch_size):
    import torch
    from torchvision import datasets, transforms
    from src.config import config
    from src.dataset import CIFAR_MEAN, CIFAR_STD
    tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    ds = datasets.CIFAR10(root=str(config.DATA_DIR), train=True, download=False, transform=tf)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=CPU_WORKERS, pin_memory=True,
        drop_last=True, persistent_workers=CPU_WORKERS > 0,
        prefetch_factor=4 if CPU_WORKERS > 0 else None)


# ----------------------------------------------------------------------------- children
def child_speed(name, n_measure):
    import torch
    import torch.nn as nn
    from src.config import config
    from src.dataset import get_gpu_data_loaders
    from src.utils import set_seed

    spec = SPEED_CONFIGS[name]
    set_seed(config.SEED)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_model("resnet18").to(dev)
    if spec["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=config.LEARNING_RATE, momentum=config.MOMENTUM,
                          weight_decay=config.WEIGHT_DECAY, nesterov=True)
    if spec["compile"]:
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", config.COMPILE_CACHE_DIR)
        os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(config.COMPILE_CACHE_DIR, "triton"))
        model = torch.compile(model)
    scaler = torch.amp.GradScaler("cuda", enabled=spec["amp"])
    crit = nn.CrossEntropyLoss()
    if spec["loader"] == "gpu":
        loader = get_gpu_data_loaders(config.BATCH_SIZE, dev)[0]
    else:
        loader = cpu_train_loader(config.BATCH_SIZE)

    def one_epoch():
        model.train()
        n = 0
        for x, y in loader:
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            x = x.contiguous(memory_format=torch.channels_last if spec["channels_last"]
                             else torch.contiguous_format)
            with torch.autocast("cuda", enabled=spec["amp"]):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()
            n += y.numel()
        return n

    torch.cuda.synchronize(); t0 = time.perf_counter()
    one_epoch()  # warm-up: worker start-up, cuDNN autotune, torch.compile
    torch.cuda.synchronize(); warm = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()
    times, n = [], 0
    for _ in range(n_measure):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        n = one_epoch()
        torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
    mean = sum(times) / len(times)
    save(f"speed_{name}", dict(
        name=name, label=spec["label"], spec=spec, warmup_epoch_s=warm, epoch_times_s=times,
        epoch_s=mean, images_per_epoch=n, throughput_img_s=n / mean,
        peak_mem_gb=torch.cuda.max_memory_allocated() / 1024**3, cpu_workers=CPU_WORKERS,
        batch_size=config.BATCH_SIZE, **gpu_info()))


def child_train(name, epochs):
    import torch
    from src.config import config
    from src.dataset import get_data_loaders
    from src.trainer import Trainer
    from src.utils import set_seed, count_parameters

    spec = dict(TRAIN_CONFIGS[name])
    model_name = spec.pop("model")
    epochs = spec.pop("epochs", epochs)  # a spec may fix its own epoch budget
    if spec.get("STEP_SIZE") == "epochs/4":
        spec["STEP_SIZE"] = max(1, epochs // 4)  # 50 of 200 epochs in the original config
    for k, v in spec.items():
        setattr(config, k, v)
    config.NUM_EPOCHS = epochs
    config.EARLY_STOPPING_PATIENCE = 10**9  # fixed budget: every run trains all epochs
    config.MODEL_DIR = OUT / "checkpoints" / name  # never overwrite models/
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(config.SEED)
    dev = torch.device("cuda")
    train_loader, val_loader, _ = get_data_loaders(batch_size=config.BATCH_SIZE)
    model = build_model(model_name)
    params = count_parameters(model)
    trainer = Trainer(model, dev)
    torch.cuda.reset_peak_memory_stats()

    times, t_start = [], time.perf_counter()
    for ep in range(1, epochs + 1):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        trainer.train_epoch(train_loader, ep)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
        trainer.validate(val_loader, ep)
        trainer.scheduler.step()
        va = trainer.val_accuracies
        save(name, dict(
            name=name, model=model_name, overrides=spec, epochs=epochs, done_epochs=ep,
            complete=ep == epochs, params=params, use_amp=trainer.use_amp,
            compiled=hasattr(trainer.model, "_orig_mod"),
            channels_last=trainer.channels_last, final_test_acc=va[-1], best_test_acc=max(va), best_epoch=va.index(max(va)) + 1,
            final_train_acc=trainer.train_accuracies[-1], final_train_loss=trainer.train_losses[-1],
            final_test_loss=trainer.val_losses[-1],
            first_epoch_s=times[0],
            epoch_s=(sum(times[1:]) / len(times[1:])) if len(times) > 1 else times[0],
            wall_s=time.perf_counter() - t_start,
            peak_mem_gb=torch.cuda.max_memory_allocated() / 1024**3,
            history=dict(train_acc=trainer.train_accuracies, test_acc=va,
                         train_loss=trainer.train_losses, test_loss=trainer.val_losses),
            **gpu_info()))


# ----------------------------------------------------------------------------- driver
def run_child(args, name):
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{name}.log"
    print(f"[{time.strftime('%H:%M:%S')}] start {name}  (log: {log.relative_to(ROOT)})", flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.call([sys.executable, "-u", __file__] + args, stdout=f, stderr=subprocess.STDOUT,
                             cwd=str(ROOT), env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    print(f"[{time.strftime('%H:%M:%S')}] end   {name}  rc={rc}  {time.time() - t0:.0f}s", flush=True)
    return rc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["speed", "train", "_speed", "_train"])
    p.add_argument("--name")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--measure", type=int, default=3)
    p.add_argument("--only", default="")
    a = p.parse_args()

    if a.mode == "_speed":
        return child_speed(a.name, a.measure)
    if a.mode == "_train":
        return child_train(a.name, a.epochs)

    table = SPEED_CONFIGS if a.mode == "speed" else TRAIN_CONFIGS
    names = [n for n in (a.only.split(",") if a.only else table) if n]
    for n in names:
        result = OUT / (f"speed_{n}.json" if a.mode == "speed" else f"{n}.json")
        if result.exists() and (a.mode == "speed" or json.loads(result.read_text(encoding="utf-8")).get("complete")):
            print(f"skip {n} (done)")
            continue
        if a.mode == "speed":
            run_child(["_speed", "--name", n, "--measure", str(a.measure)], f"speed_{n}")
        else:
            run_child(["_train", "--name", n, "--epochs", str(a.epochs)], n)


if __name__ == "__main__":
    main()
