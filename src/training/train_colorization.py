"""Train, resume and run the colorization U-Net (Milestone 2, Task 2.1).

    python -m src.training.train_colorization --config configs/colorization.yaml
    python -m src.training.train_colorization --config configs/colorization.yaml --resume
    python -m src.training.train_colorization --colorize bird.jpg --checkpoint best_model.pth --output out.png

Training recipe (see configs/colorization.yaml):

- Loss: L1 between predicted and true a/b (both scaled to [-1, 1]).
- Optimiser: AdamW with two parameter groups. The decoder learns at
  ``learning_rate``. The encoder starts frozen (lr 0, no gradients, BatchNorm
  fixed); from epoch ``unfreeze_epoch`` it trains at
  ``learning_rate * encoder_lr_factor`` (e.g. 10x smaller) so the Milestone 1
  features are adjusted gently instead of overwritten. ``unfreeze_epoch: null``
  keeps it frozen (experiment 1); a number gives experiment 2.
- Cosine learning-rate decay, mixed precision on GPU, gradient clipping.
- Validation every epoch: L1 on a/b, plus PSNR and MAE on the rebuilt RGB
  images (the metrics from ``src.metrics_colorization``). The best epoch by
  validation PSNR is saved as ``best_model.pth``.
- ``last.pth`` is written every epoch (model, optimiser, scaler, scheduler,
  history, MLflow run id), so ``--resume`` continues after a Colab disconnect
  in the same MLflow run. Point ``checkpoint.dir`` at Google Drive on Colab.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.data.colorization import ColorizationDataset, lab_to_rgb, lightness_from_input
from src.metrics_colorization import mae as mae_metric
from src.metrics_colorization import psnr as psnr_metric
from src.models.colorization import ColorizationUNet, build_colorization_model

DEFAULT_CONFIG = {
    "seed": 42,
    "device": "auto",
    "data": {"image_size": 224, "batch_size": 32, "num_workers": 2,
             "split_manifest": "outputs/splits/cub_train_val_v2_seed42.json",
             "crop_scale": [0.6, 1.0], "max_train_samples": None, "max_val_samples": None},
    "encoder": {"name": "p5_efficientnet_b0", "checkpoint": None, "imagenet": False},
    "model": {"decoder_channels": [256, 128, 64, 32], "head_channels": 32},
    "training": {"epochs": 25, "learning_rate": 0.001, "weight_decay": 0.0001,
                 "unfreeze_epoch": None, "encoder_lr_factor": 0.1, "mixed_precision": True,
                 "grad_clip": 1.0, "warmup_epochs": 1, "patience": 6},
    "checkpoint": {"dir": "outputs/checkpoints/colorization", "run_name": "unet_frozen"},
    "mlflow": {"enabled": True, "experiment_name": "CUB_M2_Colorization",
               "tracking_uri": "sqlite:///outputs/mlflow.db"},
}


# --------------------------------------------------------------------------
# Config and setup
# --------------------------------------------------------------------------
def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in (override or {}).items():
        merged[key] = _merge(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return merged


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    config = DEFAULT_CONFIG
    if path is not None:
        config = _merge(config, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return _merge(config, overrides or {})


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(config: dict, train_dataset=None, val_dataset=None) -> tuple[DataLoader, DataLoader]:
    data = config["data"]
    common = {"image_size": data["image_size"], "manifest_path": data["split_manifest"]}
    if train_dataset is None:
        train_dataset = ColorizationDataset("train", crop_scale=tuple(data["crop_scale"]),
                                            max_samples=data.get("max_train_samples"), **common)
    if val_dataset is None:
        val_dataset = ColorizationDataset("val", max_samples=data.get("max_val_samples"), **common)
    pin = torch.cuda.is_available()
    workers = int(data.get("num_workers", 0))
    train = DataLoader(train_dataset, batch_size=data["batch_size"], shuffle=True, num_workers=workers,
                       pin_memory=pin, drop_last=len(train_dataset) > data["batch_size"],
                       persistent_workers=workers > 0)
    val = DataLoader(val_dataset, batch_size=data["batch_size"], shuffle=False, num_workers=workers,
                     pin_memory=pin, persistent_workers=workers > 0)
    return train, val


def model_from_config(config: dict) -> ColorizationUNet:
    enc, mdl = config["encoder"], config["model"]
    return build_colorization_model(enc["name"], enc.get("checkpoint"),
                                    decoder_channels=mdl.get("decoder_channels"),
                                    head_channels=mdl.get("head_channels", 32), freeze_encoder=True,
                                    imagenet=enc.get("imagenet", False),
                                    encoder_model_config=enc.get("model_config"))


def build_optimizer(model: ColorizationUNet, training: dict) -> torch.optim.Optimizer:
    """Group 0: decoder. Group 1: encoder (lr 0 until it is unfrozen)."""
    return torch.optim.AdamW([
        {"params": model.decoder_parameters(), "lr": training["learning_rate"], "name": "decoder"},
        {"params": list(model.encoder_parameters()), "lr": 0.0, "name": "encoder"},
    ], lr=training["learning_rate"], weight_decay=training["weight_decay"])


def lr_scale(epoch: int, training: dict) -> float:
    """Linear warm-up, then cosine decay to 5% (epoch is 0-based)."""
    warmup, total = int(training.get("warmup_epochs", 0)), int(training["epochs"])
    if epoch < warmup:
        return (epoch + 1) / (warmup + 1)
    progress = (epoch - warmup) / max(1, total - warmup)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))


def apply_schedule(model: ColorizationUNet, optimizer, epoch: int, training: dict) -> bool:
    """Set this epoch's learning rates and (un)freeze the encoder. Returns encoder_trainable."""
    unfreeze = training.get("unfreeze_epoch")
    trainable = unfreeze is not None and epoch + 1 >= int(unfreeze)  # unfreeze_epoch is 1-based
    model.encoder.freeze(not trainable)
    scale, base = lr_scale(epoch, training), training["learning_rate"]
    for group in optimizer.param_groups:
        if group.get("name") == "encoder":
            group["lr"] = base * training["encoder_lr_factor"] * scale if trainable else 0.0
        else:
            group["lr"] = base * scale
    return trainable


# --------------------------------------------------------------------------
# One epoch
# --------------------------------------------------------------------------
def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def train_one_epoch(model, loader, optimizer, scaler, device, training: dict) -> float:
    model.train()
    total, count = 0.0, 0
    for L3, ab in loader:
        L3, ab = L3.to(device, non_blocking=True), ab.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, training["mixed_precision"]):
            pred = model(L3)
        loss = F.l1_loss(pred.float(), ab)
        scaler.scale(loss).backward()
        if training.get("grad_clip"):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                           training["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(L3)
        count += len(L3)
    return total / max(count, 1)


@torch.no_grad()
def evaluate(model, loader, device, mixed_precision: bool = True) -> dict[str, float]:
    """Validation loss (L1 on a/b) and PSNR / MAE on rebuilt RGB images, averaged per image."""
    model.eval()
    l1_sum, psnr_values, mae_values = 0.0, [], []
    for L3, ab in loader:
        L3, ab = L3.to(device), ab.to(device)
        with _autocast(device, mixed_precision):
            pred = model(L3)
        pred = pred.float()
        l1_sum += F.l1_loss(pred, ab, reduction="none").flatten(1).mean(1).sum().item()
        L = lightness_from_input(L3)
        pred_rgb, true_rgb = lab_to_rgb(L, pred), lab_to_rgb(L, ab)
        psnr_values.append(psnr_metric(pred_rgb, true_rgb, reduction="none"))
        mae_values.append(mae_metric(pred_rgb, true_rgb, reduction="none"))
    n = sum(len(v) for v in psnr_values)
    return {"val_l1": l1_sum / max(n, 1), "val_psnr": float(torch.cat(psnr_values).mean()),
            "val_mae": float(torch.cat(mae_values).mean())}


# --------------------------------------------------------------------------
# Checkpoints and tracking
# --------------------------------------------------------------------------
def _atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def _metadata(config: dict, model: ColorizationUNet) -> dict:
    return {"task": "colorization", "encoder_name": config["encoder"]["name"],
            "encoder_model_config": model.encoder.config.get("model_config"),
            "encoder_checkpoint": str(config["encoder"].get("checkpoint")),
            "decoder_channels": model.decoder_channels, "head_channels": config["model"]["head_channels"],
            "image_size": config["data"]["image_size"], "config": config}


class _Tracker:
    """Thin MLflow wrapper that does nothing when MLflow is disabled."""

    def __init__(self, config: dict, run_id: str | None):
        self.enabled = bool(config["mlflow"].get("enabled", True))
        self.run_id = run_id
        if not self.enabled:
            return
        import mlflow

        self.mlflow = mlflow
        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["mlflow"]["experiment_name"])
        run = mlflow.start_run(run_id=run_id, run_name=None if run_id else config["checkpoint"]["run_name"])
        self.run_id = run.info.run_id
        if run_id is None:
            flat = {}
            for section in ("data", "encoder", "model", "training"):
                for key, value in config[section].items():
                    flat[f"{section}.{key}"] = str(value)
            mlflow.log_params(flat)

    def log(self, metrics: dict, step: int) -> None:
        if self.enabled:
            self.mlflow.log_metrics(metrics, step=step)

    def artifact(self, path: Path) -> None:
        if self.enabled and path.is_file():
            self.mlflow.log_artifact(str(path))

    def close(self) -> None:
        if self.enabled:
            self.mlflow.end_run()


def _save_curves(history: list[dict], run_dir: Path) -> None:
    if not history:
        return
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(epochs, [r["train_l1"] for r in history], label="train L1 (a/b)")
    axes[0].plot(epochs, [r["val_l1"] for r in history], label="val L1 (a/b)")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("L1"); axes[0].legend()
    axes[1].plot(epochs, [r["val_psnr"] for r in history], color="tab:green")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val PSNR (dB)")
    for row in history:
        if row.get("encoder_trainable") and (row["epoch"] == 1 or not history[row["epoch"] - 2]["encoder_trainable"]):
            for ax in axes:
                ax.axvline(row["epoch"], color="grey", linestyle="--", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------
# Training entry point
# --------------------------------------------------------------------------
def train_colorization(config: dict, resume: bool = False, train_dataset=None, val_dataset=None) -> dict:
    """Train the U-Net; returns the summary written to ``summary.json``."""
    set_seed(int(config["seed"]))
    device = select_device(config.get("device", "auto"))
    training = config["training"]
    run_dir = Path(config["checkpoint"]["dir"]) / config["checkpoint"]["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = run_dir / "last.pth", run_dir / "best_model.pth"

    model = model_from_config(config).to(device)
    optimizer = build_optimizer(model, training)
    scaler = torch.amp.GradScaler(device.type, enabled=training["mixed_precision"] and device.type == "cuda")
    train_loader, val_loader = build_loaders(config, train_dataset, val_dataset)

    start_epoch, history, best, run_id, stale = 0, [], {"val_psnr": -math.inf, "epoch": 0}, None, 0
    if resume and last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch, history, best = state["epoch"], state["history"], state["best"]
        run_id, stale = state.get("mlflow_run_id"), state.get("stale_epochs", 0)
        torch.set_rng_state(state["rng_cpu"])
        print(f"Resumed from {last_path} after epoch {start_epoch}.")
    elif resume:
        print(f"No {last_path} yet; starting from epoch 1.")

    tracker = _Tracker(config, run_id)
    print(f"Device {device}; parameters {model.count_parameters()}; "
          f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} val images.")
    try:
        for epoch in range(start_epoch, int(training["epochs"])):
            started = time.time()
            trainable = apply_schedule(model, optimizer, epoch, training)
            train_l1 = train_one_epoch(model, train_loader, optimizer, scaler, device, training)
            scores = evaluate(model, val_loader, device, training["mixed_precision"])
            row = {"epoch": epoch + 1, "train_l1": train_l1, **scores,
                   "lr_decoder": optimizer.param_groups[0]["lr"], "lr_encoder": optimizer.param_groups[1]["lr"],
                   "encoder_trainable": int(trainable), "seconds": round(time.time() - started, 1)}
            history.append(row)
            tracker.log({k: float(v) for k, v in row.items() if k != "epoch"}, step=epoch + 1)
            improved = scores["val_psnr"] > best["val_psnr"]
            if improved:
                best, stale = {"val_psnr": scores["val_psnr"], "val_mae": scores["val_mae"],
                               "val_l1": scores["val_l1"], "epoch": epoch + 1}, 0
                _atomic_save({"model_state_dict": model.state_dict(), "epoch": epoch + 1, "scores": scores,
                              "metadata": _metadata(config, model)}, best_path)
            else:
                stale += 1
            _atomic_save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                          "scaler_state_dict": scaler.state_dict(), "epoch": epoch + 1, "history": history,
                          "best": best, "stale_epochs": stale, "mlflow_run_id": tracker.run_id,
                          "rng_cpu": torch.get_rng_state(), "metadata": _metadata(config, model)}, last_path)
            _save_curves(history, run_dir)
            print(f"epoch {epoch + 1:3d} | train L1 {train_l1:.4f} | val L1 {scores['val_l1']:.4f} | "
                  f"PSNR {scores['val_psnr']:.2f} dB | MAE {scores['val_mae']:.4f} | "
                  f"encoder {'trainable' if trainable else 'frozen'} | {row['seconds']}s"
                  f"{' *best*' if improved else ''}")
            patience = training.get("patience")
            unfreeze = training.get("unfreeze_epoch")
            waiting_for_unfreeze = unfreeze is not None and epoch + 1 < int(unfreeze)
            if patience and stale >= int(patience) and not waiting_for_unfreeze:
                print(f"Early stop: no PSNR gain for {stale} epochs.")
                break
        summary = {"run_dir": str(run_dir), "best": best, "epochs_run": len(history),
                   "best_checkpoint": str(best_path), "mlflow_run_id": tracker.run_id}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for path in (run_dir / "curves.png", run_dir / "history.csv", run_dir / "summary.json"):
            tracker.artifact(path)
        return summary
    finally:
        tracker.close()


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
def load_colorization_model(checkpoint: str | Path, device: str | torch.device = "cpu") -> ColorizationUNet:
    """Rebuild the trained U-Net from ``best_model.pth`` alone (no encoder checkpoint needed)."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    meta = payload["metadata"]
    from src.models.colorization import ColorizationUNet as UNet
    from src.models.encoder_adapter import build_encoder

    encoder = build_encoder(meta["encoder_name"], None, model_config=meta.get("encoder_model_config"),
                            freeze=True)
    model = UNet(encoder, decoder_channels=meta["decoder_channels"], head_channels=meta["head_channels"])
    model.load_state_dict(payload["model_state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def colorize_image(image_path: str | Path, checkpoint: str | Path, output_path: str | Path | None = None,
                   device: str = "auto", model: ColorizationUNet | None = None):
    """Colorize one photo (colour or grey) at its original resolution.

    The model predicts a/b at 224x224; they are upsampled to the photo's size
    and joined with the photo's own full-resolution L, so the output is as
    sharp as the input. Returns the RGB result as an (H, W, 3) uint8 array and
    saves it when ``output_path`` is given.
    """
    from PIL import Image

    from src.data.colorization import make_pair, split_lab

    target = select_device(device)
    model = model or load_colorization_model(checkpoint, target)
    model.to(target).eval()
    size = 224
    with Image.open(image_path) as image:
        rgb_full = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
    rgb_small = F.interpolate(rgb_full.unsqueeze(0), size=(size, size), mode="bilinear",
                              align_corners=False, antialias=True)[0].clamp(0, 1)
    L3, _ = make_pair(rgb_small)
    ab_small = model(L3.unsqueeze(0).to(target)).float().cpu()
    ab_full = F.interpolate(ab_small, size=rgb_full.shape[-2:], mode="bilinear", align_corners=False)
    L_full, _ = split_lab(rgb_full.unsqueeze(0))
    result = lab_to_rgb(L_full, ab_full)[0]
    array = (result.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(output_path)
    return array


def main() -> None:
    parser = argparse.ArgumentParser(description="Colorization U-Net: train, resume or colorize.")
    parser.add_argument("--config", type=Path, default=Path("configs/colorization.yaml"))
    parser.add_argument("--resume", action="store_true", help="Continue from last.pth in the run folder.")
    parser.add_argument("--encoder-checkpoint", help="Override encoder.checkpoint (Milestone 1 best_model.pth).")
    parser.add_argument("--checkpoint-dir", help="Override checkpoint.dir (e.g. a Google Drive folder).")
    parser.add_argument("--run-name", help="Override checkpoint.run_name.")
    parser.add_argument("--unfreeze-epoch", type=int, help="Override training.unfreeze_epoch.")
    parser.add_argument("--epochs", type=int, help="Override training.epochs.")
    parser.add_argument("--max-train-samples", type=int, help="Smoke runs only.")
    parser.add_argument("--max-val-samples", type=int, help="Smoke runs only.")
    parser.add_argument("--tracking-uri", help="Override mlflow.tracking_uri (e.g. a database on Drive).")
    parser.add_argument("--colorize", type=Path, help="Colorize this image instead of training.")
    parser.add_argument("--checkpoint", type=Path, help="Trained best_model.pth for --colorize.")
    parser.add_argument("--output", type=Path, default=Path("outputs/colorization/colorized.png"))
    args = parser.parse_args()

    if args.colorize:
        if not args.checkpoint:
            parser.error("--colorize needs --checkpoint")
        colorize_image(args.colorize, args.checkpoint, args.output)
        print(f"Saved {args.output}")
        return

    overrides: dict = {"encoder": {}, "checkpoint": {}, "training": {}, "data": {}, "mlflow": {}}
    if args.encoder_checkpoint: overrides["encoder"]["checkpoint"] = args.encoder_checkpoint
    if args.checkpoint_dir: overrides["checkpoint"]["dir"] = args.checkpoint_dir
    if args.run_name: overrides["checkpoint"]["run_name"] = args.run_name
    if args.unfreeze_epoch is not None: overrides["training"]["unfreeze_epoch"] = args.unfreeze_epoch
    if args.epochs is not None: overrides["training"]["epochs"] = args.epochs
    if args.max_train_samples: overrides["data"]["max_train_samples"] = args.max_train_samples
    if args.max_val_samples: overrides["data"]["max_val_samples"] = args.max_val_samples
    if args.tracking_uri: overrides["mlflow"]["tracking_uri"] = args.tracking_uri
    config = load_config(args.config, overrides)
    if not config["encoder"].get("checkpoint") and not config["encoder"].get("imagenet"):
        parser.error("Set encoder.checkpoint (or --encoder-checkpoint) to the P5 best_model.pth; "
                     "training on a random encoder is not what Milestone 2 asks for.")
    print(json.dumps(train_colorization(config, resume=args.resume), indent=2))


if __name__ == "__main__":
    main()
