"""P4 scratch residual CNN trained with Mixup/CutMix (Milestone 2 improvement).

A fresh, from-scratch run of the Milestone-1 grid winner (residual CNN, depth 5,
width 32) with batch-level Mixup/CutMix, label smoothing and a warmup + cosine
learning-rate schedule. It is a NEW module so that the reviewed files guarded by
``src/training/p4_continue.py`` (``p4_experiments.py``, ``p4_variants.py``) keep
their hashes.

Data protocol is unchanged: official CUB *train* only, the duplicate-safe
``stratified_group`` v2 manifest (4,794 train / 1,200 validation), checkpoint
selection by validation macro-F1. The official test split is never loaded here.

Run from the repository root:

    python -m src.training.p4_mixup --config configs/p4_mixup_260.yaml \
        --output-root outputs/p4_scoped --run-id p4_residual_mix260

Resume after a disconnect with the same command plus ``--resume``.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from src.dataset import get_dataloaders
from src.training.p4_experiments import (
    _digest, _export_history, _export_plots, _key, _restore_rng, _rng_state,
    _save_checkpoint, _set_seed, _write_json, build_p4_model, load_config,
)
from src.training.trainer import Trainer


def mix_settings(config: dict) -> dict:
    cfg = dict(config.get("mix") or {})
    settings = {
        "mixup_alpha": float(cfg.get("mixup_alpha", 0.8)),
        "cutmix_alpha": float(cfg.get("cutmix_alpha", 1.0)),
        "prob": float(cfg.get("prob", 0.8)),          # chance a batch is mixed at all
        "switch_prob": float(cfg.get("switch_prob", 0.5)),  # CutMix share of mixed batches
        "label_smoothing": float(cfg.get("label_smoothing", 0.1)),
    }
    if not 0 <= settings["prob"] <= 1 or not 0 <= settings["switch_prob"] <= 1:
        raise ValueError("mix.prob and mix.switch_prob must be in [0, 1]")
    if settings["mixup_alpha"] <= 0 and settings["cutmix_alpha"] <= 0 and settings["prob"] > 0:
        raise ValueError("Enable at least one of mixup_alpha / cutmix_alpha")
    if not 0 <= settings["label_smoothing"] < 1:
        raise ValueError("mix.label_smoothing must be in [0, 1)")
    return settings


def mix_batch(images: torch.Tensor, labels: torch.Tensor, settings: dict,
              rng: np.random.Generator | None = None):
    """Return (mixed_images, labels_a, labels_b, lam, kind).

    The loss is ``lam * CE(y_a) + (1 - lam) * CE(y_b)``. ``kind`` is
    ``"none"``, ``"mixup"`` or ``"cutmix"``. Uses NumPy's global RNG by default,
    which the checkpoint already saves and restores.
    """
    draw = rng.random if rng is not None else np.random.random
    beta = rng.beta if rng is not None else np.random.beta
    if images.size(0) < 2 or draw() >= settings["prob"]:
        return images, labels, labels, 1.0, "none"
    use_cutmix = settings["cutmix_alpha"] > 0 and (
        settings["mixup_alpha"] <= 0 or draw() < settings["switch_prob"])
    perm = torch.randperm(images.size(0), device=images.device)
    labels_b = labels[perm]
    if not use_cutmix:
        lam = float(beta(settings["mixup_alpha"], settings["mixup_alpha"]))
        return lam * images + (1 - lam) * images[perm], labels, labels_b, lam, "mixup"
    lam = float(beta(settings["cutmix_alpha"], settings["cutmix_alpha"]))
    height, width = images.shape[-2:]
    cut = math.sqrt(1.0 - lam)
    cut_h, cut_w = int(height * cut), int(width * cut)
    cy, cx = int(draw() * height), int(draw() * width)
    y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, height)
    x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, width)
    mixed = images.clone()
    mixed[..., y1:y2, x1:x2] = images[perm][..., y1:y2, x1:x2]
    lam = 1.0 - ((y2 - y1) * (x2 - x1) / float(height * width))  # exact pasted area
    return mixed, labels, labels_b, lam, "cutmix"


def warmup_cosine(total_epochs: int, warmup_epochs: int, min_lr_ratio: float):
    """Per-epoch LR multiplier: linear warmup, then cosine decay to min_lr_ratio."""
    if total_epochs < 1 or not 0 <= warmup_epochs < total_epochs:
        raise ValueError("Need 0 <= warmup_epochs < epochs")

    def factor(epoch_index: int) -> float:  # 0-based count of scheduler.step() calls
        if epoch_index < warmup_epochs:
            return (epoch_index + 1) / warmup_epochs
        progress = (epoch_index - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        progress = min(progress, 1.0)
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return factor


def train_one_epoch_mixed(trainer: Trainer, loader, criterion: nn.Module, settings: dict) -> dict:
    """Same loop as Trainer.train_one_epoch, plus Mixup/CutMix.

    ``train_accuracy`` is measured against the dominant label of each mixed
    sample, so it is NOT comparable with the 40/120-epoch runs' training accuracy.
    """
    trainer.model.train()
    total_loss, correct, total = 0.0, 0.0, 0
    for images, labels in tqdm(loader, desc="Training (mix)", leave=False):
        images = images.to(trainer.device, non_blocking=True)
        labels = labels.to(trainer.device, non_blocking=True)
        images, y_a, y_b, lam, _ = mix_batch(images, labels, settings)
        trainer.optimizer.zero_grad(set_to_none=True)
        with trainer._autocast():
            outputs = trainer.model(images)
            loss = lam * criterion(outputs, y_a) + (1 - lam) * criterion(outputs, y_b)
        trainer.scaler.scale(loss).backward()
        trainer.scaler.step(trainer.optimizer)
        trainer.scaler.update()
        predicted = outputs.argmax(dim=1)
        dominant = y_a if lam >= 0.5 else y_b
        total_loss += loss.item() * labels.size(0)
        correct += (predicted == dominant).sum().item()
        total += labels.size(0)
    if not total:
        raise ValueError("Training loader is empty.")
    return {"loss": total_loss / total, "accuracy": correct / total}


def run_mixed(config: dict, output_root: Path, run_id: str, resume: bool = False) -> dict:
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a simple directory name")
    settings = mix_settings(config)
    sched_cfg = config.get("schedule") or {}
    seed = config["data"].get("seed", 42)
    _set_seed(seed)
    run_dir = output_root / "runs" / run_id
    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
        raise FileExistsError(f"Run already exists: {run_dir}; use --resume")
    run_dir.mkdir(parents=True, exist_ok=True)
    config_hash = _digest(config)
    if not resume:
        _write_json(run_dir / "config.json", config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config.get("device") == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA requested but unavailable")
    data, train_cfg = config["data"], config["training"]
    epochs = int(train_cfg["epochs"])
    train_loader, val_loader = get_dataloaders(
        dataset_name=data["dataset_name"], batch_size=train_cfg["batch_size"],
        val_split=data.get("val_split", 0.2), seed=seed,
        image_size=data.get("image_size", 224), num_workers=data.get("num_workers", 0),
        pin_memory=device.type == "cuda", augmentation_config=config.get("augmentation"),
        split_strategy=data["split_strategy"], split_version=data["split_version"],
        split_manifest=data["split_manifest"],
        max_train_samples=data.get("max_train_samples"), max_val_samples=data.get("max_val_samples"),
    )
    model = build_p4_model(config["model"])
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"],
                                  weight_decay=train_cfg.get("weight_decay", 0.0001))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(
        epochs, int(sched_cfg.get("warmup_epochs", 5)), float(sched_cfg.get("min_lr_ratio", 0.01))))
    # Validation uses plain cross-entropy so val_loss stays comparable with earlier runs.
    trainer = Trainer(model, optimizer, nn.CrossEntropyLoss(), device,
                      use_amp=train_cfg.get("mixed_precision", True))
    train_criterion = nn.CrossEntropyLoss(label_smoothing=settings["label_smoothing"])

    rows, best_key, best_epoch, start_epoch, wait = [], None, 0, 1, 0
    last_path = run_dir / "last.pth"
    if resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["config_hash"] != config_hash:
            raise ValueError("Cannot resume: configuration has changed")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        trainer.scaler.load_state_dict(state["scaler_state_dict"])
        rows, best_epoch, wait = state["history"], state["best_epoch"], state["wait"]
        best_key = tuple(state["best_key"]) if state["best_key"] is not None else None
        start_epoch = state["epoch"] + 1
        _restore_rng(state["rng"])

    import mlflow
    mlflow_cfg = config.get("mlflow", {})
    if uri := mlflow_cfg.get("tracking_uri"):
        mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "P4_Scratch"))
    with mlflow.start_run(run_name=run_id):
        mlflow.log_params({"model": config["model"]["name"], "parameters": params, "seed": seed,
                           "config_sha256": config_hash,
                           "architecture_depth": config["model"].get("depth", ""),
                           "architecture_width": config["model"].get("width", ""),
                           "learning_rate": train_cfg["learning_rate"],
                           "weight_decay": train_cfg.get("weight_decay", 0), "epochs": epochs,
                           "scheduler": "warmup_cosine",
                           **{f"mix_{k}": v for k, v in settings.items()}})
        for epoch in range(start_epoch, epochs + 1):
            started = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            train_result = train_one_epoch_mixed(trainer, train_loader, train_criterion, settings)
            val_result = trainer.validate(val_loader)
            scheduler.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            record = {"epoch": epoch, "train_loss": train_result["loss"],
                      "train_accuracy": train_result["accuracy"],
                      "val_loss": val_result["loss"], "val_accuracy": val_result["accuracy"],
                      "val_macro_precision": val_result["macro_precision"],
                      "val_macro_recall": val_result["macro_recall"],
                      "val_macro_f1": val_result["macro_f1"], "learning_rate": lr,
                      "epoch_seconds": time.perf_counter() - started,
                      "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated(device) / 1024**2
                                             if device.type == "cuda" else 0.0)}
            rows.append(record)
            key = _key(record)
            if best_key is None or key > best_key:
                best_key, best_epoch, wait = key, epoch, 0
                _save_checkpoint(run_dir / "best_model.pth", {
                    "epoch": epoch, "model_state_dict": model.state_dict(),
                    "metadata": {"model_config": config["model"],
                                 "image_size": data.get("image_size", 224),
                                 "split_strategy": data["split_strategy"],
                                 "split_manifest": data["split_manifest"],
                                 "training_recipe": "mixup_cutmix_cosine",
                                 "official_test_used": False},
                    "metrics": record, "monitor": "val_macro_f1"})
            else:
                wait += 1
            _save_checkpoint(last_path, {
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": trainer.scaler.state_dict(),
                "rng": _rng_state(), "history": rows, "best_key": best_key,
                "best_epoch": best_epoch, "wait": wait, "config_hash": config_hash})
            _export_history(rows, run_dir)
            mlflow.log_metrics({k: float(v) for k, v in record.items() if k != "epoch"}, step=epoch)
            print(f"P4-mix {run_id} epoch {epoch}/{epochs}: lr {lr:.2e} "
                  f"val acc {record['val_accuracy']:.4f}, macro-F1 {record['val_macro_f1']:.4f}",
                  flush=True)
            if train_cfg.get("early_stopping", False) and wait >= train_cfg.get("patience", 40):
                break
    _export_plots(rows, run_dir)
    selected = rows[best_epoch - 1]
    result = {"run_id": run_id, "model": config["model"], "config": config,
              "best_epoch": best_epoch, "best_val_accuracy": selected["val_accuracy"],
              "best_val_macro_f1": selected["val_macro_f1"], "best_val_loss": selected["val_loss"],
              "parameter_count": params,
              "training_seconds": sum(r["epoch_seconds"] for r in rows),
              "peak_gpu_memory_mb": max(r["peak_gpu_memory_mb"] for r in rows),
              "checkpoint": str(run_dir / "best_model.pth"), "official_test_used": False}
    _write_json(run_dir / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="P4 scratch CNN with Mixup/CutMix")
    parser.add_argument("--config", default="configs/p4_mixup_260.yaml")
    parser.add_argument("--output-root", default="outputs/p4_scoped")
    parser.add_argument("--run-id", default="p4_residual_mix260")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, help="Override epochs (smoke tests only).")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.epochs is not None:
        if args.epochs < 2:
            parser.error("--epochs must be >= 2")
        config["training"]["epochs"] = args.epochs
        warm = (config.get("schedule") or {}).get("warmup_epochs", 5)
        config.setdefault("schedule", {})["warmup_epochs"] = min(warm, args.epochs - 1)
    for value, name in ((args.max_train_samples, "max_train_samples"),
                        (args.max_val_samples, "max_val_samples")):
        if value is not None:
            config["data"][name] = value
    result = run_mixed(config, Path(args.output_root), args.run_id, args.resume)
    print(json.dumps({k: result[k] for k in ("run_id", "best_epoch", "best_val_accuracy",
                                             "best_val_macro_f1", "checkpoint")}, indent=2))


if __name__ == "__main__":
    main()
