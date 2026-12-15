"""Train the caption decoder on the frozen encoder (Milestone 2, Task 2.2).

    python -m src.cli train --task caption --config configs/caption.yaml            # Colab
    python -m src.cli train --task caption --config configs/caption.yaml --resume   # after a disconnect
    python -m src.training.train_caption --config configs/caption.yaml --cache-only # features only

Steps:

1. **Feature cache.** The encoder is frozen (brief section 6.2), so its output
   for an image never changes. Every train, val and test image is run through
   it once, and the last feature map (1280 x 7 x 7 for EfficientNet-B0) is
   saved in float16 to ``data.features_dir/{train,val,test}.pt``, together with
   the encoder's weight fingerprint so the test evaluation can check that
   train and test features come from the same encoder. Missing files are
   created automatically at the start of training. Training then reads
   these tensors and each epoch takes seconds, not minutes.
2. **Training.** Teacher forcing; cross-entropy on the next word ignoring
   <pad>, plus the doubly stochastic attention penalty (``alpha_c``); AdamW,
   gradient clipping, learning rate halved when validation BLEU-4 stalls.
   Each epoch: validation loss, then greedy captions for every validation
   image scored with BLEU-1..4 and ROUGE-L (``src.metrics_caption``, all
   references). The best epoch by validation BLEU-4 is ``best_model.pth``.
3. **Greedy vs beam.** At the end, the best model captions the validation
   set with greedy decoding and with beam search (``training.beam_size``);
   both scores go to ``decoding_comparison.json`` and MLflow.

``last.pth`` is written every epoch, so ``--resume`` continues after a Colab
disconnect, in the same MLflow run. The test set is never used here.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.caption_inference import decode_batch
from src.data.caption_dataset import CaptionCollator, Vocabulary, caption_dataset_from_config
from src.metrics_caption import caption_metrics
from src.models.caption_decoder import build_caption_decoder, caption_loss
from src.models.encoder_adapter import build_encoder

DEFAULTS = {
    "seed": 42,
    "device": "auto",
    "data": {"batch_size": 64, "num_workers": 2, "features_dir": None,
             "vocab_path": "outputs/captions/vocab.json", "max_length": 27,
             "max_train_samples": None, "max_val_samples": None, "cache_batch_size": 64},
    "encoder": {"name": "p5_efficientnet_b0", "checkpoint": None, "freeze": True, "imagenet": False},
    "model": {"decoder_type": "lstm_attention", "embed_dim": 256, "attention_dim": 256,
              "hidden_dim": 512, "dropout": 0.3},
    "training": {"epochs": 25, "learning_rate": 0.001, "weight_decay": 0.0001, "grad_clip": 5.0,
                 "patience": 6, "beam_size": 3, "alpha_c": 1.0, "lr_patience": 2, "lr_factor": 0.5},
    "checkpoint": {"dir": "outputs/checkpoints/caption", "run_name": "lstm_attn_effb0"},
    "mlflow": {"enabled": True, "experiment_name": "CUB_M2_Captioning",
               "tracking_uri": "sqlite:///outputs/mlflow.db"},
}
SPLIT_FILES = {"train": "train.pt", "validation": "val.pt", "test": "test.pt"}


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in (override or {}).items():
        merged[key] = _merge(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return merged


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    config = DEFAULTS
    if path is not None:
        config = _merge(config, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return _merge(config, overrides or {})


def _device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def frozen_encoder(config: dict, device: torch.device):
    enc = config["encoder"]
    if not enc.get("checkpoint") and not enc.get("imagenet"):
        raise ValueError("encoder.checkpoint must point at the P5 best_model.pth (or pass --encoder-checkpoint).")
    return build_encoder(enc["name"], enc.get("checkpoint"), imagenet=enc.get("imagenet", False),
                         model_config=enc.get("model_config"), freeze=True).to(device).eval()


def encoder_fingerprint(encoder) -> float:
    """Sum of all encoder weights: must not change, proving the encoder stayed frozen."""
    return float(sum(p.detach().double().sum().item() for p in encoder.parameters()))


# --------------------------------------------------------------------------
# 1. Feature cache
# --------------------------------------------------------------------------
@torch.no_grad()
def cache_features(config: dict, splits=("train", "validation", "test"), encoder=None, vocab=None,
                   hf_datasets: dict | None = None, overwrite: bool = False) -> dict[str, Path]:
    """Run each split through the frozen encoder once and save its last feature map."""
    features_dir = config["data"].get("features_dir")
    if not features_dir:
        raise ValueError("Set data.features_dir (e.g. a folder on Google Drive) to cache features.")
    root = Path(features_dir)
    root.mkdir(parents=True, exist_ok=True)
    device = _device(config.get("device", "auto"))
    vocab = vocab or Vocabulary.load(config["data"]["vocab_path"])
    written = {}
    for split in splits:
        path = root / SPLIT_FILES[split]
        if path.is_file() and not overwrite:
            written[split] = path
            continue
        if encoder is None:
            encoder = frozen_encoder(config, device)
        hf = (hf_datasets or {}).get("test" if split == "test" else "train")
        dataset = caption_dataset_from_config(config, split, vocab=vocab, features_dir=None, hf_dataset=hf,
                                              max_samples=None)
        loader = DataLoader(dataset, batch_size=int(config["data"].get("cache_batch_size", 64)), shuffle=False,
                            num_workers=int(config["data"].get("num_workers", 0)),
                            collate_fn=CaptionCollator(vocab.pad_id))
        chunks, started = [], time.time()
        for images, _, _ in loader:
            chunks.append(encoder(images.to(device))[-1].half().cpu())
        features = torch.cat(chunks)
        torch.save({"features": features, "indices": list(dataset.indices), "split": split,
                    "encoder": config["encoder"]["name"], "shape": list(features.shape[1:]),
                    "encoder_checkpoint": str(config["encoder"].get("checkpoint")),
                    "encoder_fingerprint": encoder_fingerprint(encoder)}, path)
        print(f"Cached {split}: {tuple(features.shape)} float16 -> {path} ({time.time() - started:.0f}s)")
        written[split] = path
    return written


# --------------------------------------------------------------------------
# 2. Training
# --------------------------------------------------------------------------
def _loader(dataset, batch_size: int, shuffle: bool, pad_id: int, workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      collate_fn=CaptionCollator(pad_id), pin_memory=torch.cuda.is_available())


def _visual_features(visuals: torch.Tensor, encoder, device) -> torch.Tensor:
    visuals = visuals.to(device, non_blocking=True)
    if visuals.ndim == 4 and visuals.shape[1] == 3:  # raw images (no feature cache)
        if encoder is None:
            raise ValueError("Raw images need an encoder; cache features or pass one.")
        with torch.no_grad():
            visuals = encoder(visuals)[-1]
    return visuals.float()


def run_epoch(decoder, loader, device, training: dict, pad_id: int, optimizer=None, encoder=None) -> float:
    train = optimizer is not None
    decoder.train(train)
    total, count = 0.0, 0
    for visuals, captions, _ in loader:
        features = _visual_features(visuals, encoder, device)
        captions = captions.to(device)
        with torch.set_grad_enabled(train):
            logits, alphas = decoder(features, captions)
            loss = caption_loss(logits, captions, alphas, pad_id=pad_id, alpha_c=training["alpha_c"])
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if training.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), training["grad_clip"])
            optimizer.step()
        total += loss.item() * len(captions)
        count += len(captions)
    return total / max(count, 1)


@torch.no_grad()
def generate_for_dataset(decoder, dataset, vocab, device, beam_size: int = 1, batch_size: int = 64,
                         encoder=None, max_length: int | None = None) -> list[str]:
    decoder.eval()
    loader = _loader(dataset, batch_size, False, vocab.pad_id, 0)
    hyps = []
    for visuals, _, _ in loader:
        features = _visual_features(visuals, encoder, device)
        hyps.extend(decode_batch(decoder, features, vocab, beam_size=beam_size, max_length=max_length))
    return hyps


def score_dataset(decoder, dataset, vocab, device, beam_size: int = 1, encoder=None,
                  max_length: int | None = None) -> tuple[dict, list[str]]:
    hyps = generate_for_dataset(decoder, dataset, vocab, device, beam_size, encoder=encoder, max_length=max_length)
    return caption_metrics(hyps, dataset.all_references()), hyps


def _atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def _metadata(config: dict, vocab: Vocabulary, encoder_dim: int, fingerprint: float | None) -> dict:
    return {"task": "caption", "encoder_name": config["encoder"]["name"],
            "encoder_checkpoint": str(config["encoder"].get("checkpoint")), "encoder_dim": encoder_dim,
            "encoder_fingerprint": fingerprint, "model": config["model"], "vocab_size": len(vocab),
            "vocab": vocab.to_dict(), "max_length": config["data"]["max_length"], "config": config}


class _Tracker:
    def __init__(self, config: dict, run_id: str | None):
        self.enabled, self.run_id = bool(config["mlflow"].get("enabled", True)), run_id
        if not self.enabled:
            return
        import mlflow

        self.mlflow = mlflow
        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["mlflow"]["experiment_name"])
        run = mlflow.start_run(run_id=run_id, run_name=None if run_id else config["checkpoint"]["run_name"])
        self.run_id = run.info.run_id
        if run_id is None:
            mlflow.log_params({f"{section}.{key}": str(value) for section in ("data", "encoder", "model", "training")
                               for key, value in config[section].items()})

    def log(self, metrics: dict, step: int | None = None) -> None:
        if self.enabled:
            self.mlflow.log_metrics(metrics, step=step)

    def artifact(self, path: Path) -> None:
        if self.enabled and path.is_file():
            self.mlflow.log_artifact(str(path))

    def close(self) -> None:
        if self.enabled:
            self.mlflow.end_run()


def _save_history(history: list[dict], run_dir: Path) -> None:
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
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="train")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="validation")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend()
    for key, label in (("val_bleu1", "BLEU-1"), ("val_bleu4", "BLEU-4"), ("val_rouge_l", "ROUGE-L")):
        axes[1].plot(epochs, [r[key] for r in history], label=label)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation score (greedy)"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=110)
    plt.close(fig)


def train_caption(config: dict, resume: bool = False, *, encoder=None, hf_datasets: dict | None = None) -> dict:
    """Train the decoder; returns the summary written to ``summary.json``."""
    config = _merge(DEFAULTS, config)
    _seed(int(config["seed"]))
    device = _device(config.get("device", "auto"))
    data, training = config["data"], config["training"]
    if not config["encoder"].get("freeze", True):
        raise ValueError("The brief requires a frozen encoder for captioning (encoder.freeze: true).")
    vocab = Vocabulary.load(data["vocab_path"])
    run_dir = Path(config["checkpoint"]["dir"]) / config["checkpoint"]["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = run_dir / "last.pth", run_dir / "best_model.pth"

    # Features: cache them once if a features_dir is configured, else encode images on the fly.
    use_cache = bool(data.get("features_dir"))
    if use_cache:
        missing = [s for s in ("train", "validation") if not (Path(data["features_dir"]) / SPLIT_FILES[s]).is_file()]
        if missing:
            encoder = encoder or frozen_encoder(config, device)
            cache_features(config, missing, encoder=encoder, vocab=vocab, hf_datasets=hf_datasets)
    elif encoder is None:
        encoder = frozen_encoder(config, device)
    if encoder is not None:
        encoder.to(device).eval()
    fingerprint = encoder_fingerprint(encoder) if encoder is not None else None

    features_dir = data["features_dir"] if use_cache else None
    train_ds = caption_dataset_from_config(config, "train", vocab=vocab, features_dir=features_dir,
                                           hf_dataset=None if use_cache else (hf_datasets or {}).get("train"))
    val_ds = caption_dataset_from_config(config, "validation", vocab=vocab, features_dir=features_dir,
                                         hf_dataset=None if use_cache else (hf_datasets or {}).get("train"))
    workers = 0 if use_cache else int(data.get("num_workers", 0))
    train_loader = _loader(train_ds, int(data["batch_size"]), True, vocab.pad_id, workers)
    val_loader = _loader(val_ds, int(data["batch_size"]), False, vocab.pad_id, workers)

    sample = train_ds[0][0]
    encoder_dim = int(sample.shape[0]) if sample.ndim == 3 and sample.shape[0] != 3 else int(encoder.out_channels)
    decoder = build_caption_decoder(len(vocab), config["model"], encoder_dim=encoder_dim, pad_id=vocab.pad_id).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=training["learning_rate"],
                                  weight_decay=training["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=training["lr_factor"],
                                                           patience=training["lr_patience"])

    start, history, best, stale, run_id = 0, [], {"val_bleu4": -1.0, "epoch": 0}, 0, None
    if resume and last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=False)
        decoder.load_state_dict(state["decoder_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start, history, best = state["epoch"], state["history"], state["best"]
        stale, run_id = state.get("stale_epochs", 0), state.get("mlflow_run_id")
        print(f"Resumed from {last_path} after epoch {start}.")

    tracker = _Tracker(config, run_id)
    params = sum(p.numel() for p in decoder.parameters())
    print(f"Device {device}; decoder parameters {params:,}; vocab {len(vocab)}; "
          f"{len(train_ds)} train / {len(val_ds)} val images; features {'cached' if use_cache else 'on the fly'}.")
    try:
        for epoch in range(start, int(training["epochs"])):
            started = time.time()
            train_loss = run_epoch(decoder, train_loader, device, training, vocab.pad_id, optimizer, encoder)
            val_loss = run_epoch(decoder, val_loader, device, training, vocab.pad_id, None, encoder)
            scores, hyps = score_dataset(decoder, val_ds, vocab, device, beam_size=1, encoder=encoder,
                                         max_length=data["max_length"])
            scheduler.step(scores["bleu4"])
            row = {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
                   **{f"val_{k}": v for k, v in scores.items()}, "lr": optimizer.param_groups[0]["lr"],
                   "seconds": round(time.time() - started, 1)}
            history.append(row)
            tracker.log({k: float(v) for k, v in row.items() if k != "epoch"}, step=epoch + 1)
            improved = scores["bleu4"] > best["val_bleu4"]
            if improved:
                best = {"val_bleu4": scores["bleu4"], "val_rouge_l": scores["rouge_l"], "val_loss": val_loss,
                        "epoch": epoch + 1}
                stale = 0
                _atomic_save({"decoder_state_dict": decoder.state_dict(), "epoch": epoch + 1, "scores": scores,
                              "metadata": _metadata(config, vocab, encoder_dim, fingerprint)}, best_path)
                examples = [{"generated": h, "references": val_ds.get_references(i)[:3]}
                            for i, h in enumerate(hyps[:20])]
                (run_dir / "val_examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
            else:
                stale += 1
            _atomic_save({"decoder_state_dict": decoder.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                          "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch + 1, "history": history,
                          "best": best, "stale_epochs": stale, "mlflow_run_id": tracker.run_id,
                          "metadata": _metadata(config, vocab, encoder_dim, fingerprint)}, last_path)
            _save_history(history, run_dir)
            print(f"epoch {epoch + 1:3d} | train loss {train_loss:.3f} | val loss {val_loss:.3f} | "
                  f"BLEU-1 {scores['bleu1']:.3f} BLEU-4 {scores['bleu4']:.3f} ROUGE-L {scores['rouge_l']:.3f} | "
                  f"{row['seconds']}s{' *best*' if improved else ''}  e.g. \"{hyps[0]}\"")
            if training.get("patience") and stale >= int(training["patience"]):
                print(f"Early stop: no BLEU-4 gain for {stale} epochs.")
                break

        # Greedy vs beam on validation, with the best epoch.
        payload = torch.load(best_path, map_location=device, weights_only=False)
        decoder.load_state_dict(payload["decoder_state_dict"])
        comparison = {}
        for beam in sorted({1, int(training.get("beam_size", 3))}):
            scores, _ = score_dataset(decoder, val_ds, vocab, device, beam_size=beam, encoder=encoder,
                                      max_length=data["max_length"])
            name = "greedy" if beam == 1 else f"beam{beam}"
            comparison[name] = scores
            tracker.log({f"final_val_{name}_{k}": v for k, v in scores.items()})
        (run_dir / "decoding_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        if encoder is not None and encoder_fingerprint(encoder) != fingerprint:
            raise RuntimeError("Encoder weights changed during caption training; it must stay frozen.")

        summary = {"run_dir": str(run_dir), "best": best, "epochs_run": len(history),
                   "best_checkpoint": str(best_path), "decoding_comparison": comparison,
                   "mlflow_run_id": tracker.run_id}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for name in ("curves.png", "history.csv", "summary.json", "decoding_comparison.json", "val_examples.json"):
            tracker.artifact(run_dir / name)
        return summary
    finally:
        tracker.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Caption decoder: cache features and train.")
    parser.add_argument("--config", type=Path, default=Path("configs/caption.yaml"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache-only", action="store_true", help="Only cache train/val/test features.")
    parser.add_argument("--encoder-checkpoint")
    parser.add_argument("--features-dir")
    args = parser.parse_args()
    overrides: dict = {"encoder": {}, "data": {}}
    if args.encoder_checkpoint:
        overrides["encoder"]["checkpoint"] = args.encoder_checkpoint
    if args.features_dir:
        overrides["data"]["features_dir"] = args.features_dir
    config = load_config(args.config, overrides)
    if args.cache_only:
        print(cache_features(config))
        return
    print(json.dumps(train_caption(config, resume=args.resume), indent=2, default=str))


if __name__ == "__main__":
    main()
