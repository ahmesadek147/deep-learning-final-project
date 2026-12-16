"""Train the caption decoder on the frozen encoder (Milestone 2, Task 2.2).

    python -m src.cli train --task caption --config configs/caption.yaml            # Colab
    python -m src.cli train --task caption --config configs/caption.yaml --resume   # after a disconnect
    python -m src.training.train_caption --config configs/caption.yaml --cache-only # features only
    python -m src.cli train --task caption --config configs/caption_cider.yaml      # CIDEr-D follow-up

Steps:

1. **Feature cache.** The encoder is frozen (brief section 6.2), so its output
   for an image never changes. Every train, val and test image is run through
   it once, and the last feature map (1280 x 7 x 7 for EfficientNet-B0) is
   saved in float16 to ``data.features_dir/{train,val,test}.pt``, together with
   the encoder's weight fingerprint so the test evaluation can check that
   train and test features come from the same encoder. Missing files are
   created automatically at the start of training. Training then keeps the
   whole train and val caches on the GPU in float16 (about 0.75 GB) and builds
   batches by indexing, so an epoch takes seconds.
2. **Cross-entropy training.** Teacher forcing; cross-entropy on the next word
   ignoring <pad> (optionally label-smoothed, ``training.label_smoothing``),
   plus the doubly stochastic attention penalty (``alpha_c``); AdamW,
   gradient clipping, learning rate halved when the selection metric stalls.
   ``data.caption_sampling``: ``random`` = one random caption per image per
   epoch; ``all`` = every (image, caption) pair once per epoch (10x more
   updates per epoch). Each epoch: validation loss, then greedy captions for
   every validation image scored with BLEU-1..4, ROUGE-L and CIDEr-D
   (``src.metrics_caption``, all references). The best epoch by
   ``training.selection_metric`` (``bleu4`` or ``cider``) is ``best_model.pth``,
   and early stopping watches the same metric.
3. **Self-critical training (optional, ``scst.enabled``).** Starting from the
   best cross-entropy epoch (kept as ``best_xe.pth``), the decoder is
   fine-tuned to maximise CIDEr-D directly (``src.training.scst``). Validation
   CIDEr-D still picks the checkpoint, so ``best_model.pth`` is only replaced
   when self-critical training beats the cross-entropy model on validation.
4. **Decoding.** The final model captions the validation set greedily and with
   beam search (``training.beam_size``) -> ``decoding_comparison.json``. With
   ``decoding_search.enabled`` it also tries every beam size / length penalty /
   n-gram blocking setting of the grid on validation and saves the best by
   validation CIDEr-D to ``decoding_choice.json`` (``src.caption_decoding_search``).

``last.pth`` (and ``scst_last.pth``) are written every epoch, so ``--resume``
continues after a Colab disconnect, in the same MLflow run. The test set is
never used here.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.caption_inference import decode_batch
from src.data.caption_dataset import CaptionCollator, CaptionDataset, Vocabulary, caption_dataset_from_config
from src.metrics_caption import caption_metrics
from src.models.caption_decoder import build_caption_decoder, caption_loss
from src.models.encoder_adapter import build_encoder

DEFAULTS = {
    "seed": 42,
    "device": "auto",
    "data": {"batch_size": 64, "num_workers": 2, "features_dir": None,
             "vocab_path": "outputs/captions/vocab.json", "max_length": 27,
             "max_train_samples": None, "max_val_samples": None, "cache_batch_size": 64,
             "caption_sampling": "random"},
    "encoder": {"name": "p5_efficientnet_b0", "checkpoint": None, "freeze": True, "imagenet": False},
    "model": {"decoder_type": "lstm_attention", "embed_dim": 256, "attention_dim": 256,
              "hidden_dim": 512, "dropout": 0.3},
    "training": {"epochs": 25, "learning_rate": 0.001, "weight_decay": 0.0001, "grad_clip": 5.0,
                 "patience": 6, "beam_size": 3, "alpha_c": 1.0, "lr_patience": 2, "lr_factor": 0.5,
                 "selection_metric": "bleu4", "selection_beam_size": 1, "label_smoothing": 0.0},
    "scst": {"enabled": False, "epochs": 20, "learning_rate": 0.00005, "weight_decay": 0.0, "batch_size": 32,
             "samples_per_image": 5, "temperature": 1.0, "grad_clip": 5.0, "patience": 5},
    "decoding_search": {"enabled": False, "metric": "cider", "beam_size": [1, 2, 3, 5],
                        "length_penalty": [0.0, 0.5, 1.0], "no_repeat_ngram_size": [0, 3]},
    "checkpoint": {"dir": "outputs/checkpoints/caption", "run_name": "lstm_attn_effb0"},
    "mlflow": {"enabled": True, "experiment_name": "CUB_M2_Captioning",
               "tracking_uri": "sqlite:///outputs/mlflow.db"},
}
SPLIT_FILES = {"train": "train.pt", "validation": "val.pt", "test": "test.pt"}
SELECTION_METRICS = ("bleu4", "cider", "rouge_l")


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


class CachedSplit:
    """A cached split as tensors on the training device: features and every tokenised caption.

    ``features`` (N, C, H, W) keeps the cache's float16, so the whole CUB train
    split (4,794 x 1280 x 7 x 7) takes about 0.6 GB of GPU memory, and a batch
    is one indexing operation instead of a DataLoader pass.
    """

    def __init__(self, dataset: CaptionDataset, vocab: Vocabulary, device: torch.device, max_length: int):
        self.features = dataset.all_visuals().to(device)
        self.references = dataset.all_references()
        self.device = device
        encoded, image_of, first = [], [], []
        for image, captions in enumerate(self.references):
            first.append(len(encoded))
            for caption in captions:
                encoded.append(torch.tensor(vocab.encode(caption, max_length=max_length), dtype=torch.long))
                image_of.append(image)
        self.captions = torch.nn.utils.rnn.pad_sequence(encoded, batch_first=True,
                                                        padding_value=vocab.pad_id).to(device)
        self.lengths = torch.tensor([len(c) for c in encoded], device=device)
        self.image_of = torch.tensor(image_of, dtype=torch.long, device=device)
        self.first = torch.tensor(first, dtype=torch.long)
        self.counts = torch.tensor([len(c) for c in self.references], dtype=torch.long)

    def __len__(self) -> int:
        return self.features.shape[0]

    def all_references(self) -> list[list[str]]:
        return self.references

    def batches(self, batch_size: int, sampling: str = "random", shuffle: bool = True,
                generator: torch.Generator | None = None):
        """Yield (features float32, captions trimmed to the batch's longest, None).

        ``sampling``: ``all`` = every (image, caption) pair; ``random`` = one
        random caption per image; ``first`` = each image's first caption.
        """
        if sampling == "all":
            pairs = torch.arange(len(self.image_of))
        elif sampling == "random":
            pairs = self.first + (torch.rand(len(self), generator=generator) * self.counts).long()
        elif sampling == "first":
            pairs = self.first.clone()
        else:
            raise ValueError(f"caption sampling must be all, random or first, got {sampling!r}")
        if shuffle:
            pairs = pairs[torch.randperm(len(pairs), generator=generator)]
        for chunk in pairs.split(batch_size):
            chunk = chunk.to(self.device)
            captions = self.captions[chunk]
            captions = captions[:, :int(self.lengths[chunk].max())]
            yield self.features[self.image_of[chunk]].float(), captions, None

    def image_batches(self, batch_size: int, generator: torch.Generator | None = None):
        """Yield shuffled image indices (on CPU) in chunks of ``batch_size``."""
        yield from torch.randperm(len(self), generator=generator).split(batch_size)


def _visual_features(visuals: torch.Tensor, encoder, device) -> torch.Tensor:
    visuals = visuals.to(device, non_blocking=True)
    if visuals.ndim == 4 and visuals.shape[1] == 3:  # raw images (no feature cache)
        if encoder is None:
            raise ValueError("Raw images need an encoder; cache features or pass one.")
        with torch.no_grad():
            visuals = encoder(visuals)[-1]
    return visuals.float()


def run_epoch(decoder, loader, device, training: dict, pad_id: int, optimizer=None, encoder=None,
              label_smoothing: float | None = None) -> float:
    """One pass over ``loader`` (any iterable of (visuals, captions, ...)); trains when ``optimizer`` is given.

    Label smoothing applies to training only by default, so the validation
    loss stays the plain cross-entropy and is comparable between runs.
    """
    train = optimizer is not None
    if label_smoothing is None:
        label_smoothing = float(training.get("label_smoothing", 0.0)) if train else 0.0
    decoder.train(train)
    total, count = 0.0, 0
    for visuals, captions, *_ in loader:
        features = _visual_features(visuals, encoder, device)
        captions = captions.to(device)
        with torch.set_grad_enabled(train):
            logits, alphas = decoder(features, captions)
            loss = caption_loss(logits, captions, alphas, pad_id=pad_id, alpha_c=training["alpha_c"],
                                label_smoothing=label_smoothing)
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
                         encoder=None, max_length: int | None = None, length_penalty: float = 0.7,
                         no_repeat_ngram_size: int = 0) -> list[str]:
    decoder.eval()
    loader = _loader(dataset, batch_size, False, vocab.pad_id, 0)
    hyps = []
    for visuals, _, _ in loader:
        features = _visual_features(visuals, encoder, device)
        hyps.extend(decode_batch(decoder, features, vocab, beam_size=beam_size, max_length=max_length,
                                 length_penalty=length_penalty, no_repeat_ngram_size=no_repeat_ngram_size))
    return hyps


@torch.no_grad()
def generate_from_features(decoder, features: torch.Tensor, vocab, beam_size: int = 1,
                           max_length: int | None = None, length_penalty: float = 0.7,
                           no_repeat_ngram_size: int = 0, batch_size: int = 256) -> list[str]:
    """Captions for a stack of cached features (N, C, H, W) already on the decoder's device."""
    decoder.eval()
    hyps = []
    for chunk in features.split(batch_size):
        hyps.extend(decode_batch(decoder, chunk.float(), vocab, beam_size=beam_size, max_length=max_length,
                                 length_penalty=length_penalty, no_repeat_ngram_size=no_repeat_ngram_size))
    return hyps


def score_dataset(decoder, dataset, vocab, device, beam_size: int = 1, encoder=None,
                  max_length: int | None = None, length_penalty: float = 0.7,
                  no_repeat_ngram_size: int = 0) -> tuple[dict, list[str]]:
    if isinstance(dataset, CachedSplit):
        hyps = generate_from_features(decoder, dataset.features, vocab, beam_size, max_length, length_penalty,
                                      no_repeat_ngram_size)
    else:
        hyps = generate_for_dataset(decoder, dataset, vocab, device, beam_size, encoder=encoder,
                                    max_length=max_length, length_penalty=length_penalty,
                                    no_repeat_ngram_size=no_repeat_ngram_size)
    return caption_metrics(hyps, dataset.all_references()), hyps


def _atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def _metadata(config: dict, vocab: Vocabulary, encoder_dim: int, fingerprint: float | None,
              stage: str = "cross_entropy") -> dict:
    return {"task": "caption", "encoder_name": config["encoder"]["name"],
            "encoder_checkpoint": str(config["encoder"].get("checkpoint")), "encoder_dim": encoder_dim,
            "encoder_fingerprint": fingerprint, "model": config["model"], "vocab_size": len(vocab),
            "vocab": vocab.to_dict(), "max_length": config["data"]["max_length"], "config": config,
            "training_stage": stage}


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
            sections = ["data", "encoder", "model", "training"]
            sections += [name for name in ("scst", "decoding_search") if config.get(name, {}).get("enabled")]
            mlflow.log_params({f"{section}.{key}": str(value) for section in sections
                               for key, value in config[section].items()})

    def log(self, metrics: dict, step: int | None = None) -> None:
        if self.enabled:
            self.mlflow.log_metrics(metrics, step=step)

    def params(self, params: dict) -> None:
        if not self.enabled:
            return
        try:
            self.mlflow.log_params({key: str(value) for key, value in params.items()})
        except Exception as error:  # e.g. a resumed run that already logged another value
            print(f"MLflow did not log {sorted(params)}: {error}")

    def artifact(self, path: Path) -> None:
        if self.enabled and path.is_file():
            self.mlflow.log_artifact(str(path))

    def close(self) -> None:
        if self.enabled:
            self.mlflow.end_run()


def _write_csv(rows: list[dict], path: Path) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _decoding_name(beam_size: int) -> str:
    return "greedy" if beam_size <= 1 else f"beam {beam_size}"


def _save_history(history: list[dict], run_dir: Path, beam_size: int = 1) -> None:
    if not history:
        return
    _write_csv(history, run_dir / "history.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="train")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="validation")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend()
    for key, label in (("val_bleu1", "BLEU-1"), ("val_bleu4", "BLEU-4"), ("val_rouge_l", "ROUGE-L"),
                       ("val_cider", "CIDEr-D")):
        if key in history[0]:
            axes[1].plot(epochs, [r[key] for r in history], label=label)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel(f"validation score ({_decoding_name(beam_size)})")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=110)
    plt.close(fig)


def _save_scst_history(history: list[dict], run_dir: Path, beam_size: int = 1) -> None:
    if not history:
        return
    _write_csv(history, run_dir / "scst_history.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(epochs, [r["train_reward"] for r in history], label="sampled captions (train)")
    axes[0].set_xlabel("self-critical epoch"); axes[0].set_ylabel("mean CIDEr-D reward"); axes[0].legend()
    for key, label in (("val_cider", "CIDEr-D"), ("val_bleu4", "BLEU-4"), ("val_rouge_l", "ROUGE-L")):
        axes[1].plot(epochs, [r[key] for r in history], label=label)
    axes[1].set_xlabel("self-critical epoch"); axes[1].set_ylabel(f"validation score ({_decoding_name(beam_size)})")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(run_dir / "scst_curves.png", dpi=110)
    plt.close(fig)


def _examples(hyps: list[str], references: list[list[str]], run_dir: Path) -> None:
    examples = [{"generated": h, "references": refs[:3]} for h, refs in zip(hyps[:20], references)]
    (run_dir / "val_examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")


def _distinct(hyps: list[str]) -> float:
    return len(set(hyps)) / max(len(hyps), 1)


def _self_critical_stage(decoder, config: dict, train_split: CachedSplit, val_split: CachedSplit, vocab: Vocabulary,
                         device: torch.device, run_dir: Path, tracker: _Tracker, metadata: dict, xe_best: dict,
                         resume: bool) -> dict:
    """Fine-tune the best cross-entropy decoder on CIDEr-D (see ``src.training.scst``)."""
    from src.training.scst import CiderReward, leave_one_out_baseline, sample_captions, self_critical_loss

    cfg, data = config["scst"], config["data"]
    max_length, n = int(data["max_length"]), int(cfg["samples_per_image"])
    select_beam = int(config["training"].get("selection_beam_size", 1))
    best_path, xe_path, last_path = run_dir / "best_model.pth", run_dir / "best_xe.pth", run_dir / "scst_last.pth"
    if not xe_path.is_file():
        shutil.copyfile(best_path, xe_path)
    decoder.load_state_dict(torch.load(xe_path, map_location=device, weights_only=False)["decoder_state_dict"])
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=float(cfg["learning_rate"]),
                                  weight_decay=float(cfg.get("weight_decay", 0.0)))
    start, history, stale, stopped = 0, [], 0, False
    best = {"val_cider": float(xe_best["val_cider"]), "val_bleu4": xe_best.get("val_bleu4"),
            "val_rouge_l": xe_best.get("val_rouge_l"), "epoch": xe_best["epoch"], "stage": "cross_entropy"}
    if resume and last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=False)
        decoder.load_state_dict(state["decoder_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start, history, best = state["epoch"], state["history"], state["best"]
        stale, stopped = state.get("stale_epochs", 0), state.get("stopped_early", False)
        print(f"Resumed self-critical training from {last_path} after epoch {start}.")

    print(f"Self-critical training (CIDEr-D reward, {n} samples per image, lr {cfg['learning_rate']}) "
          f"from cross-entropy epoch {xe_best['epoch']} (val CIDEr-D {xe_best['val_cider']:.4f}, "
          f"{_decoding_name(select_beam)}).")
    reward_fn = CiderReward(train_split.references, vocab)
    generator = torch.Generator().manual_seed(int(config["seed"]) + 1000 + start)
    for epoch in range(start, 0 if stopped else int(cfg["epochs"])):
        started, rewards, losses = time.time(), [], []
        decoder.train()
        for images in train_split.image_batches(int(cfg["batch_size"]), generator):
            features = train_split.features[images.to(device)].float()
            tokens, log_probs, mask = sample_captions(decoder, features, vocab.start_id, vocab.end_id, max_length,
                                                      n, float(cfg.get("temperature", 1.0)))
            reward, _ = reward_fn(tokens, images.repeat_interleave(n).tolist())
            loss = self_critical_loss(log_probs, mask, reward - leave_one_out_baseline(reward, n))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), float(cfg["grad_clip"]))
            optimizer.step()
            rewards.append(float(reward.mean()))
            losses.append(loss.item())
        scores, hyps = score_dataset(decoder, val_split, vocab, device, beam_size=select_beam, max_length=max_length)
        row = {"epoch": epoch + 1, "train_reward": float(np.mean(rewards)), "train_loss": float(np.mean(losses)),
               **{f"val_{k}": v for k, v in scores.items()}, "val_distinct": _distinct(hyps),
               "seconds": round(time.time() - started, 1)}
        history.append(row)
        tracker.log({f"scst_{k}": float(v) for k, v in row.items() if k != "epoch"}, step=epoch + 1)
        improved = scores["cider"] > best["val_cider"]
        if improved:
            best = {"val_cider": scores["cider"], "val_bleu4": scores["bleu4"], "val_rouge_l": scores["rouge_l"],
                    "epoch": epoch + 1, "stage": "self_critical"}
            stale = 0
            _atomic_save({"decoder_state_dict": decoder.state_dict(), "epoch": epoch + 1, "scores": scores,
                          "metadata": {**metadata, "training_stage": "self_critical",
                                       "cross_entropy_epoch": xe_best["epoch"]}}, best_path)
            _examples(hyps, val_split.references, run_dir)
        else:
            stale += 1
        stopped = bool(cfg.get("patience")) and stale >= int(cfg["patience"])
        _atomic_save({"decoder_state_dict": decoder.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                      "epoch": epoch + 1, "history": history, "best": best, "stale_epochs": stale,
                      "stopped_early": stopped}, last_path)
        _save_scst_history(history, run_dir, select_beam)
        print(f"scst {epoch + 1:3d} | reward {row['train_reward']:.3f} | val CIDEr-D {scores['cider']:.3f} "
              f"BLEU-4 {scores['bleu4']:.3f} ROUGE-L {scores['rouge_l']:.3f} distinct {row['val_distinct']:.2f} | "
              f"{row['seconds']}s{' *best*' if improved else ''}  e.g. \"{hyps[0]}\"")
        if stopped:
            print(f"Self-critical early stop: no validation CIDEr-D gain for {stale} epochs.")
            break
    if best["stage"] == "cross_entropy":
        print("Self-critical training did not beat the cross-entropy model on validation; keeping it.")
    return {"best": best, "epochs_run": len(history), "cross_entropy_checkpoint": str(xe_path)}


def train_caption(config: dict, resume: bool = False, *, encoder=None, hf_datasets: dict | None = None) -> dict:
    """Train the decoder; returns the summary written to ``summary.json``."""
    config = _merge(DEFAULTS, config)
    _seed(int(config["seed"]))
    device = _device(config.get("device", "auto"))
    data, training = config["data"], config["training"]
    if not config["encoder"].get("freeze", True):
        raise ValueError("The brief requires a frozen encoder for captioning (encoder.freeze: true).")
    metric = training.get("selection_metric", "bleu4")
    if metric not in SELECTION_METRICS:
        raise ValueError(f"training.selection_metric must be one of {SELECTION_METRICS}, got {metric!r}")
    sampling = data.get("caption_sampling", "random")
    if sampling not in {"random", "all"}:
        raise ValueError(f"data.caption_sampling must be random or all, got {sampling!r}")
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
    if config["scst"].get("enabled") and not use_cache:
        raise ValueError("Self-critical training needs cached features (set data.features_dir).")

    features_dir = data["features_dir"] if use_cache else None
    train_ds = caption_dataset_from_config(config, "train", vocab=vocab, features_dir=features_dir,
                                           hf_dataset=None if use_cache else (hf_datasets or {}).get("train"))
    val_ds = caption_dataset_from_config(config, "validation", vocab=vocab, features_dir=features_dir,
                                         hf_dataset=None if use_cache else (hf_datasets or {}).get("train"))
    max_length = int(data["max_length"])
    batch_size = int(data["batch_size"])
    if use_cache:
        train_split = CachedSplit(train_ds, vocab, device, max_length)
        val_data = CachedSplit(val_ds, vocab, device, max_length)
        generator = torch.Generator().manual_seed(int(config["seed"]))
        train_batches = lambda: train_split.batches(batch_size, sampling, True, generator)  # noqa: E731
        val_batches = lambda: val_data.batches(batch_size, "first", False)  # noqa: E731
        sample = train_split.features[0]
    else:
        if sampling == "all":
            raise ValueError("data.caption_sampling: all needs cached features (set data.features_dir).")
        workers = int(data.get("num_workers", 0))
        train_loader = _loader(train_ds, batch_size, True, vocab.pad_id, workers)
        val_loader = _loader(val_ds, batch_size, False, vocab.pad_id, workers)
        train_batches, val_batches, val_data = (lambda: train_loader), (lambda: val_loader), val_ds
        sample = train_ds[0][0]

    encoder_dim = int(sample.shape[0]) if sample.ndim == 3 and sample.shape[0] != 3 else int(encoder.out_channels)
    decoder = build_caption_decoder(len(vocab), config["model"], encoder_dim=encoder_dim, pad_id=vocab.pad_id).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=training["learning_rate"],
                                  weight_decay=training["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=training["lr_factor"],
                                                           patience=training["lr_patience"])
    metadata = _metadata(config, vocab, encoder_dim, fingerprint)

    best_key = f"val_{metric}"
    select_beam = int(training.get("selection_beam_size", 1))
    start, history, best, stale, run_id, stopped = 0, [], {best_key: -1.0, "epoch": 0}, 0, None, False
    if resume and last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=False)
        decoder.load_state_dict(state["decoder_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start, history, best = state["epoch"], state["history"], state["best"]
        stale, run_id = state.get("stale_epochs", 0), state.get("mlflow_run_id")
        stopped = state.get("stopped_early", False)
        print(f"Resumed from {last_path} after epoch {start}{' (early-stopped)' if stopped else ''}.")

    tracker = _Tracker(config, run_id)
    params = sum(p.numel() for p in decoder.parameters())
    print(f"Device {device}; decoder parameters {params:,}; vocab {len(vocab)}; "
          f"{len(train_ds)} train / {len(val_ds)} val images; features {'cached' if use_cache else 'on the fly'}; "
          f"captions per image per epoch: {sampling}; selection: validation {metric} "
          f"({'greedy' if select_beam <= 1 else f'beam {select_beam}'}).")
    try:
        for epoch in range(start, 0 if stopped else int(training["epochs"])):
            started = time.time()
            train_loss = run_epoch(decoder, train_batches(), device, training, vocab.pad_id, optimizer, encoder)
            val_loss = run_epoch(decoder, val_batches(), device, training, vocab.pad_id, None, encoder)
            scores, hyps = score_dataset(decoder, val_data, vocab, device, beam_size=select_beam, encoder=encoder,
                                         max_length=max_length)
            scheduler.step(scores[metric])
            row = {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
                   **{f"val_{k}": v for k, v in scores.items()}, "val_distinct": _distinct(hyps),
                   "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - started, 1)}
            history.append(row)
            tracker.log({k: float(v) for k, v in row.items() if k != "epoch"}, step=epoch + 1)
            improved = scores[metric] > best.get(best_key, -1.0)
            if improved:
                best = {best_key: scores[metric], "val_bleu4": scores["bleu4"], "val_rouge_l": scores["rouge_l"],
                        "val_cider": scores.get("cider"), "val_loss": val_loss, "epoch": epoch + 1,
                        "selection_metric": metric, "selection_beam_size": select_beam}
                stale = 0
                _atomic_save({"decoder_state_dict": decoder.state_dict(), "epoch": epoch + 1, "scores": scores,
                              "metadata": metadata}, best_path)
                _examples(hyps, val_data.all_references(), run_dir)
            else:
                stale += 1
            stopped = bool(training.get("patience")) and stale >= int(training["patience"])
            _atomic_save({"decoder_state_dict": decoder.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                          "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch + 1, "history": history,
                          "best": best, "stale_epochs": stale, "stopped_early": stopped,
                          "mlflow_run_id": tracker.run_id, "metadata": metadata}, last_path)
            _save_history(history, run_dir, select_beam)
            print(f"epoch {epoch + 1:3d} | train loss {train_loss:.3f} | val loss {val_loss:.3f} | "
                  f"BLEU-1 {scores['bleu1']:.3f} BLEU-4 {scores['bleu4']:.3f} ROUGE-L {scores['rouge_l']:.3f} "
                  f"CIDEr-D {scores['cider']:.3f} distinct {row['val_distinct']:.2f} | "
                  f"{row['seconds']}s{' *best*' if improved else ''}  e.g. \"{hyps[0]}\"")
            if stopped:
                print(f"Early stop: no validation {metric} gain for {stale} epochs.")
                break

        summary = {"run_dir": str(run_dir), "best": best, "epochs_run": len(history),
                   "best_checkpoint": str(best_path), "mlflow_run_id": tracker.run_id}
        if config["scst"].get("enabled"):
            if best.get("val_cider") is None:
                raise RuntimeError("The cross-entropy checkpoint has no validation CIDEr-D; cannot start SCST.")
            summary["cross_entropy_best"] = best
            summary["scst"] = _self_critical_stage(decoder, config, train_split, val_data, vocab, device, run_dir,
                                                   tracker, metadata, best, resume)
            summary["best"] = summary["scst"]["best"]

        # Greedy vs beam on validation, with the final selected checkpoint.
        payload = torch.load(best_path, map_location=device, weights_only=False)
        decoder.load_state_dict(payload["decoder_state_dict"])
        comparison = {}
        for beam in sorted({1, int(training.get("beam_size", 3))}):
            scores, hyps = score_dataset(decoder, val_data, vocab, device, beam_size=beam, encoder=encoder,
                                         max_length=max_length)
            name = "greedy" if beam == 1 else f"beam{beam}"
            comparison[name] = {**scores, "distinct": _distinct(hyps)}
            tracker.log({f"final_val_{name}_{k}": v for k, v in comparison[name].items()})
        (run_dir / "decoding_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        summary["decoding_comparison"] = comparison

        if config["decoding_search"].get("enabled"):
            from src.caption_decoding_search import search_decoding

            if not use_cache:
                raise ValueError("The decoding search needs cached features (set data.features_dir).")
            choice = search_decoding(decoder, val_data.features, val_data.references, vocab, run_dir,
                                     grid=config["decoding_search"], metric=config["decoding_search"]["metric"],
                                     max_length=max_length)
            summary["decoding_choice"] = {"chosen": choice["chosen"], "validation_scores": choice["chosen_scores"]}
            tracker.params({f"decoding.{k}": v for k, v in choice["chosen"].items()})
            tracker.log({f"final_val_chosen_{k}": float(v) for k, v in choice["chosen_scores"].items()
                         if isinstance(v, (int, float))})

        if encoder is not None and encoder_fingerprint(encoder) != fingerprint:
            raise RuntimeError("Encoder weights changed during caption training; it must stay frozen.")
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for name in ("curves.png", "history.csv", "summary.json", "decoding_comparison.json", "val_examples.json",
                     "scst_curves.png", "scst_history.csv", "decoding_search.csv", "decoding_choice.json"):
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
