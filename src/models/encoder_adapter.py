"""Shared encoder adapter for Milestone 2.

Turns a Milestone 1 classifier into a feature extractor that both new models
use: the colorization U-Net (all feature maps, as skip connections) and the
caption decoder (the last, lowest-resolution map).

    encoder = build_encoder("p5_efficientnet_b0", checkpoint)
    features = encoder(x)        # list of (B, C_i, H_i, W_i), high -> low resolution
    encoder.channels             # [16, 24, 40, 112, 1280] for EfficientNet-B0
    encoder.reductions           # [2, 4, 8, 16, 32]: input size / feature size

Supported encoders:

- ``p5_efficientnet_b0`` (main): the P5 fine-tuned EfficientNet-B0. Features
  are the outputs of ``model.features`` blocks 1, 2, 3, 5 and 8: 16, 24, 40,
  112 and 1280 channels at 112, 56, 28, 14 and 7 pixels for a 224 input.
- ``p4_residual``: the P4 scratch residual CNN (optional comparison). Features
  are the outputs of its stages, e.g. 32, 64, 128, 256, 384 channels at 224,
  112, 56, 28, 14 pixels for the depth-5 P4_MIX260 model.

The classification head is removed. ``checkpoint`` is a Milestone 1
``best_model.pth`` (``{"model_state_dict", "metadata": {"model_config"}}``)
or a plain state dict. Without a checkpoint the encoder has random weights
(or ImageNet weights for EfficientNet with ``imagenet=True``), which is what
the CPU tests use.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from torch import nn

ENCODERS = ("p5_efficientnet_b0", "p4_residual")
EFFICIENTNET_TAPS = (1, 2, 3, 5, 8)
EFFICIENTNET_CHANNELS = (16, 24, 40, 112, 1280)
EFFICIENTNET_REDUCTIONS = (2, 4, 8, 16, 32)
P4_MIX260_CONFIG = {"name": "residual_cnn", "num_classes": 200, "pretrained": False,
                    "depth": 5, "width": 32, "max_channels": 384, "dropout": 0.3}


class FeatureEncoder(nn.Module):
    """Runs ``stages`` in order and returns the outputs of the ``taps`` stages."""

    def __init__(self, name: str, stages: nn.Sequential, taps: Iterable[int], channels: Iterable[int],
                 reductions: Iterable[int], config: dict | None = None):
        super().__init__()
        self.name = name
        self.stages = stages
        self.taps = tuple(taps)
        self.channels = list(channels)
        self.reductions = list(reductions)
        self.config = dict(config or {})
        self.frozen = False
        if len(self.taps) != len(self.channels) or len(self.taps) != len(self.reductions):
            raise ValueError("taps, channels and reductions must have the same length")

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        last = self.taps[-1]
        for index, stage in enumerate(self.stages):
            x = stage(x)
            if index in self.taps:
                features.append(x)
            if index == last:
                break
        return features

    def freeze(self, frozen: bool = True) -> "FeatureEncoder":
        """Stop (or restart) training the encoder. A frozen encoder also keeps
        its BatchNorm statistics fixed, because it stays in eval mode."""
        self.frozen = frozen
        for parameter in self.parameters():
            parameter.requires_grad_(not frozen)
        if frozen:
            super().train(False)
        return self

    def train(self, mode: bool = True) -> "FeatureEncoder":
        return super().train(mode and not self.frozen)

    @property
    def out_channels(self) -> int:
        return self.channels[-1]


def _read_checkpoint(checkpoint: str | Path) -> tuple[dict, dict]:
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Encoder checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"], dict(payload.get("metadata", {}).get("model_config") or {})
    if isinstance(payload, dict) and all(torch.is_tensor(v) for v in payload.values()):
        return payload, {}
    raise ValueError(f"{path} is neither a Milestone 1 checkpoint nor a state dict")


def _load_backbone(model: nn.Module, state_dict: dict, prefix: str) -> None:
    """Load the classifier weights; only the (dropped) head may be missing."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [key for key in missing if not key.startswith(prefix)]
    unexpected = [key for key in unexpected if not key.startswith(prefix)]
    if missing or unexpected:
        raise ValueError(f"Checkpoint does not fit the encoder. Missing: {missing[:5]}, unexpected: {unexpected[:5]}")


def _efficientnet(checkpoint, imagenet: bool) -> FeatureEncoder:
    from src.models.transfer_learning import build_transfer_model

    config = {"name": "efficientnet_b0", "num_classes": 200}
    if checkpoint is not None:
        state_dict, saved_config = _read_checkpoint(checkpoint)
        if saved_config and saved_config.get("name") != "efficientnet_b0":
            raise ValueError(f"Checkpoint is a {saved_config.get('name')} model, not efficientnet_b0")
        config.update(saved_config)
        imagenet = False
    model = build_transfer_model("efficientnet_b0", num_classes=int(config.get("num_classes", 200)),
                                 pretrained=imagenet, freeze_backbone=False)
    if checkpoint is not None:
        _load_backbone(model, state_dict, prefix="classifier.")
    return FeatureEncoder("p5_efficientnet_b0", model.features, EFFICIENTNET_TAPS, EFFICIENTNET_CHANNELS,
                          EFFICIENTNET_REDUCTIONS, config={"model_config": config})


def _p4_residual(checkpoint, model_config: dict | None) -> FeatureEncoder:
    from src.models.p4_variants import P4ScratchCNN

    config = dict(P4_MIX260_CONFIG)
    state_dict = None
    if checkpoint is not None:
        state_dict, saved_config = _read_checkpoint(checkpoint)
        config.update(saved_config)
    config.update(model_config or {})
    if config.get("name") != "residual_cnn":
        raise ValueError(f"p4_residual needs a residual_cnn checkpoint, got {config.get('name')}")
    model = P4ScratchCNN("residual", num_classes=int(config["num_classes"]), depth=int(config["depth"]),
                         width=int(config["width"]), max_channels=int(config["max_channels"]),
                         dropout=float(config.get("dropout", 0.3)))
    if state_dict is not None:
        _load_backbone(model, state_dict, prefix="classifier.")
    depth = len(model.channels)
    return FeatureEncoder("p4_residual", model.features, range(depth), model.channels,
                          [2 ** i for i in range(depth)], config={"model_config": config})


def build_encoder(name: str = "p5_efficientnet_b0", checkpoint: str | Path | None = None, *,
                  imagenet: bool = False, model_config: dict | None = None,
                  freeze: bool = False) -> FeatureEncoder:
    """Build a Milestone 1 encoder without its classification head.

    ``checkpoint`` is the Milestone 1 ``best_model.pth``, e.g.
    ``/content/drive/MyDrive/CUB_Team_Models/P5_efficientnet_b0/best_model.pth``.
    ``freeze=True`` returns it frozen (required for captioning).
    """
    if name == "p5_efficientnet_b0":
        encoder = _efficientnet(checkpoint, imagenet)
    elif name == "p4_residual":
        encoder = _p4_residual(checkpoint, model_config)
    else:
        raise ValueError(f"Unknown encoder {name!r}; choose one of {ENCODERS}")
    return encoder.freeze(freeze)
