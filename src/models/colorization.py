"""Colorization U-Net for Milestone 2 (Task 2.1).

    model = ColorizationUNet(build_encoder("p5_efficientnet_b0", checkpoint))
    ab = model(L3)            # (B, 3, 224, 224) -> (B, 2, 224, 224) in [-1, 1]

How it works:

1. The encoder (Milestone 1 classifier without its head) turns the grey input
   into feature maps at several resolutions, e.g. 112, 56, 28, 14, 7 pixels.
2. The decoder starts from the deepest map (7x7, most semantic: "this is a
   cardinal") and upsamples step by step. At each step it concatenates the
   encoder map of the same size (skip connection: edges and textures) and
   applies two 3x3 conv + BatchNorm + ReLU.
3. A last step upsamples to the input size and joins the grey input itself,
   so colour edges line up with the real edges at full resolution.
4. A 1x1 convolution gives 2 channels (a, b), squashed by tanh to [-1, 1],
   the same scale as ``ColorizationDataset`` targets.

The decoder is built from ``encoder.channels``, so the same class works for
the EfficientNet-B0 and the P4 scratch encoder (different channels and sizes).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from src.models.encoder_adapter import FeatureEncoder, build_encoder

DEFAULT_DECODER_CHANNELS = (256, 128, 64, 32)


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UpBlock(nn.Module):
    """Upsample to the skip's size, concatenate the skip, two convolutions."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = _conv_block(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ColorizationUNet(nn.Module):
    def __init__(self, encoder: FeatureEncoder, decoder_channels: Sequence[int] | None = None,
                 head_channels: int = 32, out_channels: int = 2):
        super().__init__()
        self.encoder = encoder
        skips = list(reversed(encoder.channels[:-1]))  # deep -> shallow
        if decoder_channels is None:
            decoder_channels = DEFAULT_DECODER_CHANNELS
        decoder_channels = list(decoder_channels)
        if len(decoder_channels) < len(skips):  # extend by halving, minimum 16
            while len(decoder_channels) < len(skips):
                decoder_channels.append(max(16, decoder_channels[-1] // 2))
        decoder_channels = decoder_channels[:len(skips)]
        self.decoder_channels = decoder_channels

        blocks, in_channels = [], encoder.channels[-1]
        for skip_channels, width in zip(skips, decoder_channels):
            blocks.append(UpBlock(in_channels, skip_channels, width))
            in_channels = width
        self.up_blocks = nn.ModuleList(blocks)
        # Full-resolution step: join one channel of the (grey) input.
        self.full_res = UpBlock(in_channels, 1, head_channels)
        self.head = nn.Conv2d(head_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        y = features[-1]
        for block, skip in zip(self.up_blocks, reversed(features[:-1])):
            y = block(y, skip)
        y = self.full_res(y, x[:, :1])  # the 3 input channels are equal; one is enough
        return torch.tanh(self.head(y))

    def encoder_parameters(self):
        return self.encoder.parameters()

    def decoder_parameters(self):
        encoder_ids = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in encoder_ids]

    def count_parameters(self) -> dict[str, int]:
        encoder = sum(p.numel() for p in self.encoder.parameters())
        decoder = sum(p.numel() for p in self.decoder_parameters())
        return {"encoder": encoder, "decoder": decoder, "total": encoder + decoder}


def build_colorization_model(encoder_name: str = "p5_efficientnet_b0", encoder_checkpoint=None,
                             decoder_channels: Sequence[int] | None = None, head_channels: int = 32,
                             freeze_encoder: bool = True, imagenet: bool = False,
                             encoder_model_config: dict | None = None) -> ColorizationUNet:
    """Encoder from Milestone 1 + new U-Net decoder (encoder frozen by default)."""
    encoder = build_encoder(encoder_name, encoder_checkpoint, imagenet=imagenet,
                            model_config=encoder_model_config, freeze=freeze_encoder)
    return ColorizationUNet(encoder, decoder_channels=decoder_channels, head_channels=head_channels)
