"""Colorization metrics for Milestone 2 (Task 2.1).

All functions take RGB images in [0, 1] as tensors (or numpy arrays) with
shape (3, H, W) or (B, 3, H, W), i.e. after ``lab_to_rgb``. Scores are
computed per image and then averaged over images, which is how colorization
papers report them.

- ``mae``  : mean absolute error per pixel and channel, in [0, 1]. Lower is better.
- ``psnr`` : peak signal-to-noise ratio in dB, ``10 * log10(1 / MSE)``. Higher is better.
- ``ssim`` : structural similarity in [-1, 1] (11x11 Gaussian window). Higher is better.

Use ``reduction="none"`` to get one score per image, e.g. to pick the best
and worst examples for figures. See docs/M2_METRICS.md for how to read them.
"""
from __future__ import annotations

import math

import numpy as np
import torch

__all__ = ["mae", "psnr", "ssim", "colorization_metrics", "MAX_PSNR"]

# PSNR of two identical images is infinite. ``psnr`` reports it as +inf for
# one image; MAX_PSNR is offered as a cap for averages and plots.
MAX_PSNR = 100.0


def _as_batch(images) -> torch.Tensor:
    tensor = torch.as_tensor(np.asarray(images) if not torch.is_tensor(images) else images)
    tensor = tensor.detach().float().cpu()
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4:
        raise ValueError(f"Expected (3, H, W) or (B, 3, H, W) images, got shape {tuple(tensor.shape)}")
    return tensor


def _pair(pred, target) -> tuple[torch.Tensor, torch.Tensor]:
    pred, target = _as_batch(pred), _as_batch(target)
    if pred.shape != target.shape:
        raise ValueError(f"pred and target shapes differ: {tuple(pred.shape)} vs {tuple(target.shape)}")
    if pred.min() < -1e-6 or pred.max() > 1 + 1e-6 or target.min() < -1e-6 or target.max() > 1 + 1e-6:
        raise ValueError("Images must be RGB in [0, 1]; convert with lab_to_rgb first.")
    return pred, target


def _reduce(values: torch.Tensor, reduction: str):
    if reduction == "none":
        return values
    if reduction == "mean":
        return float(values.mean())
    raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")


def mae(pred, target, reduction: str = "mean"):
    """Mean absolute error per image (RGB in [0, 1]); averaged over images by default."""
    pred, target = _pair(pred, target)
    return _reduce((pred - target).abs().flatten(1).mean(dim=1), reduction)


def psnr(pred, target, data_range: float = 1.0, reduction: str = "mean", cap: float | None = MAX_PSNR):
    """PSNR in dB per image; averaged over images by default.

    An image identical to its target has MSE 0 and infinite PSNR. With the
    default ``cap`` such an image counts as ``MAX_PSNR`` (100 dB) so the mean
    stays finite; pass ``cap=None`` to get +inf instead.
    """
    pred, target = _pair(pred, target)
    mse = (pred - target).pow(2).flatten(1).mean(dim=1).double()
    values = 10.0 * torch.log10(data_range ** 2 / mse)  # mse == 0 -> +inf
    if cap is not None:
        values = values.clamp(max=cap)
    return _reduce(values.float(), reduction)


def ssim(pred, target, window_size: int = 11, reduction: str = "mean"):
    """Structural similarity per image (mean over channels and pixels)."""
    import kornia.metrics

    pred, target = _pair(pred, target)
    ssim_map = kornia.metrics.ssim(pred, target, window_size=window_size, max_val=1.0, padding="valid")
    return _reduce(ssim_map.flatten(1).mean(dim=1), reduction)


def colorization_metrics(pred, target, include_ssim: bool = True) -> dict[str, float]:
    """All colorization metrics as one dict, ready for MLflow or metrics.json."""
    scores = {"psnr": psnr(pred, target), "mae": mae(pred, target)}
    if include_ssim:
        scores["ssim"] = ssim(pred, target)
    return {key: (value if math.isfinite(value) else MAX_PSNR) for key, value in scores.items()}
