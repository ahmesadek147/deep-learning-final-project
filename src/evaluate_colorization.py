"""Final test-set evaluation of the colorization U-Net (Milestone 2, Task 2.1).

    python -m src.cli evaluate --task colorization --config configs/colorization_finetune.yaml \
        --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_colorization/unet_effb0_finetune/best_model.pth

What it does, in order:

1. Loads the checkpoint that was chosen on validation (best val PSNR). Nothing
   here looks at test scores to choose anything (course rule: test once).
2. Computes the "average colour" baseline from the *training* split only: the
   mean a and b over every training pixel. Using test colours here would leak
   the answer into the baseline.
3. Runs every method on the same official CUB_test images and scores each
   image with PSNR, MAE and SSIM (``src.metrics_colorization``):

   - ``model``          : the U-Net prediction joined with the true L.
   - ``grayscale``      : a = b = 0, i.e. hand back the input. The most important
                          baseline: the model must beat it to claim it learned colour.
   - ``average_colour`` : the training-set mean a, b on every pixel.

4. Compares the model with each baseline image by image (paired bootstrap 95%
   confidence interval and the share of images where the model wins).
5. Writes ``metrics.json``, ``per_image.csv``, ``results_table.md`` and the
   figures ``best_psnr.png``, ``worst_psnr.png`` (grayscale / predicted /
   original) and ``psnr_gain_over_grayscale.png``.

Every method gets the same true L channel, so the scores differ only by the
predicted colour (a, b): exactly what Task 2.1 asks the model to learn.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.colorization import (
    DEFAULT_MANIFEST,
    ColorizationDataset,
    lab_to_rgb,
    lightness_from_input,
)
from src.final_evaluation_protocol import (
    claim_test_run,
    describe_checkpoint,
    paired_bootstrap,
    save_json,
    utc_timestamp,
    write_results_table,
)
from src.metrics_colorization import mae, psnr, ssim

DEFAULT_OUTPUT_DIR = Path("outputs/evaluation/colorization")
METRICS = ("psnr", "mae", "ssim")
HIGHER_IS_BETTER = {"psnr": True, "mae": False, "ssim": True}

#: A colorizer maps (model input L3, lightness L in [0, 100]) to a/b scaled to [-1, 1].
Colorizer = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


# --------------------------------------------------------------------------
# The methods being compared
# --------------------------------------------------------------------------
def model_colorizer(model: torch.nn.Module, device: torch.device) -> Colorizer:
    """The trained U-Net. Mixed precision on GPU, exactly as during validation."""
    model.eval()

    def colorize(L3: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            return model(L3).float()

    return colorize


def grayscale_colorizer(L3: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Baseline "do nothing": no colour at all (a = b = 0), i.e. the grey input itself."""
    return torch.zeros(L.shape[0], 2, *L.shape[-2:], device=L.device)


def constant_colorizer(mean_ab: torch.Tensor) -> Colorizer:
    """Baseline "average colour": the same (a, b) on every pixel of every image."""

    def colorize(L3: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
        return mean_ab.to(L.device).view(1, 2, 1, 1).expand(L.shape[0], 2, *L.shape[-2:])

    return colorize


@torch.no_grad()
def mean_ab_of(dataset: ColorizationDataset, batch_size: int = 64, num_workers: int = 0) -> torch.Tensor:
    """Mean a and b (scaled to [-1, 1]) over every pixel of ``dataset``; pass the TRAIN split."""
    total, pixels = torch.zeros(2, dtype=torch.float64), 0
    for _, ab in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers):
        total += ab.double().sum(dim=(0, 2, 3))
        pixels += ab.shape[0] * ab.shape[2] * ab.shape[3]
    if pixels == 0:
        raise ValueError("Cannot compute the average colour of an empty dataset.")
    return (total / pixels).float()


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
@torch.no_grad()
def score_methods(dataset: ColorizationDataset, methods: dict[str, Colorizer], device: torch.device,
                  batch_size: int = 32, num_workers: int = 0) -> dict[str, dict[str, np.ndarray]]:
    """Per-image PSNR, MAE and SSIM of every method, on the same images in the same order.

    All methods receive the same true L; the RGB image is rebuilt with
    ``lab_to_rgb(L, ab)``, so only the predicted colour can make scores differ.
    """
    scores = {name: {metric: [] for metric in METRICS} for name in methods}
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    for L3, ab_true in loader:
        L3, ab_true = L3.to(device), ab_true.to(device)
        L = lightness_from_input(L3)
        original = lab_to_rgb(L, ab_true)
        for name, colorize in methods.items():
            predicted = lab_to_rgb(L, colorize(L3, L).clamp(-1.0, 1.0))
            scores[name]["psnr"].append(psnr(predicted, original, reduction="none"))
            scores[name]["mae"].append(mae(predicted, original, reduction="none"))
            scores[name]["ssim"].append(ssim(predicted, original, reduction="none"))
    return {name: {metric: torch.cat(values).numpy() for metric, values in per_metric.items()}
            for name, per_metric in scores.items()}


def summarize(per_image: dict[str, dict[str, np.ndarray]], kinds: dict[str, str]) -> dict:
    """Mean and standard deviation over images for every method and metric."""
    summary = {}
    for name, per_metric in per_image.items():
        row: dict = {"kind": kinds.get(name, "")}
        for metric, values in per_metric.items():
            row[metric] = float(values.mean())
            row[f"{metric}_std"] = float(values.std())
        summary[name] = row
    return summary


def compare_to_model(per_image: dict[str, dict[str, np.ndarray]], model_name: str = "model") -> dict:
    """Paired model-vs-baseline differences (positive PSNR/SSIM and negative MAE = model better)."""
    comparisons = {}
    for name in per_image:
        if name == model_name:
            continue
        comparisons[f"{model_name}_minus_{name}"] = {
            metric: paired_bootstrap(per_image[model_name][metric], per_image[name][metric],
                                     higher_is_better=HIGHER_IS_BETTER[metric])
            for metric in METRICS
        }
    return comparisons


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
@torch.no_grad()
def save_example_grid(dataset: ColorizationDataset, positions: list[int], colorize: Colorizer,
                      device: torch.device, per_image: dict[str, dict[str, np.ndarray]],
                      title: str, path: Path) -> Path:
    """Rows of (grayscale input | model prediction | original) with the PSNR of each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(positions), 3, figsize=(7.5, 2.6 * len(positions)), squeeze=False)
    for row, position in enumerate(positions):
        L3, ab_true = (tensor.unsqueeze(0).to(device) for tensor in dataset[position])
        L = lightness_from_input(L3)
        panels = {
            f"Grayscale  ({per_image['grayscale']['psnr'][position]:.1f} dB)": lab_to_rgb(L, torch.zeros_like(ab_true)),
            f"Predicted  ({per_image['model']['psnr'][position]:.1f} dB)": lab_to_rgb(L, colorize(L3, L).clamp(-1, 1)),
            "Original": lab_to_rgb(L, ab_true),
        }
        for column, (label, image) in enumerate(panels.items()):
            axes[row, column].imshow(image[0].permute(1, 2, 0).cpu().numpy())
            axes[row, column].set_title(label, fontsize=9)
            axes[row, column].axis("off")
        axes[row, 0].text(-0.04, 0.5, f"image #{dataset.indices[position]}", rotation=90, va="center",
                          ha="right", fontsize=8, transform=axes[row, 0].transAxes)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def save_gain_histogram(per_image: dict[str, dict[str, np.ndarray]], path: Path) -> Path:
    """How often, and by how much, the model beats the grayscale input (PSNR, per image)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gain = per_image["model"]["psnr"] - per_image["grayscale"]["psnr"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.hist(gain, bins=60, color="tab:blue", alpha=0.85)
    ax.axvline(0.0, color="black", linewidth=1)
    ax.axvline(float(gain.mean()), color="tab:red", linestyle="--", linewidth=1,
               label=f"mean {gain.mean():+.2f} dB")
    ax.set_xlabel("PSNR(model) - PSNR(grayscale) per test image (dB)")
    ax.set_ylabel("images")
    ax.set_title(f"Model better on {100 * (gain > 0).mean():.1f}% of {gain.size} test images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def save_per_image_csv(dataset: ColorizationDataset, per_image: dict[str, dict[str, np.ndarray]],
                       path: Path) -> Path:
    columns = [f"{name}_{metric}" for name in per_image for metric in METRICS]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["test_index", *columns])
        for position, index in enumerate(dataset.indices):
            writer.writerow([index, *(f"{per_image[name][metric][position]:.6f}"
                                      for name in per_image for metric in METRICS)])
    return path


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def _device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def evaluate_colorization(config: dict, checkpoint: str | Path, output_dir: str | Path = DEFAULT_OUTPUT_DIR,
                          device: str = "auto", force: bool = False, max_samples: int | None = None,
                          n_examples: int = 6, split: str = "test",
                          test_dataset: ColorizationDataset | None = None,
                          train_dataset: ColorizationDataset | None = None) -> dict:
    """Evaluate one validation-selected checkpoint on the official test split, once.

    ``split="val"`` runs the identical pipeline on the validation split into
    ``<output_dir>_val_smoke``: use it to check the code (e.g. with
    ``max_samples=32``) without spending the single test run.
    ``test_dataset`` / ``train_dataset`` can be passed in (the tests use small
    synthetic ones); otherwise they are built from CUB like during training.
    Returns the content of ``metrics.json``.
    """
    from src.training.train_colorization import load_colorization_model

    if split not in {"test", "val"}:
        raise ValueError(f"split must be 'test' or 'val', got {split!r}")
    if split == "test":
        output_dir = claim_test_run(output_dir, force=force)
    else:
        output_dir = Path(f"{output_dir}_val_smoke")
        output_dir.mkdir(parents=True, exist_ok=True)
    target = _device(device)
    data = (config or {}).get("data", {})
    image_size = int(data.get("image_size", 224))
    eval_resize = data.get("eval_resize", "squash")
    batch_size = int(data.get("batch_size", 32))
    workers = int(data.get("num_workers", 0))
    common = {"image_size": image_size, "eval_resize": eval_resize, "augment": False,
              "manifest_path": data.get("split_manifest", DEFAULT_MANIFEST)}

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = load_colorization_model(checkpoint, target)
    if train_dataset is None:
        train_dataset = ColorizationDataset("train", **common)
    if test_dataset is None:
        test_dataset = ColorizationDataset(split, max_samples=max_samples, **common)

    print(f"Average colour baseline: mean a/b over {len(train_dataset)} TRAINING images ...")
    mean_ab = mean_ab_of(train_dataset, batch_size=batch_size, num_workers=workers)
    methods = {"model": model_colorizer(model, target), "grayscale": grayscale_colorizer,
               "average_colour": constant_colorizer(mean_ab)}
    encoder_name = payload.get("metadata", {}).get("encoder_name", "unknown")
    kinds = {"model": f"ours (U-Net on the {encoder_name} encoder)", "grayscale": "baseline: a=b=0",
             "average_colour": "baseline: train mean a,b"}

    print(f"Scoring {len(methods)} methods on {len(test_dataset)} {split} images ...")
    per_image = score_methods(test_dataset, methods, target, batch_size=batch_size, num_workers=workers)

    order = np.argsort(per_image["model"]["psnr"])
    n = min(n_examples, len(order))
    figures = {
        "best_psnr": save_example_grid(test_dataset, order[::-1][:n].tolist(), methods["model"], target,
                                       per_image, f"Highest model PSNR on CUB {split}", output_dir / "best_psnr.png"),
        "worst_psnr": save_example_grid(test_dataset, order[:n].tolist(), methods["model"], target,
                                        per_image, f"Lowest model PSNR on CUB {split}", output_dir / "worst_psnr.png"),
        "psnr_gain": save_gain_histogram(per_image, output_dir / "psnr_gain_over_grayscale.png"),
    }
    per_image_csv = save_per_image_csv(test_dataset, per_image, output_dir / "per_image.csv")

    result = {
        "task": "colorization",
        "evaluated_at": utc_timestamp(),
        "split": ("Multimodal-Fatima/CUB_test (official test split, used once)" if split == "test"
                  else "validation (pipeline check only, not a reported result)"),
        "n_images": len(test_dataset),
        "skipped_grayscale_images": list(getattr(test_dataset, "skipped_grayscale", [])),
        "image_size": image_size,
        "eval_resize": eval_resize,
        "checkpoint": describe_checkpoint(checkpoint, payload),
        "average_colour_ab_from_train": [float(v) for v in mean_ab],
        "methods": summarize(per_image, kinds),
        "paired_comparisons": compare_to_model(per_image),
        "output_dir": str(output_dir),
        "files": {"per_image": str(per_image_csv), **{k: str(v) for k, v in figures.items()}},
    }
    save_json(result, output_dir / "metrics.json")
    write_results_table(output_dir, METRICS, f"Colorization on CUB {split} (mean over images)", HIGHER_IS_BETTER)
    _print_summary(result)
    return result


def _print_summary(result: dict) -> None:
    print(f"\n{'method':<16}{'PSNR dB':>10}{'MAE':>10}{'SSIM':>10}")
    for name, row in result["methods"].items():
        print(f"{name:<16}{row['psnr']:>10.3f}{row['mae']:>10.4f}{row['ssim']:>10.4f}")
    gain = result["paired_comparisons"]["model_minus_grayscale"]["psnr"]
    print(f"\nModel - grayscale: {gain['mean_difference']:+.3f} dB "
          f"(95% CI {gain['ci95'][0]:+.3f} to {gain['ci95'][1]:+.3f}); "
          f"model better on {100 * gain['a_better_fraction']:.1f}% of images.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the colorization model on CUB test, once.")
    parser.add_argument("--config", type=Path, default=Path("configs/colorization_finetune.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split", choices=["test", "val"], default="test",
                        help="'val' checks the pipeline without using the test set.")
    parser.add_argument("--max-samples", type=int, help="Debug only: score the first N images.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing result (crash re-runs only).")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    evaluate_colorization(config, args.checkpoint, args.output_dir, args.device, args.force, args.max_samples,
                          split=args.split)


if __name__ == "__main__":
    main()
