"""Zhang et al. (ECCV 2016) colorization on our CUB test split, scored with our metrics.

Published numbers come from other datasets, other resolutions and other
metric code, so they cannot be compared with ours. Running the released model
on exactly our test images, our 224x224 geometry, our L channel and our
``src.metrics_colorization`` functions makes the comparison fair.

Setup on Colab (the code and weights are public; weights download on first use)::

    !git clone https://github.com/richzhang/colorization /content/zhang_colorization
    !python -m src.benchmarks.zhang_colorization --repo-dir /content/zhang_colorization

How the model is used:

- Zhang's network takes the L channel at 256x256 (raw L in [0, 100]) and
  returns a and b in Lab units. Our L (224x224) is resized to 256, the output
  is resized back to 224 and divided by ``AB_SCALE`` so it is on the same
  [-1, 1] scale as our U-Net. The true L is kept, like for every method.
- ECCV16 was trained on ImageNet only and has never been tuned on CUB; ours was
  trained on CUB. The comparison answers "does a CUB-specific model beat a
  strong general-purpose colorizer on birds?", not "which method is better".
- ImageNet contains some bird photos that also appear in CUB, which can favour
  ImageNet-trained models slightly (this affects our encoder too).

If our own ``per_image.csv`` exists in the same folder, our model is also
compared with Zhang image by image (paired bootstrap).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.data.colorization import AB_SCALE, DEFAULT_MANIFEST, ColorizationDataset
from src.evaluate_colorization import (
    DEFAULT_OUTPUT_DIR,
    HIGHER_IS_BETTER,
    METRICS,
    Colorizer,
    score_methods,
    summarize,
)
from src.final_evaluation_protocol import (
    claim_test_run,
    paired_bootstrap,
    save_json,
    utc_timestamp,
    write_results_table,
)

ZHANG_INPUT_SIZE = 256
VARIANTS = ("eccv16", "siggraph17")


def load_zhang_model(variant: str = "eccv16", repo_dir: str | Path | None = None,
                     pretrained: bool = True) -> torch.nn.Module:
    """Import ``colorizers`` from a clone of github.com/richzhang/colorization and build the model."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if repo_dir is not None:
        sys.path.insert(0, str(Path(repo_dir).resolve()))
    try:
        import colorizers
    except ImportError as error:
        raise ImportError(
            "Zhang et al.'s code is not importable. Clone it first: "
            "git clone https://github.com/richzhang/colorization /content/zhang_colorization "
            "and pass --repo-dir /content/zhang_colorization"
        ) from error
    return getattr(colorizers, variant)(pretrained=pretrained).eval()


def zhang_colorizer(model: torch.nn.Module) -> Colorizer:
    """Wrap Zhang's network as a Colorizer: (L3, L) -> a/b scaled to [-1, 1] at L's size."""

    def colorize(L3: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
        L_in = F.interpolate(L, size=(ZHANG_INPUT_SIZE, ZHANG_INPUT_SIZE), mode="bilinear",
                             align_corners=False)
        ab = model(L_in.float())  # (B, 2, H', W') in Lab units
        ab = F.interpolate(ab, size=L.shape[-2:], mode="bilinear", align_corners=False)
        return ab / AB_SCALE

    return colorize


def _read_per_image_csv(path: Path) -> dict[int, dict[str, float]]:
    with path.open(encoding="utf-8") as handle:
        return {int(row["test_index"]): {k: float(v) for k, v in row.items() if k != "test_index"}
                for row in csv.DictReader(handle)}


def paired_with_our_model(output_dir: Path, dataset: ColorizationDataset, scores: dict[str, np.ndarray],
                          name: str) -> dict | None:
    """Our model vs Zhang on the same images, if our per-image scores are already in ``output_dir``."""
    ours_path = output_dir / "per_image.csv"
    if not ours_path.is_file():
        return None
    ours = _read_per_image_csv(ours_path)
    shared = [position for position, index in enumerate(dataset.indices) if index in ours]
    if not shared:
        return None
    comparison = {metric: paired_bootstrap([ours[dataset.indices[p]][f"model_{metric}"] for p in shared],
                                           scores[metric][shared], higher_is_better=HIGHER_IS_BETTER[metric])
                  for metric in METRICS}
    comparison["note"] = f"positive psnr/ssim (negative mae) = our model better than {name}"
    return comparison


def run_zhang_benchmark(config: dict, output_dir: str | Path = DEFAULT_OUTPUT_DIR, variant: str = "eccv16",
                        repo_dir: str | Path | None = None, device: str = "auto", force: bool = False,
                        max_samples: int | None = None, model: torch.nn.Module | None = None,
                        test_dataset: ColorizationDataset | None = None) -> dict:
    """Score Zhang et al.'s released model on our test split; writes ``open_source_zhang_<variant>.json``."""
    name = f"zhang_{variant}"
    result_file = f"open_source_{name}.json"
    output_dir = claim_test_run(output_dir, result_file=result_file, force=force)
    target = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                          else ("cpu" if device == "auto" else device))
    data = (config or {}).get("data", {})
    if test_dataset is None:
        test_dataset = ColorizationDataset("test", image_size=int(data.get("image_size", 224)),
                                           eval_resize=data.get("eval_resize", "squash"), augment=False,
                                           manifest_path=data.get("split_manifest", DEFAULT_MANIFEST),
                                           max_samples=max_samples)
    model = (model or load_zhang_model(variant, repo_dir)).to(target).eval()

    per_image = score_methods(test_dataset, {name: zhang_colorizer(model)}, target,
                              batch_size=int(data.get("batch_size", 32)),
                              num_workers=int(data.get("num_workers", 0)))
    kind = f"open source: Zhang et al. {variant.upper()} (ImageNet-trained, zero-shot on CUB)"
    result = {
        "task": "colorization",
        "evaluated_at": utc_timestamp(),
        "split": "Multimodal-Fatima/CUB_test (official test split)",
        "n_images": len(test_dataset),
        "protocol": "our 224x224 eval images and true L; L resized to 256 for the network, a/b resized back",
        "methods": summarize(per_image, {name: kind}),
        "paired_comparisons": {f"model_minus_{name}": paired_with_our_model(output_dir, test_dataset,
                                                                            per_image[name], name)},
    }
    save_json(result, output_dir / result_file)
    write_results_table(output_dir, METRICS, "Colorization on CUB test (mean over images)", HIGHER_IS_BETTER)
    row = result["methods"][name]
    print(f"{name}: PSNR {row['psnr']:.3f} dB | MAE {row['mae']:.4f} | SSIM {row['ssim']:.4f} "
          f"on {len(test_dataset)} test images")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Zhang et al. colorization on our CUB test split.")
    parser.add_argument("--config", type=Path, default=Path("configs/colorization_finetune.yaml"))
    parser.add_argument("--repo-dir", type=Path, default=Path("/content/zhang_colorization"))
    parser.add_argument("--variant", choices=VARIANTS, default="eccv16")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    run_zhang_benchmark(config, args.output_dir, args.variant, args.repo_dir, args.device, args.force,
                        args.max_samples)


if __name__ == "__main__":
    main()
