"""Colorization data for Milestone 2 (Task 2.1).

The dataset turns every CUB colour photo into one training pair:

    input  = the lightness channel L of the photo, shown to the encoder as a
             3-channel grey image normalised exactly like Milestone 1
    target = the two colour channels a, b of the photo, scaled to [-1, 1]

Why Lab: L already holds the brightness and every edge, so the model only has
to guess colour (2 numbers per pixel instead of 3). Rebuilding an RGB image is
``lab_to_rgb(L, predicted_ab)``, so the output is as sharp as the input.

Design choices (explain these in the report):

- Colour conversion uses ``kornia.color`` (CIE Lab, D65 white, sRGB). It runs
  on torch tensors, on CPU or GPU, batched, and is differentiable, so the same
  functions serve the dataset, the model, the metrics and the figures.
- a and b are divided by ``AB_SCALE = 110``. Every sRGB colour has a in
  [-86.2, 98.2] and b in [-107.9, 94.5], so the target always lies in
  [-1, 1] and matches a ``tanh`` output layer.
- The grey input is the RGB image with the colour removed (L kept, a = b = 0),
  converted back to sRGB. Its three channels are equal, and its pixel values
  follow the same sRGB curve as the colour photos the encoder was trained on,
  so the Milestone 1 ImageNet normalisation fits it unchanged. (Using L / 100
  directly would be a different, non-sRGB brightness curve.)
- Training augmentation is geometric only: the Milestone 1 RandomResizedCrop
  (scale 0.6-1.0) and a horizontal flip. No colour jitter: it would change
  the target colours. The crop and flip are applied to the colour photo
  *before* the split into L and ab, so input and target always line up.
- Photos that are not colour (mode "L", "LA", "1", "I", "F"; 4 in CUB_train
  according to the Milestone 1 audit) are skipped: they have no colour to
  learn. The check reads only the image header, so it is fast.

Quick start::

    from src.data.colorization import get_colorization_dataloaders
    train_loader, val_loader = get_colorization_dataloaders(batch_size=32)
    L3, ab = next(iter(train_loader))   # (B, 3, 224, 224), (B, 2, 224, 224)

Example figure (needs the dataset download from Hugging Face)::

    python -m src.data.colorization --figure outputs/colorization/example_pairs.png
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Sequence

import kornia.color
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.augmentation import CENTER_CROP_RATIO, IMAGENET_MEAN, IMAGENET_STD

TRAIN_DATASET = "Multimodal-Fatima/CUB_train"
TEST_DATASET = "Multimodal-Fatima/CUB_test"
DEFAULT_MANIFEST = Path("outputs/splits/cub_train_val_v2_seed42.json")

L_SCALE = 100.0  # L is in [0, 100]
AB_SCALE = 110.0  # a, b are within about [-108, 98] for every sRGB colour
GRAYSCALE_MODES = frozenset({"1", "L", "LA", "I", "I;16", "F", "P;L"})

_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)
_SPLIT_ALIASES = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}


# --------------------------------------------------------------------------
# Colour-space helpers (work on (3, H, W) or (B, 3, H, W) tensors)
# --------------------------------------------------------------------------
def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """sRGB in [0, 1] -> Lab with L in [0, 100] and a, b in about [-110, 110]."""
    return kornia.color.rgb_to_lab(rgb.float().clamp(0.0, 1.0))


def lab_to_rgb_raw(lab: torch.Tensor) -> torch.Tensor:
    """Unscaled Lab (L in [0, 100], a/b in Lab units) -> sRGB in [0, 1]."""
    return kornia.color.lab_to_rgb(lab.float(), clip=True)


def split_lab(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """sRGB in [0, 1] -> (L in [0, 100] with 1 channel, ab scaled to [-1, 1])."""
    lab = rgb_to_lab(rgb)
    return lab[..., :1, :, :], lab[..., 1:, :, :] / AB_SCALE


def lab_to_rgb(L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """Rebuild sRGB in [0, 1] from L in [0, 100] and ab scaled to [-1, 1].

    This is the function to use on model outputs: ``lab_to_rgb(L, model(x))``.
    Shapes: L is (1, H, W) or (B, 1, H, W); ab is (2, H, W) or (B, 2, H, W).
    Colours outside the sRGB gamut are clipped to [0, 1].
    """
    if L.shape[-3] != 1 or ab.shape[-3] != 2:
        raise ValueError(f"Expected L with 1 channel and ab with 2, got {tuple(L.shape)} and {tuple(ab.shape)}")
    lab = torch.cat([L.float(), ab.float() * AB_SCALE], dim=-3)
    return lab_to_rgb_raw(lab).clamp(0.0, 1.0)


def gray_rgb_from_lightness(L: torch.Tensor) -> torch.Tensor:
    """L in [0, 100] (1 channel) -> the matching 3-channel grey sRGB image.

    Lab with a = b = 0 is neutral grey; the three channels differ only by
    float rounding (~1e-4), so their mean is repeated to make them exactly equal.
    """
    rgb = lab_to_rgb(L, torch.zeros_like(L).repeat_interleave(2, dim=-3))
    return rgb.mean(dim=-3, keepdim=True).repeat_interleave(3, dim=-3)


def normalize_input(gray_rgb: torch.Tensor) -> torch.Tensor:
    """Apply the Milestone 1 ImageNet normalisation to a [0, 1] RGB tensor."""
    mean, std = _MEAN.to(gray_rgb.device), _STD.to(gray_rgb.device)
    return (gray_rgb - mean) / std


def lightness_from_input(L3: torch.Tensor) -> torch.Tensor:
    """Undo ``normalize_input``: model input (B, 3, H, W) -> L in [0, 100], (B, 1, H, W).

    Use this when only the model input is at hand, e.g. to rebuild the RGB
    prediction: ``lab_to_rgb(lightness_from_input(L3), model(L3))``.
    """
    mean, std = _MEAN.to(L3.device), _STD.to(L3.device)
    gray = (L3 * std + mean).clamp(0.0, 1.0)
    return rgb_to_lab(gray)[..., :1, :, :]


def make_pair(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """sRGB in [0, 1] (3, H, W) -> (L3 model input (3, H, W), ab target (2, H, W))."""
    L, ab = split_lab(rgb)
    return normalize_input(gray_rgb_from_lightness(L)), ab


# --------------------------------------------------------------------------
# Transforms (geometry only; colours are never changed)
# --------------------------------------------------------------------------
def build_colorization_transform(train: bool, image_size: int = 224,
                                 crop_scale: tuple[float, float] = (0.6, 1.0),
                                 flip_p: float = 0.5, eval_resize: str = "squash") -> transforms.Compose:
    """PIL image -> RGB tensor in [0, 1]. Train: random crop + flip. Eval: deterministic."""
    if train:
        ops = [transforms.RandomResizedCrop(image_size, scale=tuple(crop_scale)),
               transforms.RandomHorizontalFlip(flip_p)]
    elif eval_resize == "squash":
        ops = [transforms.Resize((image_size, image_size))]
    elif eval_resize == "center_crop":
        ops = [transforms.Resize(int(round(image_size / CENTER_CROP_RATIO))), transforms.CenterCrop(image_size)]
    else:
        raise ValueError(f"eval_resize must be 'squash' or 'center_crop', got {eval_resize!r}")
    return transforms.Compose([*ops, transforms.ToTensor()])


# --------------------------------------------------------------------------
# Selecting the images of a split
# --------------------------------------------------------------------------
def _image_mode(record_image) -> str:
    """Mode of an image without decoding its pixels (works on decoded or raw records)."""
    if isinstance(record_image, Image.Image):
        return record_image.mode
    if isinstance(record_image, dict):
        if record_image.get("bytes") is not None:
            with Image.open(io.BytesIO(record_image["bytes"])) as image:
                return image.mode
        if record_image.get("path"):
            with Image.open(record_image["path"]) as image:
                return image.mode
    raise TypeError(f"Cannot read the image mode of {type(record_image)!r}")


def find_grayscale_indices(hf_dataset, indices: Sequence[int] | None = None) -> list[int]:
    """Indices of images stored without colour (header check only, no pixel decode)."""
    raw = hf_dataset
    if hasattr(hf_dataset, "cast_column"):
        from datasets import Image as HFImage
        raw = hf_dataset.cast_column("image", HFImage(decode=False))
    candidates = range(len(raw)) if indices is None else indices
    return [int(i) for i in candidates if _image_mode(raw[int(i)]["image"]) in GRAYSCALE_MODES]


def manifest_indices(manifest: dict, split: str, dataset_size: int | None = None) -> list[int]:
    """Row indices of one manifest split ('train' or 'validation'), in manifest order."""
    if dataset_size is not None and manifest.get("total_samples") != dataset_size:
        raise ValueError(f"Manifest has {manifest.get('total_samples')} samples, dataset has {dataset_size}.")
    rows = [int(row["index"]) for row in manifest["samples"] if row["split"] == split]
    if not rows:
        raise ValueError(f"Manifest has no rows for split {split!r}.")
    return rows


class ColorizationDataset(Dataset):
    """(L3, ab) pairs for one split of CUB.

    ``ds = ColorizationDataset(split="train")`` gives ``L3, ab = ds[i]`` with
    shapes (3, H, W) and (2, H, W). ``split`` is 'train', 'val' (or
    'validation') or 'test'. Train and val come from CUB_train through the v2
    split manifest; test is the official CUB_test.

    ``hf_dataset`` and ``manifest`` can be passed in directly (tests do this);
    otherwise they are loaded from Hugging Face and ``manifest_path``.
    """

    def __init__(self, split: str = "train", image_size: int = 224, *, hf_dataset=None,
                 manifest: dict | None = None, manifest_path: str | Path = DEFAULT_MANIFEST,
                 skip_grayscale: bool = True, augment: bool | None = None, eval_resize: str = "squash",
                 crop_scale: tuple[float, float] = (0.6, 1.0), max_samples: int | None = None):
        if split not in _SPLIT_ALIASES:
            raise ValueError(f"split must be one of {sorted(_SPLIT_ALIASES)}, got {split!r}")
        self.split = _SPLIT_ALIASES[split]
        self.image_size = image_size
        if hf_dataset is None:
            from datasets import load_dataset
            hf_dataset = (load_dataset(TEST_DATASET, split="test") if self.split == "test"
                          else load_dataset(TRAIN_DATASET, split="train"))
        self.hf_dataset = hf_dataset

        if self.split == "test":
            indices = list(range(len(hf_dataset)))
        else:
            if manifest is None:
                manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            indices = manifest_indices(manifest, self.split, len(hf_dataset))

        self.skipped_grayscale: list[int] = []
        if skip_grayscale:
            gray = set(find_grayscale_indices(hf_dataset, indices))
            self.skipped_grayscale = [i for i in indices if i in gray]
            indices = [i for i in indices if i not in gray]
        if max_samples is not None:
            indices = indices[:max_samples]
        self.indices = indices

        train = (self.split == "train") if augment is None else augment
        self.transform = build_colorization_transform(train, image_size, crop_scale=crop_scale,
                                                      eval_resize=eval_resize)

    def __len__(self) -> int:
        return len(self.indices)

    def load_rgb(self, i: int) -> torch.Tensor:
        """The i-th photo as an RGB tensor in [0, 1] after this split's transform."""
        image = self.hf_dataset[self.indices[i]]["image"]
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.transform(image)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return make_pair(self.load_rgb(i))


def get_colorization_dataloaders(batch_size: int = 32, image_size: int = 224, num_workers: int = 0,
                                 pin_memory: bool = False, include_test: bool = False,
                                 **dataset_kwargs) -> tuple[DataLoader, ...]:
    """(train_loader, val_loader), plus test_loader when ``include_test`` is True.

    Only load the test split for the final evaluation, after the model is chosen.
    """
    def loader(split: str, shuffle: bool) -> DataLoader:
        ds = ColorizationDataset(split, image_size, **dataset_kwargs)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                          pin_memory=pin_memory, drop_last=False)

    loaders = [loader("train", True), loader("val", False)]
    if include_test:
        loaders.append(loader("test", False))
    return tuple(loaders)


# --------------------------------------------------------------------------
# Example figure: grayscale input | colour target
# --------------------------------------------------------------------------
def save_example_pairs(dataset: ColorizationDataset, path: str | Path, n: int = 8,
                       seed: int = 42) -> Path:
    """Save n (grayscale input | colour target) pairs, rebuilt from (L3, ab)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n, len(dataset))
    generator = torch.Generator().manual_seed(seed)
    picks = torch.randperm(len(dataset), generator=generator)[:n].tolist()
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.8), squeeze=False)
    for column, i in enumerate(picks):
        L3, ab = dataset[i]
        L = lightness_from_input(L3)
        panels = (gray_rgb_from_lightness(L), lab_to_rgb(L, ab))
        for row, (panel, title) in enumerate(zip(panels, ("Input (L)", "Target (L + ab)"))):
            axes[row, column].imshow(panel.permute(1, 2, 0).numpy())
            axes[row, column].axis("off")
            if column == 0:
                axes[row, column].set_title(title, fontsize=9, loc="left")
    fig.suptitle(f"Colorization pairs, CUB {dataset.split} split ({len(dataset)} images, "
                 f"{len(dataset.skipped_grayscale)} grayscale skipped)", fontsize=10)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Colorization data checks for Milestone 2.")
    parser.add_argument("--figure", type=Path, default=Path("outputs/colorization/example_pairs.png"))
    parser.add_argument("--split", default="train", choices=sorted(_SPLIT_ALIASES))
    parser.add_argument("--n", type=int, default=8)
    args = parser.parse_args()

    dataset = ColorizationDataset(args.split, augment=False)
    L3, ab = dataset[0]
    print(f"{dataset.split}: {len(dataset)} pairs; L3 {tuple(L3.shape)}, ab {tuple(ab.shape)}, "
          f"ab range [{ab.min():.3f}, {ab.max():.3f}]")
    print(f"Skipped grayscale rows (dataset index): {dataset.skipped_grayscale}")
    print(f"Saved {save_example_pairs(dataset, args.figure, n=args.n)}")


if __name__ == "__main__":
    main()
