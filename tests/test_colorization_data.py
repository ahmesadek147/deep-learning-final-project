"""Milestone 2 colorization data tests. They run offline on a small synthetic
CUB-like dataset, so they need no download and no GPU."""
import numpy as np
import pytest
import torch
from datasets import Dataset, Features, Image as HFImage, Value
from PIL import Image

from src.data.colorization import (AB_SCALE, ColorizationDataset, gray_rgb_from_lightness, lab_to_rgb,
                                   lightness_from_input, make_pair, manifest_indices, rgb_to_lab,
                                   save_example_pairs, split_lab)


# --------------------------------------------------------------------------
# Colour conversion
# --------------------------------------------------------------------------
def test_rgb_lab_rgb_round_trip_is_lossless():
    rgb = torch.rand(4, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    L, ab = split_lab(rgb)
    assert (lab_to_rgb(L, ab) - rgb).abs().max() < 1 / 255  # under one 8-bit level


def test_round_trip_on_every_8bit_corner_and_pure_colours():
    corners = torch.tensor([[r, g, b] for r in (0, 1) for g in (0, 1) for b in (0, 1)], dtype=torch.float32)
    rgb = corners.T.reshape(3, 8, 1)
    L, ab = split_lab(rgb)
    assert (lab_to_rgb(L, ab) - rgb).abs().max() < 1 / 255


def test_lab_ranges_cover_the_whole_srgb_gamut():
    grid = torch.linspace(0, 1, 17)
    r, g, b = torch.meshgrid(grid, grid, grid, indexing="ij")
    rgb = torch.stack([r, g, b]).reshape(3, -1, 1)
    L, ab = split_lab(rgb)
    assert L.min() >= -1e-3 and L.max() <= 100 + 1e-3
    assert ab.abs().max() <= 1.0  # AB_SCALE keeps every sRGB colour inside tanh's range
    assert ab.abs().max() > 0.9   # ...without wasting much of it


def test_gray_input_has_equal_channels_and_same_lightness():
    rgb = torch.rand(3, 16, 16, generator=torch.Generator().manual_seed(1))
    L, _ = split_lab(rgb)
    gray = gray_rgb_from_lightness(L)
    assert torch.allclose(gray[0], gray[1], atol=1e-5) and torch.allclose(gray[1], gray[2], atol=1e-5)
    assert torch.allclose(rgb_to_lab(gray)[:1], L, atol=0.05)


def test_model_input_can_be_turned_back_into_lightness():
    rgb = torch.rand(2, 3, 16, 16, generator=torch.Generator().manual_seed(2))
    L, ab = split_lab(rgb)
    L3, ab_target = make_pair(rgb[0])
    assert torch.allclose(ab_target, ab[0])
    assert torch.allclose(lightness_from_input(L3.unsqueeze(0))[0], L[0], atol=0.05)
    rebuilt = lab_to_rgb(lightness_from_input(L3.unsqueeze(0)), ab_target.unsqueeze(0))[0]
    assert (rebuilt - rgb[0]).abs().max() < 2 / 255


def test_gray_image_has_zero_ab_and_lab_to_rgb_checks_shapes():
    gray = torch.full((3, 4, 4), 0.5)
    _, ab = split_lab(gray)
    assert ab.abs().max() < 1e-3
    with pytest.raises(ValueError):
        lab_to_rgb(torch.zeros(3, 4, 4), torch.zeros(2, 4, 4))


# --------------------------------------------------------------------------
# Dataset on a tiny synthetic CUB
# --------------------------------------------------------------------------
def _fake_cub(n=10, gray_rows=(3,), size=(60, 40)):
    rng = np.random.default_rng(0)
    images = []
    for i in range(n):
        array = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
        image = Image.fromarray(array, "RGB")
        images.append(image.convert("L") if i in gray_rows else image)
    features = Features({"image": HFImage(), "label": Value("int64"), "id": Value("string"),
                         "file_name": Value("string")})
    return Dataset.from_dict({"image": images, "label": [i % 2 for i in range(n)],
                              "id": [str(i) for i in range(n)],
                              "file_name": [f"bird_{i}.jpg" for i in range(n)]}, features=features)


def _fake_manifest(n=10, val=(1, 3, 6)):
    return {"total_samples": n,
            "samples": [{"index": i, "split": "validation" if i in val else "train"} for i in range(n)]}


@pytest.fixture(scope="module")
def fake_cub():
    return _fake_cub()


def test_dataset_shapes_ranges_and_split(fake_cub):
    train = ColorizationDataset("train", image_size=32, hf_dataset=fake_cub, manifest=_fake_manifest())
    val = ColorizationDataset("val", image_size=32, hf_dataset=fake_cub, manifest=_fake_manifest())
    assert train.indices == [0, 2, 4, 5, 7, 8, 9]
    assert val.indices == [1, 6] and val.skipped_grayscale == [3]
    assert not set(train.indices) & set(val.indices)
    L3, ab = train[0]
    assert L3.shape == (3, 32, 32) and ab.shape == (2, 32, 32)
    assert L3.dtype == ab.dtype == torch.float32
    assert ab.min() >= -1 and ab.max() <= 1


def test_dataloader_batch_shapes(fake_cub):
    ds = ColorizationDataset("train", image_size=224, hf_dataset=fake_cub, manifest=_fake_manifest())
    L3, ab = next(iter(torch.utils.data.DataLoader(ds, batch_size=4)))
    assert L3.shape == (4, 3, 224, 224) and ab.shape == (4, 2, 224, 224)


def test_validation_is_deterministic_and_matches_the_photo(fake_cub):
    ds = ColorizationDataset("val", image_size=32, hf_dataset=fake_cub, manifest=_fake_manifest())
    (a1, b1), (a2, b2) = ds[0], ds[0]
    assert torch.equal(a1, a2) and torch.equal(b1, b2)
    photo = ds.load_rgb(0)
    rebuilt = lab_to_rgb(lightness_from_input(a1.unsqueeze(0)), b1.unsqueeze(0))[0]
    assert (rebuilt - photo).abs().max() < 2 / 255


def test_training_augmentation_keeps_input_and_target_aligned(fake_cub):
    torch.manual_seed(0)
    ds = ColorizationDataset("train", image_size=32, hf_dataset=fake_cub, manifest=_fake_manifest())
    for _ in range(3):
        torch.manual_seed(_)
        L3, ab = ds[1]
        torch.manual_seed(_)
        photo = ds.load_rgb(1)  # same random crop/flip
        rebuilt = lab_to_rgb(lightness_from_input(L3.unsqueeze(0)), ab.unsqueeze(0))[0]
        assert (rebuilt - photo).abs().max() < 2 / 255


def test_test_split_uses_every_colour_row_and_grayscale_can_be_kept(fake_cub):
    test = ColorizationDataset("test", image_size=32, hf_dataset=fake_cub)
    assert len(test) == 9 and test.skipped_grayscale == [3]
    kept = ColorizationDataset("test", image_size=32, hf_dataset=fake_cub, skip_grayscale=False)
    assert len(kept) == 10
    assert kept[3][1].abs().max() < 1e-3  # a grey photo has no colour to learn


def test_bad_split_and_manifest_mismatch(fake_cub):
    with pytest.raises(ValueError):
        ColorizationDataset("dev", hf_dataset=fake_cub, manifest=_fake_manifest())
    with pytest.raises(ValueError):
        manifest_indices(_fake_manifest(n=10), "train", dataset_size=11)


def test_real_manifest_gives_4794_train_and_1200_val_rows():
    import json
    from pathlib import Path

    path = Path("outputs/splits/cub_train_val_v2_seed42.json")
    if not path.is_file():
        pytest.skip("split manifest not present")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    train, val = manifest_indices(manifest, "train", 5994), manifest_indices(manifest, "validation", 5994)
    assert (len(train), len(val)) == (4794, 1200) and not set(train) & set(val)


def test_example_figure_is_written(fake_cub, tmp_path):
    ds = ColorizationDataset("val", image_size=32, hf_dataset=fake_cub, manifest=_fake_manifest())
    out = save_example_pairs(ds, tmp_path / "pairs.png", n=8)
    assert out.is_file() and out.stat().st_size > 0


def test_ab_scale_constant():
    assert AB_SCALE == 110.0
