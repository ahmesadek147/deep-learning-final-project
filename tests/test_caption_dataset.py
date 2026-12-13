"""Milestone 2 caption data pipeline tests (CPU, offline, no downloads)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from datasets import Dataset, Features, Image as HFImage, Value
from PIL import Image
from torch.utils.data import DataLoader

from src.data.caption_dataset import (
    DEFAULT_CLEAN_TABLE_PATH,
    DEFAULT_VOCAB_PATH,
    END_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    START_TOKEN,
    UNK_TOKEN,
    CaptionCollator,
    CaptionDataset,
    Vocabulary,
    build_caption_artifacts,
    build_split_clean_tables,
    caption_dataset_from_config,
    collate_captions,
    compute_length_stats,
    get_caption_dataloaders,
    load_clean_caption_tables,
    save_clean_caption_tables,
)
from src.metrics_caption import bleu, rouge_l


# --------------------------------------------------------------------------
# Vocabulary tests
# --------------------------------------------------------------------------
def test_vocabulary_special_tokens_and_min_freq():
    captions = [
        "this bird is brown with white wings",
        "this bird is brown with black beak",
        "this bird has brown feathers and rareword",
    ]
    vocab = Vocabulary.build(captions, min_freq=2)
    assert tuple(vocab.id_to_word[:4]) == SPECIAL_TOKENS
    assert (vocab.pad_id, vocab.start_id, vocab.end_id, vocab.unk_id) == (0, 1, 2, 3)
    assert "this" in vocab and "bird" in vocab and "brown" in vocab
    assert "rareword" not in vocab
    assert vocab.encode("rareword", add_special_tokens=False) == [vocab.unk_id]


def test_encode_decode_round_trip_returns_cleaned_sentence():
    captions = [
        "this bird has a bright red breast and black wings",
        "a small bird with red breast and black wings",
    ] * 3
    vocab = Vocabulary.build(captions, min_freq=2)
    sentence = "this bird has a bright red breast and black wings"
    ids = vocab.encode(sentence)
    assert ids[0] == vocab.start_id and ids[-1] == vocab.end_id
    assert len(ids) == len(sentence.split()) + 2
    assert vocab.decode(ids) == sentence
    assert vocab.decode(torch.tensor(ids, dtype=torch.long)) == sentence


def test_encode_max_length_preserves_start_and_end_and_decode_stops_at_end():
    vocab = Vocabulary.build(["a small brown bird with yellow belly"] * 5, min_freq=2)
    ids = vocab.encode("a small brown bird with yellow belly", max_length=5)
    assert len(ids) == 5
    assert ids[0] == vocab.start_id and ids[-1] == vocab.end_id
    assert vocab.decode(ids) == "a small brown"

    # Tokens after <end> (such as padding or trailing predictions) must be ignored.
    padded = ids + [vocab.pad_id, vocab.word_to_id["bird"], vocab.pad_id]
    assert vocab.decode(padded) == "a small brown"

    with pytest.raises(ValueError, match="max_length"):
        vocab.encode("a bird", max_length=1)


def test_vocabulary_save_load_json_round_trip(tmp_path):
    vocab = Vocabulary.build(["brown bird with white belly"] * 6, min_freq=5, max_caption_words=25)
    path = vocab.save(tmp_path / "vocab.json")
    loaded = Vocabulary.load(path)
    assert len(loaded) == len(vocab)
    assert loaded.word_to_id == vocab.word_to_id
    assert loaded.id_to_word == vocab.id_to_word
    assert loaded.min_freq == 5
    assert loaded.max_caption_words == 25
    assert loaded.max_length == 27
    assert loaded.decode(loaded.encode("brown bird with white belly")) == "brown bird with white belly"


def test_unk_stats_and_skip_unk():
    vocab = Vocabulary.build(["brown bird white wing"] * 5, min_freq=5)
    stats = vocab.unk_stats(["brown bird unseen1", "white wing unseen2"])
    assert stats["total_tokens"] == 6
    assert stats["unk_tokens"] == 2
    assert stats["unk_rate"] == pytest.approx(2 / 6)
    ids = vocab.encode("brown unseen1 wing")
    assert vocab.decode(ids) == f"brown {UNK_TOKEN} wing"
    assert vocab.decode(ids, skip_unk=True) == "brown wing"


# --------------------------------------------------------------------------
# Synthetic CUB helpers
# --------------------------------------------------------------------------
def _fake_cub_with_captions(n=10, size=(48, 40), extra_val_word=False):
    rng = np.random.default_rng(7)
    images, descs = [], []
    base_caps = [
        "This bird is brown with a short beak.",
        "A small brown bird with white wings and a black eye.",
        "This small bird has brown feathers on its back.",
        "The bird has a white belly and brown wings.",
    ]
    for i in range(n):
        arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
        # Include one grayscale photo to confirm captioning keeps all photos (converts to RGB).
        images.append(img.convert("L") if i == 2 else img)
        caps = list(base_caps)
        if extra_val_word and i in (1, 3):
            caps.append("This bird has a valonlysecretplume on its head.")
        descs.append("\n".join(caps))
    features = Features(
        {
            "image": HFImage(),
            "description": Value("string"),
            "label": Value("int64"),
            "id": Value("string"),
            "file_name": Value("string"),
        }
    )
    return Dataset.from_dict(
        {
            "image": images,
            "description": descs,
            "label": [i % 3 for i in range(n)],
            "id": [str(i) for i in range(n)],
            "file_name": [f"bird_{i:02d}.jpg" for i in range(n)],
        },
        features=features,
    )


def _fake_manifest(n=10, val=(1, 3)):
    return {
        "total_samples": n,
        "manifest_sha256": "synthetic-sha256",
        "samples": [
            {"index": i, "split": "validation" if i in val else "train"} for i in range(n)
        ],
    }


@pytest.fixture(scope="module")
def fake_cub():
    return _fake_cub_with_captions(n=10, extra_val_word=True)


# --------------------------------------------------------------------------
# Leakage-safe cleaning & artifact generation
# --------------------------------------------------------------------------
def test_build_artifacts_uses_training_split_only_for_vocab_and_tables(fake_cub, tmp_path):
    test_hf = _fake_cub_with_captions(n=4)
    summary = build_caption_artifacts(
        output_dir=tmp_path,
        manifest=_fake_manifest(n=10, val=(1, 3)),
        train_hf=fake_cub,
        test_hf=test_hf,
        min_freq=2,
        percentile=95.0,
        save_plot=True,
    )
    assert summary["images_per_split"] == {"train": 8, "validation": 2, "test": 4}
    assert all(v == 0 for v in summary["empty_caption_images"].values())
    for fname in (
        "clean_captions.json",
        "vocab.json",
        "typo_corrections.json",
        "caption_stats.json",
        "caption_length_distribution.png",
    ):
        assert (tmp_path / fname).is_file(), fname

    vocab = Vocabulary.load(tmp_path / "vocab.json")
    # Validation-only token must never leak into the training vocabulary.
    assert "valonlysecretplume" not in vocab
    assert "brown" in vocab and "bird" in vocab

    train_rows = load_clean_caption_tables(tmp_path / "clean_captions.json", "train")
    val_rows = load_clean_caption_tables(tmp_path / "clean_captions.json", "val")
    test_rows = load_clean_caption_tables(tmp_path / "clean_captions.json", "test")
    assert len(train_rows) == 8 and len(val_rows) == 2 and len(test_rows) == 4
    assert not ({r["index"] for r in train_rows} & {r["index"] for r in val_rows})


def test_compute_length_stats():
    caps = ["a b c"] * 10 + ["a b c d e f g h i j"]  # 11 captions: index 9 (p90) = 3, max = 10
    stats = compute_length_stats(caps, percentile=90.0)
    assert stats["min_words"] == 3 and stats["max_words"] == 10
    assert stats["recommended_max_words"] == 3
    assert stats["recommended_max_length"] == 5
    assert stats["truncated_captions"] == 1


# --------------------------------------------------------------------------
# CaptionDataset, cached features, random sampling, and collate_fn
# --------------------------------------------------------------------------
def test_dataset_raw_images_and_collate_padding_and_lengths(fake_cub, tmp_path):
    tables, _ = build_split_clean_tables(fake_cub, fake_cub, _fake_manifest())
    table_path = save_clean_caption_tables(tables, tmp_path / "clean.json")
    vocab = Vocabulary.build(
        [c for r in tables["train"] for c in r["captions"]], min_freq=1, max_length=20
    )

    ds = CaptionDataset(
        "train",
        vocab,
        features_dir=None,
        captions_table=table_path,
        hf_dataset=fake_cub,
        image_size=32,
        seed=123,
    )
    assert len(ds) == 8
    img, ids = ds[0]
    assert img.shape == (3, 32, 32) and img.dtype == torch.float32
    assert ids.dtype == torch.long
    assert ids[0].item() == vocab.start_id and ids[-1].item() == vocab.end_id

    # Grayscale image (index 2, which is position 1 in train) converts cleanly to 3-channel RGB.
    assert ds.indices[1] == 2
    assert ds[1][0].shape == (3, 32, 32)

    # Batch collation: verify padding value, exact lengths, and encode -> decode round-trip.
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=CaptionCollator(vocab.pad_id))
    images, padded, lengths = next(iter(loader))
    assert images.shape == (4, 3, 32, 32)
    assert padded.shape == (4, int(lengths.max().item()))
    assert padded.dtype == torch.long and lengths.dtype == torch.long
    for i in range(4):
        seq_len = int(lengths[i].item())
        assert padded[i, 0].item() == vocab.start_id
        assert padded[i, seq_len - 1].item() == vocab.end_id
        assert torch.all(padded[i, :seq_len] != vocab.pad_id)
        if seq_len < padded.shape[1]:
            assert torch.all(padded[i, seq_len:] == vocab.pad_id)
        decoded = vocab.decode(padded[i])
        assert decoded in ds.get_references(i)


def test_training_samples_random_captions_while_validation_is_deterministic(fake_cub, tmp_path):
    tables, _ = build_split_clean_tables(fake_cub, fake_cub, _fake_manifest())
    table_path = save_clean_caption_tables(tables, tmp_path / "clean.json")
    vocab = Vocabulary.build([c for r in tables["train"] for c in r["captions"]], min_freq=1)

    train_ds = CaptionDataset(
        "train", vocab, captions_table=table_path, hf_dataset=fake_cub, image_size=32, seed=42
    )
    seen = {vocab.decode(train_ds[0][1]) for _ in range(30)}
    assert len(seen) > 1, "Training dataset should randomly sample among an image's captions"

    val_ds = CaptionDataset(
        "val", vocab, captions_table=table_path, hf_dataset=fake_cub, image_size=32
    )
    first_val = val_ds[0][1]
    assert all(torch.equal(val_ds[0][1], first_val) for _ in range(10))

    # References plug directly into Marwan's caption metrics.
    refs = val_ds.all_references()
    hyps = [r[0] for r in refs]
    assert bleu(hyps, refs)["bleu4"] == pytest.approx(1.0)
    assert rouge_l(hyps, refs) == pytest.approx(1.0)


@pytest.mark.parametrize("layout", ["split_tensor", "split_indexed_dict", "per_image_pt", "per_image_npy"])
def test_dataset_loads_cached_features_without_hf_dataset(fake_cub, tmp_path, layout):
    tables, _ = build_split_clean_tables(fake_cub, fake_cub, _fake_manifest())
    table_path = save_clean_caption_tables(tables, tmp_path / "clean.json")
    vocab = Vocabulary.build([c for r in tables["train"] for c in r["captions"]], min_freq=1)
    feat_dir = tmp_path / f"feats_{layout}"
    feat_dir.mkdir()

    val_rows = tables["validation"]  # indices [1, 3]
    expected = [torch.full((1280, 7, 7), float(pos + 1)) for pos in range(len(val_rows))]

    if layout == "split_tensor":
        torch.save(torch.stack(expected, dim=0), feat_dir / "val.pt")
    elif layout == "split_indexed_dict":
        # Store in reversed index order to verify index lookup works accurately.
        torch.save(
            {
                "features": torch.stack(list(reversed(expected)), dim=0),
                "indices": [r["index"] for r in reversed(val_rows)],
            },
            feat_dir / "validation.pt",
        )
    elif layout == "per_image_pt":
        (feat_dir / "val").mkdir()
        for row, feat in zip(val_rows, expected):
            torch.save(feat, feat_dir / "val" / f"{row['index']}.pt")
    elif layout == "per_image_npy":
        (feat_dir / "val").mkdir()
        for row, feat in zip(val_rows, expected):
            np.save(feat_dir / "val" / f"{row['index']}.npy", feat.numpy())

    # Notice hf_dataset=None: cached feature mode must not require Hugging Face at all.
    ds = CaptionDataset("val", vocab, features_dir=feat_dir, captions_table=table_path)
    assert ds.hf_dataset is None
    assert len(ds) == len(val_rows)
    for pos, exp in enumerate(expected):
        feat, ids = ds[pos]
        assert feat.shape == (1280, 7, 7)
        assert torch.allclose(feat, exp)
        assert ids[0].item() == vocab.start_id and ids[-1].item() == vocab.end_id

    batch = [ds[0], ds[1]]
    feats, padded = collate_captions(batch, pad_id=vocab.pad_id, return_lengths=False)
    assert feats.shape == (2, 1280, 7, 7) and padded.shape[0] == 2


def test_get_caption_dataloaders_with_cached_features(fake_cub, tmp_path):
    tables, _ = build_split_clean_tables(fake_cub, fake_cub, _fake_manifest())
    table_path = save_clean_caption_tables(tables, tmp_path / "clean.json")
    vocab = Vocabulary.build([c for r in tables["train"] for c in r["captions"]], min_freq=1)
    vocab_path = vocab.save(tmp_path / "vocab.json")
    feat_dir = tmp_path / "feats"
    feat_dir.mkdir()
    torch.save(torch.randn(len(tables["train"]), 49, 16), feat_dir / "train.pt")
    torch.save(torch.randn(len(tables["validation"]), 49, 16), feat_dir / "val.pt")

    train_loader, val_loader = get_caption_dataloaders(
        vocab_path, batch_size=3, features_dir=feat_dir, captions_table=table_path
    )
    feats, padded, lengths = next(iter(train_loader))
    assert feats.shape == (3, 49, 16)
    assert padded.shape[0] == 3 and lengths.shape == (3,)
    assert len(val_loader.dataset) == 2


# --------------------------------------------------------------------------
# Committed shared CUB artifacts & CLI config verification
# --------------------------------------------------------------------------
def test_committed_cub_vocab_and_clean_caption_table():
    if not DEFAULT_VOCAB_PATH.is_file() or not DEFAULT_CLEAN_TABLE_PATH.is_file():
        pytest.skip("Committed caption artifacts not present")

    vocab = Vocabulary.load(DEFAULT_VOCAB_PATH)
    assert vocab.min_freq == 5
    assert vocab.max_caption_words == 25
    assert vocab.max_length == 27
    assert len(vocab) == 1143
    sample = "this bird has a white belly and black wings"
    assert vocab.decode(vocab.encode(sample)) == sample

    splits = load_clean_caption_tables(DEFAULT_CLEAN_TABLE_PATH)
    assert len(splits["train"]) == 4794
    assert len(splits["validation"]) == 1200
    assert len(splits["test"]) == 5794
    assert not ({r["index"] for r in splits["train"]} & {r["index"] for r in splits["validation"]})
    assert all(len(r["captions"]) > 0 for rows in splits.values() for r in rows)


def test_caption_dataset_loads_from_cli_config(tmp_path):
    config_path = Path("configs/caption.yaml")
    assert config_path.is_file()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["encoder"]["name"] == "p5_efficientnet_b0"
    assert config["encoder"]["freeze"] is True
    assert config["data"]["split_manifest"] == "outputs/splits/cub_train_val_v2_seed42.json"

    if not DEFAULT_VOCAB_PATH.is_file() or not DEFAULT_CLEAN_TABLE_PATH.is_file():
        pytest.skip("Committed caption artifacts not present")

    # Point features_dir to tiny dummy cached features in tmp_path so this runs offline & fast.
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    torch.save(torch.zeros((4, 1280, 7, 7)), feat_dir / "val.pt")
    ds = caption_dataset_from_config(config, split="val", features_dir=feat_dir, max_samples=4)
    assert len(ds) == 4
    feat, ids = ds[0]
    assert feat.shape == (1280, 7, 7)
    assert ids.ndim == 1 and len(ids) <= config["data"]["max_length"]
    assert ids[0].item() == ds.vocab.start_id and ids[-1].item() == ds.vocab.end_id
