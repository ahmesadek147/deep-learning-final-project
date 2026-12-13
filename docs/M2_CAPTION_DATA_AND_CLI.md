# Milestone 2: caption data pipeline and unified CLI

Report notes for Milestone 2 (Ahmed Mostafa).
Code: `src/data/caption_dataset.py`, `src/cli.py`, `src/predict.py`, `configs/caption.yaml`.
Artifacts: `outputs/captions/clean_captions.json`, `outputs/captions/vocab.json`,
`outputs/captions/typo_corrections.json`, `outputs/captions/caption_stats.json`,
`outputs/captions/caption_length_distribution.png`.
Tests: `tests/test_caption_dataset.py`, `tests/test_cli_m2.py`.

## 1. Leakage-safe clean caption table

Every split uses the exact Milestone 1 data partition (`outputs/splits/cub_train_val_v2_seed42.json`
for `CUB_train`, and the official `Multimodal-Fatima/CUB_test` for test):

| Split | Images | Cleaned captions | Mean words | Median | 95th pct | Max | Empty images |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 4,794 | 47,428 | 15.32 | 14 | 25 | 60 | 0 |
| Validation | 1,200 | 11,865 | 15.29 | 14 | 24 | 50 | 0 |
| Test | 5,794 | 57,265 | 15.30 | 14 | 24 | 60 | 0 |

Cleaning reuses Milestone 1's `src/data/captions.py` (`split_captions`, `clean_caption`,
`CaptionCleaner`: Unicode NFKC, lowercasing, punctuation stripping keeping apostrophes,
conservative Levenshtein typo correction, deduplication within an image, and filtering captions
outside 3–60 words). Crucially, `CaptionCleaner.fit(...)` is fit on the **4,794 training images
only**, producing **407 typo corrections** (e.g. `winspan -> wingspan`, `loarge -> large`,
`bire -> bird`, `whte -> white`, `spckles -> speckles`). That same fitted correction map is then
applied to train, validation, and test and saved to `outputs/captions/clean_captions.json` so
the caption model builder and evaluator use byte-identical cleaned captions.

Unlike colorization (which skips the 4 grayscale photos in `CUB_train`), captioning keeps all
4,794 / 1,200 / 5,794 images and converts grayscale photos to 3-channel RGB so every image keeps
its captions and matches the split manifest.

## 2. Training-only vocabulary and `<unk>` analysis

`Vocabulary` is built strictly from the **47,428 cleaned training captions** (never validation
or test) with four fixed special tokens:

- `<pad> = 0`
- `<start> = 1`
- `<end> = 2`
- `<unk> = 3`

Setting minimum word count `min_freq = 5` yields a compact **1,143-token** vocabulary (1,139
words + 4 special tokens) while keeping `<unk>` below 0.6% on unseen splits:

| `min_freq` | Vocab size (incl. 4 specials) | Train `<unk>` share | Validation `<unk>` share | Test `<unk>` share |
|---:|---:|---:|---:|---:|
| 1 | 3,268 | 0.000% | 0.242% | 0.225% |
| 3 | 1,490 | 0.301% | 0.449% | 0.433% |
| **5 (chosen)** | **1,143** | **0.463% (3,365 / 726,654)** | **0.584% (1,059 / 181,357)** | **0.575% (5,037 / 876,038)** |
| 10 | 792 | 0.782% | 0.887% | 0.867% |

Raising `min_freq` from 1 to 5 cuts the output softmax and embedding table by **65%** (from
3,268 to 1,143 tokens) — reducing overfitting on 4,794 training images — at a cost of only
+0.34 percentage points of `<unk>` tokens on validation and test.

## 3. Maximum caption length selection

From the training caption length distribution (`outputs/captions/caption_length_distribution.png`),
the **95th percentile is 25 words** (validation and test 95th percentiles are both 24 words):

- `max_caption_words = 25`
- `max_length = 27` tokens (`<start>` + up to 25 words + `<end>`)

When a caption exceeds 25 words (~4.1% of training captions), `Vocabulary.encode(..., max_length=27)`
truncates the word list to 25 words *before* appending `<end>`, guaranteeing every encoded
sequence begins with `<start>` and ends cleanly with `<end>`. `Vocabulary.decode(ids)` strips
`<pad>`, `<start>`, and `<end>` and stops immediately at the first `<end>` token.

## 4. Dataset, cached features, and collation interface

```python
from torch.utils.data import DataLoader
from src.data.caption_dataset import CaptionCollator, CaptionDataset, Vocabulary

vocab = Vocabulary.load("outputs/captions/vocab.json")
ids = vocab.encode("this bird has a white belly")
text = vocab.decode(ids)  # -> "this bird has a white belly"

ds = CaptionDataset("train", vocab, features_dir="/content/drive/MyDrive/CUB_Team_Models/M2_captioning/features")
loader = DataLoader(ds, batch_size=64, shuffle=True, collate_fn=CaptionCollator(vocab.pad_id))
visuals, padded_ids, lengths = next(iter(loader))
```

- **Random vs deterministic sampling:** On `train`, `__getitem__` picks one of the image's ~10
  cleaned captions uniformly at random on every access. On `val` and `test`, it returns caption 0
  deterministically for reproducible loss, while `ds.get_references(i)` and `ds.all_references()`
  return all cleaned reference captions per image for `src.metrics_caption.bleu` and `rouge_l`.
- **Cached encoder features:** When `features_dir` is provided, `CaptionDataset` does **not**
  load the Hugging Face image dataset. It supports both single-file per-split caches
  (`train.pt`, `val.pt`/`validation.pt`, `test.pt`, or `.npy` — plain `(N, ...)` tensors,
  `{"features": ..., "indices": ...}`, or index/filename dicts) and per-image `<split>/<index>.pt`
  or `.npy` files.
- **Padding:** `CaptionCollator(pad_id=vocab.pad_id)` stacks visuals to `(B, ...)` and pads
  variable-length sequences to `(B, max_L)` with `<pad>` (`0`), returning `(visuals, padded_ids,
  lengths)`.

## 5. Unified thin CLI (`src/cli.py` and `src/predict.py`)

`src/cli.py` provides a single command-line entry point across Milestone 1 and Milestone 2 while
staying thin (loading YAML configs, applying CLI overrides, and calling task modules):

- **Classification (Milestone 1):** unchanged (`train`, `search`, `predict`, `evaluate`).
- **Colorization (Task 2.1):**
  - `python -m src.cli train --task colorization --config configs/colorization.yaml [--resume]`
    delegates to `src.training.train_colorization.train_colorization(config, resume=...)`.
  - `python -m src.cli predict --task colorization --image bird.jpg --checkpoint best_model.pth --output out.png`
    delegates to `src.training.train_colorization.colorize_image(...)` and saves a full-resolution PNG.
- **Captioning (Task 2.2):**
  - `python -m src.cli train --task caption --config configs/caption.yaml [--resume]`
    delegates to `src.training.train_caption.train_caption(config, resume=...)`.
  - `python -m src.cli predict --task caption --image bird.jpg --checkpoint best_model.pth [--vocab outputs/captions/vocab.json] [--beam-size 3]`
    delegates to `src.caption_inference.predict_caption(...)` (or `generate_caption(...)`) and prints
    the generated sentence to stdout.

Rebuild caption artifacts from scratch with:

```bash
python -m src.data.caption_dataset
```
