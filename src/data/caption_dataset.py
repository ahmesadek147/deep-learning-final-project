"""Captioning data pipeline for Milestone 2 (Task 2.2).

Turns the raw CUB-200-2011 ``description`` strings (10 human captions per
image) into leakage-safe cleaned caption tables, a training-only vocabulary,
and PyTorch datasets/collators ready for autoregressive caption decoders.

Agreed interface (Milestone 2 Plan, Section 9)::

    from src.data.caption_dataset import CaptionDataset, Vocabulary, CaptionCollator

    vocab = Vocabulary.load("outputs/captions/vocab.json")
    ids = vocab.encode("this bird has a red breast")
    text = vocab.decode(ids)
    ds = CaptionDataset("train", vocab, features_dir=None)  # (image/feature, ids)

Zero-leakage design:
- Train (4,794) and validation (1,200) come strictly from the Milestone 1 v2
  split manifest (``outputs/splits/cub_train_val_v2_seed42.json``). Test is
  the official ``Multimodal-Fatima/CUB_test`` split (5,794 images).
- ``CaptionCleaner`` (typo correction map) and ``Vocabulary`` are fit on the
  **training split only** and reused unchanged on validation and test.
- Every image keeps all of its cleaned reference captions (for multi-reference
  BLEU-1..4 and ROUGE-L evaluation). During training, ``CaptionDataset`` picks
  one caption at random each time an image is loaded; on validation and test
  it is deterministic.

Build the shared artifacts once from the command line::

    python -m src.data.caption_dataset
"""
from __future__ import annotations

import argparse
import json
import math
import random
import warnings
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.data.augmentation import build_eval_transform, build_train_transform
from src.data.captions import CaptionCleaner, clean_caption, split_captions, tokenize

TRAIN_DATASET = "Multimodal-Fatima/CUB_train"
TEST_DATASET = "Multimodal-Fatima/CUB_test"
DEFAULT_MANIFEST = Path("outputs/splits/cub_train_val_v2_seed42.json")
DEFAULT_CAPTIONS_DIR = Path("outputs/captions")
DEFAULT_VOCAB_PATH = DEFAULT_CAPTIONS_DIR / "vocab.json"
DEFAULT_CLEAN_TABLE_PATH = DEFAULT_CAPTIONS_DIR / "clean_captions.json"
DEFAULT_STATS_PATH = DEFAULT_CAPTIONS_DIR / "caption_stats.json"
DEFAULT_CORRECTIONS_PATH = DEFAULT_CAPTIONS_DIR / "typo_corrections.json"
DEFAULT_LENGTH_PLOT_PATH = DEFAULT_CAPTIONS_DIR / "caption_length_distribution.png"

PAD_TOKEN = "<pad>"
START_TOKEN = "<start>"
END_TOKEN = "<end>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = (PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN)

DEFAULT_MIN_FREQ = 5
DEFAULT_LENGTH_PERCENTILE = 95.0

_SPLIT_ALIASES = {
    "train": "train",
    "val": "validation",
    "validation": "validation",
    "test": "test",
}
_AUTO = object()


# --------------------------------------------------------------------------
# Split manifest helper (independent of colorization / kornia)
# --------------------------------------------------------------------------
def manifest_indices(manifest: dict, split: str, dataset_size: int | None = None) -> list[int]:
    """Row indices of one manifest split ('train' or 'validation'), in manifest order."""
    canonical = _SPLIT_ALIASES.get(split, split)
    if dataset_size is not None and manifest.get("total_samples") != dataset_size:
        raise ValueError(
            f"Manifest has {manifest.get('total_samples')} samples, dataset has {dataset_size}."
        )
    rows = [int(row["index"]) for row in manifest["samples"] if row["split"] == canonical]
    if not rows:
        raise ValueError(f"Manifest has no rows for split {split!r}.")
    return rows


# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------
class Vocabulary:
    """Word <-> integer ID mapping with fixed special tokens.

    Special token IDs are fixed across every run:
    ``<pad>=0``, ``<start>=1``, ``<end>=2``, ``<unk>=3``.
    """

    def __init__(
        self,
        id_to_word: Sequence[str],
        *,
        min_freq: int = DEFAULT_MIN_FREQ,
        max_length: int | None = None,
        max_caption_words: int | None = None,
        word_counts: dict[str, int] | None = None,
    ):
        words = list(id_to_word)
        if tuple(words[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError(
                f"Vocabulary must start with special tokens {SPECIAL_TOKENS}, got {tuple(words[:4])}"
            )
        if len(set(words)) != len(words):
            raise ValueError("Vocabulary contains duplicate tokens.")
        self.id_to_word: list[str] = words
        self.word_to_id: dict[str, int] = {word: idx for idx, word in enumerate(words)}
        self.min_freq = int(min_freq)
        if max_caption_words is not None and max_length is None:
            max_length = int(max_caption_words) + 2
        elif max_length is not None and max_caption_words is None:
            max_caption_words = max(0, int(max_length) - 2)
        self.max_length: int | None = int(max_length) if max_length is not None else None
        self.max_caption_words: int | None = (
            int(max_caption_words) if max_caption_words is not None else None
        )
        self.word_counts: dict[str, int] = dict(word_counts or {})

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def start_id(self) -> int:
        return 1

    @property
    def end_id(self) -> int:
        return 2

    @property
    def unk_id(self) -> int:
        return 3

    @property
    def itos(self) -> list[str]:
        return self.id_to_word

    @property
    def stoi(self) -> dict[str, int]:
        return self.word_to_id

    def __len__(self) -> int:
        return len(self.id_to_word)

    def __contains__(self, word: str) -> bool:
        return word in self.word_to_id

    def __repr__(self) -> str:
        return (
            f"Vocabulary(size={len(self)}, min_freq={self.min_freq}, "
            f"max_length={self.max_length})"
        )

    @classmethod
    def build(
        cls,
        captions: Iterable[str],
        *,
        min_freq: int = DEFAULT_MIN_FREQ,
        max_length: int | None = None,
        max_caption_words: int | None = None,
        clean: bool = False,
    ) -> "Vocabulary":
        """Build a vocabulary from training captions only."""
        if min_freq < 1:
            raise ValueError(f"min_freq must be >= 1, got {min_freq}")
        counts: Counter[str] = Counter()
        special_set = set(SPECIAL_TOKENS)
        for caption in captions:
            text = clean_caption(caption) if clean else caption
            for token in tokenize(text):
                if token not in special_set:
                    counts[token] += 1
        kept = [word for word, count in counts.items() if count >= min_freq]
        kept.sort(key=lambda w: (-counts[w], w))
        id_to_word = [*SPECIAL_TOKENS, *kept]
        kept_counts = {word: int(counts[word]) for word in kept}
        return cls(
            id_to_word,
            min_freq=min_freq,
            max_length=max_length,
            max_caption_words=max_caption_words,
            word_counts=kept_counts,
        )

    def encode(
        self,
        text: str | Sequence[str],
        *,
        add_special_tokens: bool = True,
        max_length: int | None = None,
        clean: bool = False,
    ) -> list[int]:
        """Convert a caption string (or word sequence) to token IDs.

        When ``add_special_tokens=True`` (default), wraps the word IDs with
        ``<start>`` and ``<end>``. When ``max_length`` is set, the returned
        list has length at most ``max_length`` and still ends with ``<end>``.
        """
        if isinstance(text, str):
            tokens = tokenize(clean_caption(text) if clean else text)
        else:
            tokens = [str(token) for token in text]
        word_ids = [self.word_to_id.get(token, self.unk_id) for token in tokens]
        if add_special_tokens:
            if max_length is not None:
                if max_length < 2:
                    raise ValueError(
                        f"max_length must be >= 2 when add_special_tokens=True, got {max_length}"
                    )
                word_ids = word_ids[: max_length - 2]
            return [self.start_id, *word_ids, self.end_id]
        if max_length is not None:
            word_ids = word_ids[:max_length]
        return word_ids

    def decode(
        self,
        ids: Iterable[int] | torch.Tensor,
        *,
        skip_special_tokens: bool = True,
        stop_at_end: bool = True,
        skip_unk: bool = False,
    ) -> str:
        """Convert token IDs back into a space-separated caption string."""
        if torch.is_tensor(ids):
            raw_ids = ids.detach().cpu().tolist()
        else:
            raw_ids = list(ids)
        words: list[str] = []
        skipped = {self.pad_id, self.start_id, self.end_id}
        vocab_size = len(self.id_to_word)
        for idx in raw_ids:
            idx_int = int(idx)
            if not (0 <= idx_int < vocab_size):
                raise ValueError(f"Token ID {idx_int} out of range [0, {vocab_size - 1}]")
            if stop_at_end and idx_int == self.end_id:
                break
            if skip_special_tokens and idx_int in skipped:
                continue
            if skip_unk and idx_int == self.unk_id:
                continue
            words.append(self.id_to_word[idx_int])
        return " ".join(words)

    def unk_stats(self, captions: Iterable[str], *, clean: bool = False) -> dict[str, float | int]:
        """Measure token count and share of tokens mapped to ``<unk>``."""
        total = 0
        unk = 0
        for caption in captions:
            text = clean_caption(caption) if clean else caption
            for token in tokenize(text):
                total += 1
                if token not in self.word_to_id:
                    unk += 1
        unk_rate = (unk / total) if total else 0.0
        return {
            "total_tokens": total,
            "unk_tokens": unk,
            "unk_rate": unk_rate,
            "known_rate": 1.0 - unk_rate if total else 1.0,
        }

    def to_dict(self) -> dict:
        return {
            "special_tokens": {
                "pad": PAD_TOKEN,
                "start": START_TOKEN,
                "end": END_TOKEN,
                "unk": UNK_TOKEN,
            },
            "pad_id": self.pad_id,
            "start_id": self.start_id,
            "end_id": self.end_id,
            "unk_id": self.unk_id,
            "min_freq": self.min_freq,
            "max_caption_words": self.max_caption_words,
            "max_length": self.max_length,
            "vocab_size": len(self),
            "id_to_word": self.id_to_word,
            "word_to_id": self.word_to_id,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "id_to_word" in payload:
            id_to_word = payload["id_to_word"]
        elif "word_to_id" in payload:
            id_to_word = [w for w, _ in sorted(payload["word_to_id"].items(), key=lambda kv: kv[1])]
        else:
            raise ValueError(f"Vocabulary file {path} missing 'id_to_word' and 'word_to_id'.")
        return cls(
            id_to_word,
            min_freq=payload.get("min_freq", DEFAULT_MIN_FREQ),
            max_length=payload.get("max_length"),
            max_caption_words=payload.get("max_caption_words"),
        )


# --------------------------------------------------------------------------
# Clean caption tables and length statistics
# --------------------------------------------------------------------------
def compute_length_stats(
    captions: Sequence[str], percentile: float = DEFAULT_LENGTH_PERCENTILE
) -> dict[str, float | int]:
    """Compute word-length distribution and percentile cutoff for cleaned captions."""
    lengths = [len(tokenize(c)) for c in captions]
    if not lengths:
        raise ValueError("Cannot compute length statistics on an empty caption list.")
    arr = np.asarray(lengths, dtype=np.int64)
    chosen_words = int(math.ceil(float(np.percentile(arr, percentile))))
    truncated = int(np.sum(arr > chosen_words))
    return {
        "num_captions": int(len(lengths)),
        "min_words": int(arr.min()),
        "mean_words": round(float(arr.mean()), 4),
        "median_words": float(np.median(arr)),
        "p90_words": float(np.percentile(arr, 90)),
        "p95_words": float(np.percentile(arr, 95)),
        "p98_words": float(np.percentile(arr, 98)),
        "p99_words": float(np.percentile(arr, 99)),
        "max_words": int(arr.max()),
        "chosen_percentile": float(percentile),
        "recommended_max_words": chosen_words,
        "recommended_max_length": chosen_words + 2,  # includes <start> and <end>
        "truncated_captions": truncated,
        "truncated_share": truncated / len(lengths),
    }


def _clean_rows_for_indices(
    hf_dataset,
    indices: Sequence[int],
    split_name: str,
    cleaner: CaptionCleaner,
) -> list[dict]:
    """Build clean caption rows for ``indices`` without decoding images."""
    descs = hf_dataset["description"]
    col_names = getattr(hf_dataset, "column_names", None) or []
    has_file_name = "file_name" in col_names
    has_id = "id" in col_names
    has_label = "label" in col_names
    names = hf_dataset["file_name"] if has_file_name else None
    ids = hf_dataset["id"] if has_id else None
    labels = hf_dataset["label"] if has_label else None

    rows: list[dict] = []
    for idx in indices:
        idx_int = int(idx)
        raw_desc = descs[idx_int]
        cleaned = cleaner.clean_description(raw_desc)
        if not cleaned:
            # Safety fallback so no image ever ends up with zero captions.
            cleaned = [clean_caption(c) for c in split_captions(raw_desc) if clean_caption(c)]
        rows.append(
            {
                "index": idx_int,
                "id": str(ids[idx_int]) if ids is not None else str(idx_int),
                "file_name": names[idx_int] if names is not None else None,
                "label": int(labels[idx_int]) if labels is not None else -1,
                "split": split_name,
                "captions": cleaned,
            }
        )
    return rows


def build_split_clean_tables(
    train_hf,
    test_hf,
    manifest: dict,
    *,
    cleaner: CaptionCleaner | None = None,
    fix_typos: bool = True,
    min_words: int = 3,
    max_words: int = 60,
    drop_duplicates: bool = True,
) -> tuple[dict[str, list[dict]], CaptionCleaner]:
    """Clean train, validation, and test captions with a train-only cleaner."""
    train_idx = manifest_indices(manifest, "train", len(train_hf))
    val_idx = manifest_indices(manifest, "validation", len(train_hf))
    test_idx = list(range(len(test_hf)))

    if cleaner is None:
        all_train_descs = train_hf["description"]
        train_only_descs = [all_train_descs[i] for i in train_idx]
        cleaner = CaptionCleaner(
            fix_typos=fix_typos,
            min_words=min_words,
            max_words=max_words,
            drop_duplicates=drop_duplicates,
        ).fit(train_only_descs)

    tables = {
        "train": _clean_rows_for_indices(train_hf, train_idx, "train", cleaner),
        "validation": _clean_rows_for_indices(train_hf, val_idx, "validation", cleaner),
        "test": _clean_rows_for_indices(test_hf, test_idx, "test", cleaner),
    }
    return tables, cleaner


def save_clean_caption_tables(
    tables: dict[str, list[dict]],
    path: str | Path,
    *,
    metadata: dict | None = None,
) -> Path:
    """Save the combined train/validation/test clean caption table as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata or {}, "splits": tables}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def load_clean_caption_tables(
    path: str | Path, split: str | None = None
) -> list[dict] | dict[str, list[dict]]:
    """Load clean caption rows from JSON (combined or single-split format)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "splits" in payload:
        splits = payload["splits"]
        if split is None:
            return splits
        canonical = _SPLIT_ALIASES.get(split, split)
        if canonical not in splits:
            raise ValueError(f"Split {split!r} not found in {path}; available: {sorted(splits)}")
        return splits[canonical]
    if isinstance(payload, list):
        if split is None:
            return payload
        canonical = _SPLIT_ALIASES.get(split, split)
        if payload and "split" in payload[0]:
            filtered = [row for row in payload if _SPLIT_ALIASES.get(row["split"], row["split"]) == canonical]
            if filtered:
                return filtered
        return payload
    raise ValueError(f"Unrecognised clean caption table format in {path}")


def save_length_distribution_plot(
    lengths_by_split: dict[str, Sequence[int]],
    max_words: int,
    path: str | Path,
) -> Path:
    """Save a histogram of cleaned caption word lengths with the chosen cutoff."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    bins = np.arange(0, 62, 1) - 0.5
    colors = {"train": "#1f77b4", "validation": "#ff7f0e", "test": "#2ca02c"}
    for split_name, lens in lengths_by_split.items():
        ax.hist(
            lens,
            bins=bins,
            density=True,
            alpha=0.45,
            label=f"{split_name} (n={len(lens):,})",
            color=colors.get(split_name),
        )
    ax.axvline(
        max_words,
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=f"95th pct cutoff = {max_words} words ({max_words + 2} tokens)",
    )
    ax.set_xlim(0, 45)
    ax.set_xlabel("Cleaned caption length (words)")
    ax.set_ylabel("Density")
    ax.set_title("CUB-200-2011 Cleaned Caption Length Distribution")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def build_caption_artifacts(
    output_dir: str | Path = DEFAULT_CAPTIONS_DIR,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    *,
    min_freq: int = DEFAULT_MIN_FREQ,
    percentile: float = DEFAULT_LENGTH_PERCENTILE,
    train_hf=None,
    test_hf=None,
    manifest: dict | None = None,
    save_plot: bool = True,
) -> dict:
    """Generate clean caption tables, vocabulary, typo map, and summary stats.

    All fitting (typo corrections, vocabulary frequencies, length percentile)
    uses the training split only.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if manifest is None:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if train_hf is None or test_hf is None:
        from datasets import load_dataset

        if train_hf is None:
            train_hf = load_dataset(TRAIN_DATASET, split="train")
        if test_hf is None:
            test_hf = load_dataset(TEST_DATASET, split="test")

    tables, cleaner = build_split_clean_tables(train_hf, test_hf, manifest)

    captions_by_split = {
        split_name: [cap for row in rows for cap in row["captions"]]
        for split_name, rows in tables.items()
    }
    length_stats = {
        split_name: compute_length_stats(caps, percentile=percentile)
        for split_name, caps in captions_by_split.items()
    }

    max_caption_words = int(length_stats["train"]["recommended_max_words"])
    max_length = int(length_stats["train"]["recommended_max_length"])

    vocab = Vocabulary.build(
        captions_by_split["train"],
        min_freq=min_freq,
        max_caption_words=max_caption_words,
        max_length=max_length,
    )

    unk_by_split = {
        split_name: vocab.unk_stats(caps) for split_name, caps in captions_by_split.items()
    }

    # Frequency-threshold comparison on train/val/test to justify min_freq in the report.
    freq_sweep: dict[str, dict] = {}
    for candidate_freq in (1, 3, 5, 10):
        cand_vocab = Vocabulary.build(captions_by_split["train"], min_freq=candidate_freq)
        freq_sweep[str(candidate_freq)] = {
            "vocab_size": len(cand_vocab),
            "train_unk_rate": cand_vocab.unk_stats(captions_by_split["train"])["unk_rate"],
            "validation_unk_rate": cand_vocab.unk_stats(captions_by_split["validation"])["unk_rate"],
            "test_unk_rate": cand_vocab.unk_stats(captions_by_split["test"])["unk_rate"],
        }

    metadata = {
        "split_manifest": str(manifest_path).replace("\\", "/"),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "cleaner": {
            "fit_split": "train",
            "fix_typos": cleaner.fix_typos,
            "min_words": cleaner.min_words,
            "max_words": cleaner.max_words,
            "drop_duplicates": cleaner.drop_duplicates,
            "num_typo_corrections": len(cleaner.corrections),
        },
        "counts": {split_name: len(rows) for split_name, rows in tables.items()},
    }

    table_path = save_clean_caption_tables(tables, output_dir / "clean_captions.json", metadata=metadata)
    vocab_path = vocab.save(output_dir / "vocab.json")
    corrections_path = output_dir / "typo_corrections.json"
    cleaner.save_corrections(corrections_path)

    plot_path: Path | None = None
    if save_plot:
        lengths_by_split = {
            split_name: [len(tokenize(c)) for c in caps]
            for split_name, caps in captions_by_split.items()
        }
        plot_path = save_length_distribution_plot(
            lengths_by_split, max_caption_words, output_dir / "caption_length_distribution.png"
        )

    summary = {
        "split_manifest": str(manifest_path).replace("\\", "/"),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "images_per_split": {split_name: len(rows) for split_name, rows in tables.items()},
        "captions_per_split": {
            split_name: len(caps) for split_name, caps in captions_by_split.items()
        },
        "empty_caption_images": {
            split_name: sum(1 for row in rows if len(row["captions"]) == 0)
            for split_name, rows in tables.items()
        },
        "typo_corrections_count": len(cleaner.corrections),
        "vocabulary": {
            "built_on_split": "train",
            "min_freq": min_freq,
            "vocab_size": len(vocab),
            "num_words": len(vocab) - len(SPECIAL_TOKENS),
            "special_tokens": list(SPECIAL_TOKENS),
            "max_caption_words": max_caption_words,
            "max_length": max_length,
            "length_percentile": percentile,
        },
        "unk_stats": unk_by_split,
        "length_stats": length_stats,
        "min_freq_comparison": freq_sweep,
        "artifacts": {
            "clean_captions": str(table_path).replace("\\", "/"),
            "vocab": str(vocab_path).replace("\\", "/"),
            "typo_corrections": str(corrections_path).replace("\\", "/"),
            "length_plot": str(plot_path).replace("\\", "/") if plot_path else None,
        },
    }
    stats_path = output_dir / "caption_stats.json"
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# --------------------------------------------------------------------------
# Cached encoder feature loader
# --------------------------------------------------------------------------
class _FeatureStore:
    """Flexible loader for pre-extracted frozen encoder features.

    Supports both single-file per-split caches (recommended on Google Drive)
    and per-image ``.pt`` / ``.npy`` files:

    1. ``<features_dir>/<split>.pt`` (also checks ``val.pt`` for ``validation``):
       - ``torch.Tensor`` of shape ``(N, ...)`` aligned with split rows, OR
       - ``{"features": Tensor, "indices": list[int]}`` (mapped by dataset index), OR
       - ``dict`` mapping ``int(index)``, ``str(index)``, or ``file_name`` -> ``Tensor``.
    2. ``<features_dir>/<split>.npy`` (memory-mapped array of shape ``(N, ...)``).
    3. Per-image files: ``<features_dir>/<split>/<index>.pt`` (or ``.npy``),
       ``<features_dir>/<index>.pt`` (or ``.npy``), or keyed by image stem.
    """

    def __init__(self, features_dir: str | Path, split: str, rows: Sequence[dict]):
        self.root = Path(features_dir)
        self.split = split
        self.rows = rows
        self._split_tensor: torch.Tensor | None = None
        self._split_mmap: np.ndarray | None = None
        self._index_to_pos: dict[int, int] | None = None
        self._mapping: dict | None = None
        self.metadata: dict = {}  # e.g. encoder name and weight fingerprint saved with the cache
        self._load_split_cache()

    def _split_candidates(self) -> list[str]:
        if self.split == "validation":
            return ["val", "validation"]
        return [self.split]

    def _load_split_cache(self) -> None:
        for name in self._split_candidates():
            pt_path = self.root / f"{name}.pt"
            if pt_path.is_file():
                payload = torch.load(pt_path, map_location="cpu", weights_only=False)
                if torch.is_tensor(payload):
                    self._split_tensor = payload
                    return
                if isinstance(payload, dict) and "features" in payload and torch.is_tensor(payload["features"]):
                    self._split_tensor = payload["features"]
                    self.metadata = {k: v for k, v in payload.items() if k not in ("features", "indices")}
                    if "indices" in payload:
                        self._index_to_pos = {
                            int(idx): pos for pos, idx in enumerate(payload["indices"])
                        }
                    return
                if isinstance(payload, dict):
                    self._mapping = payload
                    return
                raise ValueError(f"Unsupported feature cache format in {pt_path}: {type(payload)!r}")

            npy_path = self.root / f"{name}.npy"
            if npy_path.is_file():
                self._split_mmap = np.load(npy_path, mmap_mode="r")
                return

    def _per_image_path(self, row: dict) -> Path | None:
        idx = row["index"]
        stem = Path(row["file_name"]).stem if row.get("file_name") else None
        candidates: list[Path] = []
        for split_dir in self._split_candidates():
            for ext in (".pt", ".npy"):
                candidates.append(self.root / split_dir / f"{idx}{ext}")
                if stem:
                    candidates.append(self.root / split_dir / f"{stem}{ext}")
        for ext in (".pt", ".npy"):
            candidates.append(self.root / f"{idx}{ext}")
            if stem:
                candidates.append(self.root / f"{stem}{ext}")
        for path in candidates:
            if path.is_file():
                return path
        return None

    def get(self, pos: int, row: dict) -> torch.Tensor:
        if self._split_tensor is not None:
            lookup = self._index_to_pos[row["index"]] if self._index_to_pos is not None else pos
            feat = self._split_tensor[lookup]
            return feat.float() if feat.is_floating_point() else feat

        if self._split_mmap is not None:
            return torch.from_numpy(np.array(self._split_mmap[pos], copy=True)).float()

        if self._mapping is not None:
            for key in (row["index"], str(row["index"]), row.get("id"), row.get("file_name")):
                if key is not None and key in self._mapping:
                    val = self._mapping[key]
                    tensor = val if torch.is_tensor(val) else torch.as_tensor(val)
                    return tensor.float() if tensor.is_floating_point() else tensor
            raise KeyError(
                f"Feature for split={self.split!r}, index={row['index']} not found in feature map."
            )

        path = self._per_image_path(row)
        if path is None:
            raise FileNotFoundError(
                f"No cached feature found for split={self.split!r}, index={row['index']} under {self.root}"
            )
        if path.suffix == ".npy":
            return torch.from_numpy(np.load(path)).float()
        tensor = torch.load(path, map_location="cpu", weights_only=False)
        if not torch.is_tensor(tensor):
            raise ValueError(f"Expected tensor in {path}, got {type(tensor)!r}")
        return tensor.float() if tensor.is_floating_point() else tensor


# --------------------------------------------------------------------------
# CaptionDataset and Collate function
# --------------------------------------------------------------------------
class CaptionDataset(Dataset):
    """PyTorch Dataset yielding ``(image_or_feature, token_ids)`` for CUB captioning.

    Agreed interface (Milestone 2 Plan, Section 9)::

        vocab = Vocabulary.load("outputs/captions/vocab.json")
        ds = CaptionDataset("train", vocab, features_dir=None)
        visual, token_ids = ds[0]

    - When ``features_dir`` is ``None``, loads RGB images from Hugging Face
      (or a provided ``hf_dataset``) and applies ``transform`` (deterministic
      Milestone 1 eval transform by default so raw-image mode matches frozen
      cached features; pass ``augment=True`` to enable training augmentations).
    - When ``features_dir`` is provided, loads pre-extracted encoder features
      directly from disk without touching Hugging Face images.
    - During training (``caption_sampling='random'``), samples one of the
      image's ~10 cleaned captions at random on each ``__getitem__`` call. On
      validation and test (``caption_sampling='first'``), selects caption 0
      deterministically. Call ``get_references(i)`` or ``all_references()`` to
      retrieve all cleaned reference captions for BLEU / ROUGE-L evaluation.
    """

    def __init__(
        self,
        split: str = "train",
        vocab: Vocabulary | str | Path = DEFAULT_VOCAB_PATH,
        features_dir: str | Path | None = None,
        *,
        captions_table: str | Path | list[dict] | dict | None = _AUTO,
        hf_dataset=None,
        manifest: dict | None = None,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        image_size: int = 224,
        max_length: int | None = None,
        transform=None,
        augment: bool | None = None,
        eval_resize: str = "squash",
        caption_sampling: str | None = None,
        max_samples: int | None = None,
        seed: int | None = None,
    ):
        if split not in _SPLIT_ALIASES:
            raise ValueError(f"split must be one of {sorted(_SPLIT_ALIASES)}, got {split!r}")
        self.split = _SPLIT_ALIASES[split]
        self.vocab = vocab if isinstance(vocab, Vocabulary) else Vocabulary.load(vocab)
        self.features_dir = Path(features_dir) if features_dir is not None else None
        self.image_size = int(image_size)
        self.max_length = self.vocab.max_length if max_length is None else max_length

        if caption_sampling is None:
            caption_sampling = "random" if self.split == "train" else "first"
        if caption_sampling not in {"random", "first"}:
            raise ValueError(
                f"caption_sampling must be 'random' or 'first', got {caption_sampling!r}"
            )
        self.caption_sampling = caption_sampling
        self._rng = random.Random(seed) if seed is not None else None

        # Resolve caption rows (prefer shared clean table; fall back to hf_dataset).
        self.hf_dataset = hf_dataset
        rows = self._resolve_rows(captions_table, manifest, manifest_path)
        if max_samples is not None:
            rows = rows[:max_samples]
        self.rows = rows
        self.indices = [int(row["index"]) for row in rows]

        # Set up visual source: cached features OR image dataset + transform.
        self._feature_store: _FeatureStore | None = None
        if self.features_dir is not None:
            self._feature_store = _FeatureStore(self.features_dir, self.split, self.rows)
            self.transform = None
        else:
            if self.hf_dataset is None:
                from datasets import load_dataset

                self.hf_dataset = (
                    load_dataset(TEST_DATASET, split="test")
                    if self.split == "test"
                    else load_dataset(TRAIN_DATASET, split="train")
                )
            if transform is not None:
                self.transform = transform
            elif augment:
                self.transform = build_train_transform(image_size=self.image_size)
            else:
                self.transform = build_eval_transform(
                    image_size=self.image_size, resize_mode=eval_resize
                )

    def _resolve_rows(
        self,
        captions_table,
        manifest: dict | None,
        manifest_path: str | Path,
    ) -> list[dict]:
        # 1. Explicit in-memory table (tests or programmatic callers).
        if isinstance(captions_table, list):
            return list(captions_table)
        if isinstance(captions_table, dict):
            splits = captions_table.get("splits", captions_table)
            if self.split not in splits:
                raise ValueError(f"Split {self.split!r} not in captions_table dict.")
            return list(splits[self.split])

        # 2. Pre-generated JSON file (explicit path, or auto when no synthetic hf_dataset given).
        if captions_table is _AUTO:
            if self.hf_dataset is None and DEFAULT_CLEAN_TABLE_PATH.is_file():
                return load_clean_caption_tables(DEFAULT_CLEAN_TABLE_PATH, self.split)
        elif captions_table is not None:
            return load_clean_caption_tables(captions_table, self.split)

        # 3. On-the-fly cleaning from hf_dataset (e.g. offline tests or before table generation).
        if self.hf_dataset is None:
            from datasets import load_dataset

            self.hf_dataset = (
                load_dataset(TEST_DATASET, split="test")
                if self.split == "test"
                else load_dataset(TRAIN_DATASET, split="train")
            )
        if self.split == "test":
            indices = list(range(len(self.hf_dataset)))
        else:
            if manifest is None:
                manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            indices = manifest_indices(manifest, self.split, len(self.hf_dataset))
        cleaner = CaptionCleaner(fix_typos=False, min_words=1, max_words=1000, drop_duplicates=False)
        return _clean_rows_for_indices(self.hf_dataset, indices, self.split, cleaner)

    def __len__(self) -> int:
        return len(self.rows)

    def get_references(self, i: int) -> list[str]:
        """Return all cleaned reference captions for image ``i``."""
        return list(self.rows[i]["captions"])

    def all_references(self) -> list[list[str]]:
        """Return all cleaned reference caption lists in dataset order."""
        return [list(row["captions"]) for row in self.rows]

    @property
    def feature_metadata(self) -> dict:
        """What was saved with the feature cache (encoder name, fingerprint), or {} for raw images."""
        return dict(self._feature_store.metadata) if self._feature_store is not None else {}

    def get_metadata(self, i: int) -> dict:
        """Return index, id, file_name, label, and split for image ``i``."""
        row = self.rows[i]
        return {
            "index": row["index"],
            "id": row.get("id"),
            "file_name": row.get("file_name"),
            "label": row.get("label"),
            "split": row.get("split", self.split),
        }

    def all_visuals(self) -> torch.Tensor:
        """Every image's cached feature map stacked in dataset order, (N, C, H, W), in the cache's dtype.

        Reads the split tensor directly when the cache is one ``<split>.pt``
        file (float16 stays float16, so the whole split fits on a GPU), else
        stacks the items one by one.
        """
        store = self._feature_store
        if store is None:
            raise ValueError("all_visuals() needs cached features (features_dir).")
        if store._split_tensor is not None:
            if store._index_to_pos is not None:
                positions = [store._index_to_pos[int(row["index"])] for row in self.rows]
            else:
                positions = list(range(len(self.rows)))
            return store._split_tensor[torch.tensor(positions, dtype=torch.long)]
        return torch.stack([self._load_visual(i) for i in range(len(self))])

    def _pick_caption(self, captions: Sequence[str]) -> str:
        if not captions:
            return ""
        if self.caption_sampling == "random" and len(captions) > 1:
            if self._rng is not None:
                choice = self._rng.randrange(len(captions))
            else:
                choice = int(torch.randint(len(captions), (1,)).item())
            return captions[choice]
        return captions[0]

    def _load_visual(self, i: int) -> torch.Tensor:
        row = self.rows[i]
        if self._feature_store is not None:
            return self._feature_store.get(i, row)
        image = self.hf_dataset[row["index"]]["image"]
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.transform(image)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        visual = self._load_visual(i)
        caption = self._pick_caption(self.rows[i]["captions"])
        ids = self.vocab.encode(caption, add_special_tokens=True, max_length=self.max_length)
        return visual, torch.tensor(ids, dtype=torch.long)


class CaptionCollator:
    """Picklable batch collator that stacks visuals and pads token IDs with ``<pad>``."""

    def __init__(self, pad_id: int = 0, *, return_lengths: bool = True):
        self.pad_id = int(pad_id)
        self.return_lengths = bool(return_lengths)

    def __call__(
        self, batch: Sequence[tuple[torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, ...]:
        if not batch:
            raise ValueError("Cannot collate an empty batch.")
        visuals = torch.stack([item[0] for item in batch], dim=0)
        captions = [item[1] for item in batch]
        lengths = torch.tensor([len(seq) for seq in captions], dtype=torch.long)
        padded = pad_sequence(captions, batch_first=True, padding_value=self.pad_id)
        if self.return_lengths:
            return visuals, padded, lengths
        return visuals, padded


def collate_captions(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int = 0,
    *,
    return_lengths: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Collate ``(visual, token_ids)`` items into ``(visuals, padded_ids, lengths)``."""
    return CaptionCollator(pad_id=pad_id, return_lengths=return_lengths)(batch)


def caption_dataset_from_config(
    config: dict,
    split: str = "train",
    *,
    vocab: Vocabulary | None = None,
    hf_dataset=None,
    manifest: dict | None = None,
    features_dir: str | Path | None = _AUTO,
    max_samples: int | None = _AUTO,
) -> CaptionDataset:
    """Build a ``CaptionDataset`` directly from a parsed ``configs/caption.yaml`` dict."""
    data = config.get("data", {})
    resolved_vocab = vocab if vocab is not None else Vocabulary.load(data.get("vocab_path", DEFAULT_VOCAB_PATH))
    resolved_features = data.get("features_dir") if features_dir is _AUTO else features_dir
    if resolved_features is not None and not Path(resolved_features).exists():
        warnings.warn(f"features_dir {resolved_features} does not exist; reading raw images and "
                      "encoding them on the fly instead of using cached features.", stacklevel=2)
        resolved_features = None
    if max_samples is _AUTO:
        canonical = _SPLIT_ALIASES.get(split, split)
        max_samples = (
            data.get("max_train_samples")
            if canonical == "train"
            else data.get("max_val_samples")
            if canonical == "validation"
            else data.get("max_test_samples")
        )
    table = data.get("captions_table", DEFAULT_CLEAN_TABLE_PATH) if hf_dataset is None else _AUTO
    return CaptionDataset(
        split=split,
        vocab=resolved_vocab,
        features_dir=resolved_features,
        captions_table=table,
        hf_dataset=hf_dataset,
        manifest=manifest,
        manifest_path=data.get("split_manifest", DEFAULT_MANIFEST),
        image_size=int(data.get("image_size", 224)),
        max_length=data.get("max_length"),
        eval_resize=data.get("eval_resize", "squash"),
        max_samples=max_samples,
    )


def get_caption_dataloaders(
    vocab: Vocabulary | str | Path = DEFAULT_VOCAB_PATH,
    *,
    batch_size: int = 64,
    features_dir: str | Path | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    include_test: bool = False,
    return_lengths: bool = True,
    **dataset_kwargs,
) -> tuple[DataLoader, ...]:
    """Return ``(train_loader, val_loader)``, plus ``test_loader`` if ``include_test=True``."""
    resolved_vocab = vocab if isinstance(vocab, Vocabulary) else Vocabulary.load(vocab)
    collator = CaptionCollator(pad_id=resolved_vocab.pad_id, return_lengths=return_lengths)

    def _make_loader(split: str, shuffle: bool) -> DataLoader:
        ds = CaptionDataset(split, resolved_vocab, features_dir=features_dir, **dataset_kwargs)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collator,
            drop_last=False,
        )

    loaders = [_make_loader("train", True), _make_loader("val", False)]
    if include_test:
        loaders.append(_make_loader("test", False))
    return tuple(loaders)


# --------------------------------------------------------------------------
# CLI entry point to build shared clean captions + vocabulary artifacts
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build clean caption tables, training-only vocabulary, and length statistics."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CAPTIONS_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--min-freq", type=int, default=DEFAULT_MIN_FREQ)
    parser.add_argument("--percentile", type=float, default=DEFAULT_LENGTH_PERCENTILE)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    summary = build_caption_artifacts(
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        min_freq=args.min_freq,
        percentile=args.percentile,
        save_plot=not args.no_plot,
    )
    vocab_info = summary["vocabulary"]
    print(
        f"Vocabulary built from train split: {vocab_info['vocab_size']} tokens "
        f"(min_freq={vocab_info['min_freq']}), max_caption_words={vocab_info['max_caption_words']} "
        f"(p{vocab_info['length_percentile']:.0f}) -> max_length={vocab_info['max_length']} tokens."
    )
    for split_name in ("train", "validation", "test"):
        u = summary["unk_stats"][split_name]
        l = summary["length_stats"][split_name]
        print(
            f"  {split_name:10s}: {summary['images_per_split'][split_name]:4d} images, "
            f"{l['num_captions']:5d} captions | words mean={l['mean_words']:.2f}, "
            f"p95={l['p95_words']:.0f}, max={l['max_words']} | "
            f"<unk>={u['unk_tokens']}/{u['total_tokens']} ({100 * u['unk_rate']:.3f}%)"
        )
    print(f"Artifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
