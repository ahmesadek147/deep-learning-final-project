"""Final test-set evaluation of the caption decoder (Milestone 2, Task 2.2).

    # once: cache the test features with the same frozen encoder used in training
    python -m src.training.train_caption --config configs/caption.yaml --cache-only
    # once: evaluate the validation-selected checkpoint with beam size 3
    python -m src.cli evaluate --task caption --config configs/caption.yaml --beam-size 3 \
        --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0/best_model.pth
    # CIDEr-D follow-up: decoding settings chosen on validation, separate output folder
    python -m src.evaluate_caption --config configs/caption_cider.yaml --use-decoding-choice \
        --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0_cider/best_model.pth \
        --output-dir outputs/evaluation/caption_cider

What it does, in order:

1. Loads the decoder chosen on validation (best val BLEU-4) and checks that the
   cached test features come from the same frozen encoder as the training
   features (weight fingerprint), so the decoder reads the "language" it learned.
2. Captions every test image with beam search (``beam_size``, 3 by default; the
   greedy-vs-beam choice was made on validation in ``decoding_comparison.json``).
3. Builds two baselines from the TRAINING split only:

   - ``nearest_neighbour`` (Devlin et al. 2015, cited in the course slides:
     "Nearest Neighbor with ConvNet features works well"): find the k training
     images whose frozen-encoder features (global average pooled, cosine
     similarity) are closest, and return the "consensus" caption among their
     captions, i.e. the one most similar (TF-IDF n-gram cosine, as in CIDEr)
     to all the others. k is chosen on VALIDATION, then applied to test once.
   - ``prior_caption``: the single most typical training caption, returned for
     every image without looking at it. If the model barely beats this, the
     metric is rewarding the CUB caption template, not the image.

4. Scores everything with the project metrics (corpus BLEU-1..4, ROUGE-L and
   CIDEr-D, all ~10 references per image) and compares the model with each
   baseline image by image (sentence BLEU-4, ROUGE-L and CIDEr-D, paired
   bootstrap 95% CI). CIDEr-D matters most on CUB: BLEU rewards the shared
   caption template, CIDEr-D down-weights it.
5. Reports caption diversity: how many captions are distinct, how many words
   are used, and how many captions are copied verbatim from training.
6. Writes ``metrics.json``, ``captions.csv``, ``results_table.md`` and the
   figures ``caption_examples_good.png``, ``caption_examples_bad.png`` and
   ``attention_example.png`` (where the decoder looks for each word).

References are the cleaned table used for validation (``clean_captions.json``).
When the raw CUB test captions can be loaded, the scores against them (only
lower-cased, no typo fixes, nothing dropped) are reported as well, to show
that cleaning the references did not inflate the numbers.
"""
from __future__ import annotations

import argparse
import csv
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from src.data.caption_dataset import TEST_DATASET, TRAIN_DATASET, CaptionDataset, caption_dataset_from_config
from src.data.captions import clean_caption, split_captions
from src.final_evaluation_protocol import (
    claim_test_run,
    describe_checkpoint,
    paired_bootstrap,
    save_json,
    utc_timestamp,
    write_results_table,
)
from src.metrics_caption import caption_metrics, cider, rouge_l, tokenize_caption

DEFAULT_OUTPUT_DIR = Path("outputs/evaluation/caption")
METRICS = ("bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "cider")
HIGHER_IS_BETTER = {metric: True for metric in METRICS}
NN_K_VALUES = (1, 3, 5, 10)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def cached_split(config: dict, split: str, vocab, max_samples: int | None = None) -> CaptionDataset:
    """A split read from the feature cache; refuses to silently fall back to raw images."""
    features_dir = Path(config["data"].get("features_dir") or "")
    file_name = {"train": "train.pt", "validation": "val.pt", "test": "test.pt"}[split]
    if not (features_dir / file_name).is_file():
        raise FileNotFoundError(
            f"{features_dir / file_name} is missing. Cache the features first with the same encoder: "
            "python -m src.training.train_caption --config configs/caption.yaml --cache-only")
    return caption_dataset_from_config(config, split, vocab=vocab, features_dir=str(features_dir),
                                       max_samples=max_samples)


@torch.no_grad()
def pooled_features(dataset: CaptionDataset) -> torch.Tensor:
    """(N, C) global-average-pooled encoder features, L2-normalised for cosine similarity."""
    pooled = torch.stack([dataset[i][0].float().flatten(1).mean(dim=1) for i in range(len(dataset))])
    return torch.nn.functional.normalize(pooled, dim=1)


def training_encoder_fingerprint(meta: dict) -> float | None:
    """Fingerprint of the encoder the decoder was trained with.

    Saved in the checkpoint when training created the feature cache; otherwise
    recomputed from the encoder checkpoint path saved in the metadata.
    """
    if meta.get("encoder_fingerprint") is not None:
        return float(meta["encoder_fingerprint"])
    path = meta.get("encoder_checkpoint")
    if not path or not Path(path).is_file():
        return None
    from src.models.encoder_adapter import build_encoder
    from src.training.train_caption import encoder_fingerprint

    return encoder_fingerprint(build_encoder(meta["encoder_name"], path, freeze=True))


def check_same_encoder(meta: dict, *datasets: CaptionDataset) -> list[str]:
    """Raise if a feature cache was made by a different encoder than the decoder saw in training."""
    expected = training_encoder_fingerprint(meta)
    notes = []
    for dataset in datasets:
        found = dataset.feature_metadata.get("encoder_fingerprint")
        if expected is None or found is None:
            notes.append(f"{dataset.split}: encoder fingerprint not stored, could not verify the encoder")
        elif not np.isclose(found, expected, rtol=1e-9, atol=1e-6):
            raise ValueError(
                f"The {dataset.split} features were cached with a different encoder (fingerprint {found}) "
                f"than the one used to train the decoder ({expected}). Re-cache them with the training encoder.")
        else:
            notes.append(f"{dataset.split}: encoder fingerprint matches the training encoder")
    return notes


# --------------------------------------------------------------------------
# Baselines (training data only)
# --------------------------------------------------------------------------
class CaptionConsensus:
    """TF-IDF over word 1- to 4-grams, fitted on training captions (the idea behind CIDEr).

    Two captions are similar when they share n-grams that are rare in the
    training set ("red crown") rather than ones every caption has ("this bird").
    """

    def __init__(self, train_captions: list[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 4), token_pattern=r"(?u)\b[\w']+\b", sublinear_tf=True)
        self.vectorizer.fit(train_captions)

    def vectors(self, captions: list[str]):
        return self.vectorizer.transform(captions)  # rows are L2-normalised

    @staticmethod
    def most_central(vectors) -> int:
        """Index of the row with the highest mean cosine similarity to the other rows."""
        if vectors.shape[0] == 1:
            return 0
        similarity = (vectors @ vectors.T).toarray()
        np.fill_diagonal(similarity, 0.0)
        return int(similarity.sum(axis=1).argmax())


class NearestNeighbourCaptioner:
    """Devlin et al. (2015): caption an image with the consensus caption of its k nearest training images."""

    def __init__(self, train_features: torch.Tensor, train_captions: list[list[str]], consensus: CaptionConsensus):
        self.train_features = train_features
        self.train_captions = train_captions
        self.consensus = consensus
        flat = [caption for captions in train_captions for caption in captions]
        self.vectors = consensus.vectors(flat).tocsr()
        self.offsets = np.cumsum([0] + [len(captions) for captions in train_captions])

    def neighbours(self, query_features: torch.Tensor, k: int) -> np.ndarray:
        """(N, k) indices of the most similar training images (cosine of pooled features)."""
        similarity = query_features @ self.train_features.T
        return similarity.topk(min(k, similarity.shape[1]), dim=1).indices.numpy()

    def caption(self, query_features: torch.Tensor, k: int) -> list[str]:
        from scipy.sparse import vstack

        results = []
        for row in self.neighbours(query_features, k):
            blocks = [self.vectors[self.offsets[i]:self.offsets[i + 1]] for i in row]
            candidates = [caption for i in row for caption in self.train_captions[i]]
            results.append(candidates[self.consensus.most_central(vstack(blocks))])
        return results


def choose_k_on_validation(captioner: NearestNeighbourCaptioner, val_features: torch.Tensor,
                           val_references: list[list[str]], k_values=NN_K_VALUES) -> tuple[int, dict[int, float]]:
    """Pick k by validation BLEU-4 (course rule: hyperparameters are set on validation)."""
    scores = {k: caption_metrics(captioner.caption(val_features, k), val_references)["bleu4"] for k in k_values}
    return max(scores, key=scores.get), scores


def prior_caption(train_captions: list[list[str]], consensus: CaptionConsensus) -> str:
    """The training caption closest to the average training caption (TF-IDF centroid)."""
    flat = [caption for captions in train_captions for caption in captions]
    vectors = consensus.vectors(flat)
    centroid = np.asarray(vectors.mean(axis=0)).ravel()
    return flat[int(np.asarray(vectors @ centroid).ravel().argmax())]


# --------------------------------------------------------------------------
# Scores and statistics
# --------------------------------------------------------------------------
def per_image_scores(hyps: list[str], refs: list[list[str]]) -> dict[str, np.ndarray]:
    """Sentence BLEU-4 (smoothing method 1), ROUGE-L and CIDEr-D for every image, to rank and pair images."""
    smooth = SmoothingFunction().method1
    bleu4 = [sentence_bleu([tokenize_caption(r) for r in image_refs], tokenize_caption(hyp),
                           smoothing_function=smooth) for hyp, image_refs in zip(hyps, refs)]
    return {"sentence_bleu4": np.asarray(bleu4), "rouge_l": np.asarray(rouge_l(hyps, refs, reduction="none")),
            "cider": np.asarray(cider(hyps, refs, reduction="none"))}


def diversity(hyps: list[str], train_captions: list[list[str]]) -> dict:
    """How varied the captions are, and how many are copied word for word from training."""
    tokens = [tokenize_caption(h) for h in hyps]
    seen = {" ".join(tokenize_caption(c)) for captions in train_captions for c in captions}
    joined = [" ".join(t) for t in tokens]
    counts = Counter(joined)
    return {
        "distinct_caption_fraction": len(counts) / max(len(hyps), 1),
        "most_common_caption": counts.most_common(1)[0][0] if counts else "",
        "most_common_caption_fraction": counts.most_common(1)[0][1] / len(hyps) if counts else 0.0,
        "distinct_words": len({w for t in tokens for w in t}),
        "mean_length_words": float(np.mean([len(t) for t in tokens])) if tokens else 0.0,
        "copied_from_training_fraction": sum(j in seen for j in joined) / max(len(hyps), 1),
    }


def raw_test_references(hf_dataset, dataset: CaptionDataset) -> list[list[str]]:
    """The original CUB captions of each image, only lower-cased (no typo fixes, nothing dropped)."""
    descriptions = hf_dataset["description"]
    return [[clean_caption(c) for c in split_captions(descriptions[row["index"]]) if clean_caption(c)]
            for row in dataset.rows]


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _eval_image(hf_dataset, index: int, config: dict):
    from src.data.augmentation import build_eval_transform

    data = config.get("data", {})
    transform = build_eval_transform(int(data.get("image_size", 224)), normalize=False,
                                     resize_mode=data.get("eval_resize", "squash"))
    image = hf_dataset[int(index)]["image"].convert("RGB")
    return transform(image).permute(1, 2, 0).numpy()


def save_caption_examples(positions: list[int], dataset: CaptionDataset, captions: dict[str, list[str]],
                          scores: np.ndarray, hf_dataset, config: dict, title: str, path: Path) -> Path:
    """Image | generated captions (model and nearest neighbour) and three human references."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(positions), 2, figsize=(12, 2.9 * len(positions)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 2.6]})
    for row, position in enumerate(positions):
        index = dataset.rows[position]["index"]
        if hf_dataset is not None:
            axes[row, 0].imshow(_eval_image(hf_dataset, index, config))
        axes[row, 0].set_title(f"test image #{index}", fontsize=9)
        axes[row, 0].axis("off")
        lines = [f"{name}: {text[position]}" for name, text in captions.items()]
        lines[0] += f"   [sentence BLEU-4 {scores[position]:.2f}]"
        lines += [f"reference {i + 1}: {ref}" for i, ref in enumerate(dataset.get_references(position)[:3])]
        wrapped = "\n".join(textwrap.fill(line, 95, subsequent_indent="    ") for line in lines)
        axes[row, 1].text(0.0, 0.5, wrapped, va="center", ha="left", fontsize=9, family="monospace")
        axes[row, 1].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


@torch.no_grad()
def save_attention_example(decoder, dataset: CaptionDataset, position: int, vocab, hf_dataset, config: dict,
                           device: torch.device, path: Path, max_words: int = 11) -> Path:
    """Where the decoder looks for each word (course slides: "Visualize attention weights").

    Greedy decoding is used here because it gives one attention map per word;
    the colour shows the softmax weight of each of the 7x7 regions, upsampled.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.caption_inference import greedy_decode

    features = dataset[position][0].unsqueeze(0).to(device)
    ids, alphas = greedy_decode(decoder, features, vocab.start_id, vocab.end_id,
                                max_length=int(config["data"].get("max_length", 27)), return_attention=True)
    words = [vocab.itos[i] for i in ids[0]][:max_words]
    grid = int(round(alphas.shape[-1] ** 0.5))
    image = _eval_image(hf_dataset, dataset.rows[position]["index"], config) if hf_dataset is not None else None
    columns = 6
    rows = (len(words) + 1 + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    if image is not None:
        axes[0, 0].imshow(image)
    axes[0, 0].set_title("input", fontsize=9)
    for k, word in enumerate(words, start=1):
        ax = axes.flat[k]
        weights = alphas[0, k - 1].reshape(1, 1, grid, grid).float()
        size = image.shape[:2] if image is not None else (224, 224)
        heat = torch.nn.functional.interpolate(weights, size=size, mode="bilinear", align_corners=False)[0, 0]
        if image is not None:
            ax.imshow(image)
        ax.imshow(heat.cpu().numpy(), cmap="jet", alpha=0.45 if image is not None else 1.0)
        ax.set_title(word, fontsize=10)
    fig.suptitle("Attention per generated word (greedy decoding)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def save_captions_csv(dataset: CaptionDataset, captions: dict[str, list[str]], scores: dict[str, np.ndarray],
                      path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_index", *captions, "model_sentence_bleu4", "model_rouge_l", "reference_1"])
        for position, row in enumerate(dataset.rows):
            writer.writerow([row["index"], *(text[position] for text in captions.values()),
                             f"{scores['sentence_bleu4'][position]:.4f}", f"{scores['rouge_l'][position]:.4f}",
                             dataset.get_references(position)[0]])
    return path


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def _load_hf(split: str):
    """Raw CUB images and captions for figures and the raw-reference check (None if unavailable)."""
    try:
        from datasets import load_dataset

        return load_dataset(TEST_DATASET, split="test") if split == "test" else load_dataset(TRAIN_DATASET, split="train")
    except Exception as error:  # offline: figures without photos, no raw-reference check
        print(f"Could not load the raw CUB {split} data ({error}); figures will have no photos.")
        return None


def evaluate_caption(config: dict, checkpoint: str | Path, output_dir: str | Path = DEFAULT_OUTPUT_DIR,
                     device: str = "auto", beam_size: int = 3, force: bool = False,
                     max_samples: int | None = None, split: str = "test", nn_k_values=NN_K_VALUES,
                     n_examples: int = 4, hf_dataset=None, vocab_path: str | Path | None = None,
                     length_penalty: float = 0.7, no_repeat_ngram_size: int = 0,
                     decoding_source: str = "fixed", rerank: dict | None = None) -> dict:
    """Evaluate one validation-selected caption checkpoint on the official test split, once.

    ``split="val"`` runs the same pipeline on validation into ``<output_dir>_val_smoke``
    to check the code without spending the test run. ``hf_dataset`` (raw CUB
    images and captions of that split) is loaded automatically when omitted.
    ``length_penalty`` and ``no_repeat_ngram_size`` are the beam-search length
    normalisation and n-gram blocking (defaults: the original 0.7 and off).
    ``rerank`` (from ``rerank_choice.json``, chosen on validation) switches on
    consensus reranking of the beam candidates with the nearest TRAINING
    images' captions (``src.caption_rerank``).
    """
    from src.caption_inference import load_caption_decoder
    from src.training.train_caption import generate_for_dataset

    if split not in {"test", "val"}:
        raise ValueError(f"split must be 'test' or 'val', got {split!r}")
    split_name = "test" if split == "test" else "validation"
    if split == "test":
        output_dir = claim_test_run(output_dir, force=force)
    else:
        output_dir = Path(f"{output_dir}_val_smoke")
        output_dir.mkdir(parents=True, exist_ok=True)
    target = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                          else ("cpu" if device == "auto" else device))

    decoder, vocab, meta = load_caption_decoder(checkpoint, vocab_path, target)
    max_length = int(meta.get("max_length") or config["data"].get("max_length", 27))
    train_ds = cached_split(config, "train", vocab)
    val_ds = cached_split(config, "validation", vocab)
    eval_ds = cached_split(config, split_name, vocab, max_samples=max_samples)
    encoder_notes = check_same_encoder(meta, train_ds, val_ds, eval_ds)

    if rerank:
        from src.caption_rerank import ConsensusReranker, pooled, rerank_captions

        print(f"Captioning {len(eval_ds)} {split_name} images with consensus reranking {rerank} ...")
        beam_size, length_penalty = int(rerank["beam_size"]), float(rerank["length_penalty"])
        no_repeat_ngram_size = int(rerank.get("no_repeat_ngram_size", 0))
        reranker = ConsensusReranker(pooled(train_ds.all_visuals()), train_ds.all_references())
        model_hyps = rerank_captions(decoder, eval_ds.all_visuals().to(target), vocab, reranker, rerank, max_length)
    else:
        print(f"Captioning {len(eval_ds)} {split_name} images with beam size {beam_size}, length penalty "
              f"{length_penalty}, n-gram blocking {no_repeat_ngram_size} ...")
        model_hyps = generate_for_dataset(decoder, eval_ds, vocab, target, beam_size=beam_size,
                                          max_length=max_length, length_penalty=length_penalty,
                                          no_repeat_ngram_size=no_repeat_ngram_size)

    print("Nearest-neighbour baseline: choosing k on validation ...")
    train_captions = train_ds.all_references()
    consensus = CaptionConsensus([c for captions in train_captions for c in captions])
    neighbour = NearestNeighbourCaptioner(pooled_features(train_ds), train_captions, consensus)
    best_k, k_scores = choose_k_on_validation(neighbour, pooled_features(val_ds), val_ds.all_references(),
                                              nn_k_values)
    nn_hyps = neighbour.caption(pooled_features(eval_ds), best_k)
    prior = prior_caption(train_captions, consensus)

    model_name = "model_rerank" if rerank else (f"model_beam{beam_size}" if beam_size > 1 else "model_greedy")
    captions = {model_name: model_hyps, f"nearest_neighbour_k{best_k}": nn_hyps,
                "prior_caption": [prior] * len(eval_ds)}
    stage = meta.get("training_stage", "cross_entropy")
    kinds = {model_name: f"ours (LSTM + attention, {meta['encoder_name']} encoder, frozen"
                         + (", self-critical CIDEr-D fine-tuning)" if stage == "self_critical" else ")")
                         + (f" + consensus reranking with the {rerank['k']} nearest training images"
                            if rerank else ""),
             f"nearest_neighbour_k{best_k}": "baseline: Devlin et al. 2015, k chosen on val",
             "prior_caption": "baseline: one typical training caption for every image"}
    references = eval_ds.all_references()
    methods = {name: {"kind": kinds[name], **caption_metrics(hyps, references)} for name, hyps in captions.items()}

    scores = {name: per_image_scores(hyps, references) for name, hyps in captions.items()}
    nn_name = f"nearest_neighbour_k{best_k}"
    paired = {f"{model_name}_minus_{other}": {metric: paired_bootstrap(scores[model_name][metric],
                                                                       scores[other][metric])
                                              for metric in ("sentence_bleu4", "rouge_l", "cider")}
              for other in (nn_name, "prior_caption")}

    hf_dataset = hf_dataset if hf_dataset is not None else _load_hf(split)
    raw_check = None
    if hf_dataset is not None:
        raw_refs = raw_test_references(hf_dataset, eval_ds)
        raw_check = {name: caption_metrics(hyps, raw_refs) for name, hyps in captions.items()}

    order = np.argsort(scores[model_name]["sentence_bleu4"])
    n = min(n_examples, len(order))
    shown = {model_name: model_hyps, nn_name: nn_hyps}
    figures = {
        "good": save_caption_examples(order[::-1][:n].tolist(), eval_ds, shown, scores[model_name]["sentence_bleu4"],
                                      hf_dataset, config, f"Best model captions on CUB {split_name}",
                                      output_dir / "caption_examples_good.png"),
        "bad": save_caption_examples(order[:n].tolist(), eval_ds, shown, scores[model_name]["sentence_bleu4"],
                                     hf_dataset, config, f"Worst model captions on CUB {split_name}",
                                     output_dir / "caption_examples_bad.png"),
        "attention": save_attention_example(decoder, eval_ds, int(order[-1]), vocab, hf_dataset, config, target,
                                            output_dir / "attention_example.png"),
    }
    captions_csv = save_captions_csv(eval_ds, captions, scores[model_name], output_dir / "captions.csv")

    result = {
        "task": "caption",
        "evaluated_at": utc_timestamp(),
        "split": ("Multimodal-Fatima/CUB_test (official test split, used once)" if split == "test"
                  else "validation (pipeline check only, not a reported result)"),
        "n_images": len(eval_ds),
        "beam_size": beam_size,
        "length_penalty": length_penalty,
        "no_repeat_ngram_size": no_repeat_ngram_size,
        "decoding_settings_source": decoding_source,
        "consensus_rerank": rerank or None,
        "training_stage": stage,
        "max_length": max_length,
        "checkpoint": describe_checkpoint(checkpoint, {"epoch": meta.get("epoch"), "scores": meta.get("scores")}),
        "encoder_check": encoder_notes,
        "references": "cleaned table (outputs/captions/clean_captions.json), all captions of each image",
        "methods": methods,
        "nearest_neighbour_k_selection_on_validation_bleu4": {str(k): v for k, v in k_scores.items()},
        "prior_caption_text": prior,
        "paired_comparisons": paired,
        "paired_note": "per-image sentence BLEU-4 / ROUGE-L; corpus BLEU in 'methods' is the headline number",
        "diversity": {name: diversity(hyps, train_captions) for name, hyps in captions.items()}
                     | {"human_reference_1": diversity([r[0] for r in references], train_captions)},
        "raw_reference_check": raw_check,
        "output_dir": str(output_dir),
        "files": {"captions": str(captions_csv), **{k: str(v) for k, v in figures.items()}},
    }
    save_json(result, output_dir / "metrics.json")
    write_results_table(output_dir, METRICS, f"Captioning on CUB {split_name} (corpus BLEU, ROUGE-L, CIDEr-D)",
                        HIGHER_IS_BETTER)
    _print_summary(result)
    return result


def _print_summary(result: dict) -> None:
    print(f"\n{'method':<26}" + "".join(f"{m:>9}" for m in METRICS))  # cider is on a 0-10 scale
    for name, row in result["methods"].items():
        print(f"{name:<26}" + "".join(f"{row[m]:>9.4f}" for m in METRICS))
    print(f"\nPrior caption: \"{result['prior_caption_text']}\"")
    for name, stats in result["diversity"].items():
        print(f"{name:<26} distinct {stats['distinct_caption_fraction']:.1%}, "
              f"copied from train {stats['copied_from_training_fraction']:.1%}, words {stats['distinct_words']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the caption decoder on CUB test, once.")
    parser.add_argument("--config", type=Path, default=Path("configs/caption.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--beam-size", type=int, default=None, help="Beam width (default 3).")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split", choices=["test", "val"], default="test",
                        help="'val' checks the pipeline without using the test set.")
    parser.add_argument("--max-samples", type=int, help="Debug only: score the first N images.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing result (crash re-runs only).")
    parser.add_argument("--length-penalty", type=float, default=None, help="Beam length penalty (default 0.7).")
    parser.add_argument("--no-repeat-ngram", type=int, default=None, help="n-gram blocking size (default 0 = off).")
    parser.add_argument("--use-decoding-choice", action="store_true",
                        help="Take beam size, length penalty and n-gram blocking from decoding_choice.json next to "
                             "the checkpoint (chosen on validation by src.caption_decoding_search).")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    evaluate_caption(config, args.checkpoint, args.output_dir, device=args.device, force=args.force,
                     max_samples=args.max_samples, split=args.split, **decoding_arguments(args, parser.error))


def decoding_arguments(args: argparse.Namespace, error) -> dict:
    """Beam size, length penalty, n-gram blocking (and where they came from) from the command line."""
    beam = getattr(args, "beam_size", None)
    penalty, ngram, source, rerank = 0.7, 0, "fixed", None
    if getattr(args, "use_decoding_choice", False):
        from src.caption_inference import load_decoding_choice

        choice = load_decoding_choice(args.checkpoint)
        if not choice:
            error(f"No decoding_choice.json next to {args.checkpoint}; run src.caption_decoding_search first.")
        beam, penalty, ngram = choice["beam_size"], choice["length_penalty"], choice["no_repeat_ngram_size"]
        source = "decoding_choice.json (chosen on validation)"
        from src.caption_rerank import load_rerank_choice

        rerank = load_rerank_choice(args.checkpoint) or None
        if rerank:
            source = "rerank_choice.json (chosen on validation)"
    if getattr(args, "length_penalty", None) is not None:
        penalty, source = args.length_penalty, "command line"
    if getattr(args, "no_repeat_ngram", None) is not None:
        ngram, source = args.no_repeat_ngram, "command line"
    return {"beam_size": int(beam if beam is not None else 3), "length_penalty": float(penalty),
            "no_repeat_ngram_size": int(ngram), "decoding_source": source, "rerank": rerank}


if __name__ == "__main__":
    main()
