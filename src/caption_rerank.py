"""Consensus reranking of beam-search captions (optional decoding step, chosen on VALIDATION).

    python -m src.caption_rerank --config configs/caption_cider.yaml \
        --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0_cider/best_model.pth

The decoder proposes several captions per image (the ``n_best`` finished beams).
Instead of keeping the one with the highest log-probability, keep the one that
agrees most with what people wrote about the most similar TRAINING images
(Devlin et al., 2015, "Exploring Nearest Neighbor Approaches for Image
Captioning", consensus reranking; Mao et al., 2015):

    score(c) = mean CIDEr-D of c against the captions of each of the k nearest
               training images  +  weight x length-normalised log p(c)

Nearest = highest cosine similarity of the frozen encoder's globally pooled
features, exactly as in the nearest-neighbour baseline of
``src.evaluate_caption``. CIDEr-D uses the training references' document
frequencies (``src.metrics_caption.CiderD``). Only training images and
captions are used to rerank, so nothing leaks from validation or test.

The search tries beam size x length penalty x k x weight on the 1,200
validation images and writes ``rerank_choice.json`` next to the checkpoint.
``use_rerank`` is true only if the best reranked setting beats the plain
decoding chosen in ``decoding_choice.json`` on validation CIDEr-D. The single
test run (``src.evaluate_caption --use-decoding-choice``) then follows that
choice.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.caption_inference import beam_search_batch, load_decoding_choice
from src.metrics_caption import CiderD, caption_metrics, cider

RERANK_CHOICE_FILE = "rerank_choice.json"
DEFAULT_RERANK_GRID = {"beam_size": [5, 8], "length_penalty": [1.0, 2.0], "k": [10, 20, 30, 40],
                       "weight": [0.0, 0.5, 1.0, 2.0]}


def pooled(features: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
    """(N, C, H, W) feature maps -> (N, C) L2-normalised global-average-pooled float32 vectors."""
    chunks = [chunk.float().mean(dim=(2, 3)) for chunk in features.split(batch_size)]
    return torch.nn.functional.normalize(torch.cat(chunks), dim=1)


class ConsensusReranker:
    """Score candidate captions by CIDEr-D agreement with the captions of the nearest training images."""

    def __init__(self, train_pooled: torch.Tensor, train_references: list[list[str]], scorer: CiderD | None = None):
        if len(train_pooled) != len(train_references):
            raise ValueError("One pooled feature vector per training image is needed.")
        self.train_pooled = train_pooled
        self.scorer = scorer or CiderD(train_references)
        self.cache: dict | None = None  # (caption, neighbour) -> CIDEr-D, switched on during the search

    def neighbours(self, query_pooled: torch.Tensor, k: int, batch_size: int = 1024) -> np.ndarray:
        """(Q, k) indices of the most similar training images, most similar first."""
        train = self.train_pooled.to(query_pooled.device)
        rows = [(chunk @ train.T).topk(min(k, len(train)), dim=1).indices.cpu()
                for chunk in query_pooled.split(batch_size)]
        return torch.cat(rows).numpy()

    def agreement(self, captions: list[str], neighbours: np.ndarray) -> np.ndarray:
        """(len(captions), k) CIDEr-D of each caption against each neighbour's references."""
        if self.cache is None:
            return np.array([[self.scorer.score(caption, int(j)) for j in neighbours] for caption in captions])
        rows = []
        for caption in captions:
            row = []
            for j in neighbours:
                key = (caption, int(j))
                if key not in self.cache:
                    self.cache[key] = self.scorer.score(caption, int(j))
                row.append(self.cache[key])
            rows.append(row)
        return np.array(rows)


@torch.no_grad()
def beam_candidates(decoder, features: torch.Tensor, vocab, beam_size: int, length_penalty: float,
                    no_repeat_ngram_size: int, max_length: int, n_best: int | None = None,
                    batch_size: int = 256) -> list[list[tuple[float, str]]]:
    """Up to ``n_best`` (2 x beam by default) (normalised log-prob, caption) candidates per image."""
    decoder.eval()
    n_best = n_best or 2 * beam_size
    out = []
    for chunk in features.split(batch_size):
        for candidates in beam_search_batch(decoder, chunk.float(), vocab.start_id, vocab.end_id, beam_size,
                                            max_length, length_penalty, no_repeat_ngram_size, n_best=n_best):
            seen, unique = set(), []
            for score, ids in candidates:
                text = vocab.decode(ids)
                if text not in seen:
                    seen.add(text)
                    unique.append((float(score), text))
            out.append(unique or [(0.0, "")])
    return out


def choose(candidates: list[list[tuple[float, str]]], agreements: list[np.ndarray], k: int,
           weight: float) -> list[str]:
    """Per image, the candidate with the best consensus (mean over the first k neighbours) + weight x log p."""
    chosen = []
    for image_candidates, agreement in zip(candidates, agreements):
        totals = agreement[:, :k].mean(axis=1) + weight * np.array([score for score, _ in image_candidates])
        chosen.append(image_candidates[int(np.argmax(totals))][1])
    return chosen


def rerank_captions(decoder, features: torch.Tensor, vocab, reranker: ConsensusReranker, setting: dict,
                    max_length: int) -> list[str]:
    """Captions for ``features`` with one reranking setting (beam_size, length_penalty, no_repeat_ngram_size, k, weight)."""
    candidates = beam_candidates(decoder, features, vocab, int(setting["beam_size"]),
                                 float(setting["length_penalty"]), int(setting.get("no_repeat_ngram_size", 0)),
                                 max_length)
    neighbours = reranker.neighbours(pooled(features), int(setting["k"]))
    agreements = [reranker.agreement([c for _, c in image], row) for image, row in zip(candidates, neighbours)]
    return choose(candidates, agreements, int(setting["k"]), float(setting["weight"]))


def search_rerank(decoder, val_features: torch.Tensor, val_references: list[list[str]], train_features: torch.Tensor,
                  train_references: list[list[str]], vocab, output_dir: str | Path, max_length: int = 27,
                  grid: dict | None = None, no_repeat_ngram_size: int | None = None,
                  plain_val_cider: float | None = None) -> dict:
    """Try every reranking setting on validation; save the best and whether it beats plain decoding."""
    grid = {**DEFAULT_RERANK_GRID, **(grid or {})}
    output_dir = Path(output_dir)
    plain = load_decoding_choice(output_dir / "best_model.pth")
    ngram = int(plain.get("no_repeat_ngram_size", 0) if no_repeat_ngram_size is None else no_repeat_ngram_size)
    if plain_val_cider is None:
        saved = output_dir / "decoding_choice.json"
        plain_val_cider = (json.loads(saved.read_text(encoding="utf-8"))["chosen_scores"]["cider"]
                           if saved.is_file() else float("-inf"))
    reranker = ConsensusReranker(pooled(train_features), train_references)
    reranker.cache = {}
    k_max = max(int(k) for k in grid["k"])
    neighbours = reranker.neighbours(pooled(val_features), k_max)
    rows = []
    for beam, penalty in itertools.product(grid["beam_size"], grid["length_penalty"]):
        started = time.time()
        candidates = beam_candidates(decoder, val_features, vocab, int(beam), float(penalty), ngram, max_length)
        agreements = [reranker.agreement([c for _, c in image], row) for image, row in zip(candidates, neighbours)]
        for k, weight in itertools.product(grid["k"], grid["weight"]):
            hyps = choose(candidates, agreements, int(k), float(weight))
            rows.append({"beam_size": int(beam), "length_penalty": float(penalty), "no_repeat_ngram_size": ngram,
                         "k": int(k), "weight": float(weight), "cider": cider(hyps, val_references),
                         "distinct": len(set(hyps)) / len(hyps)})
        best_here = max((r for r in rows if r["beam_size"] == beam and r["length_penalty"] == penalty),
                        key=lambda r: r["cider"])
        print(f"  rerank beam {beam} | length penalty {penalty} -> best CIDEr-D {best_here['cider']:.4f} "
              f"(k {best_here['k']}, weight {best_here['weight']}) ({time.time() - started:.0f}s)")
    best = max(rows, key=lambda r: r["cider"])
    setting = {key: best[key] for key in ("beam_size", "length_penalty", "no_repeat_ngram_size", "k", "weight")}
    hyps = rerank_captions(decoder, val_features, vocab, reranker, setting, max_length)
    scores = {**caption_metrics(hyps, val_references), "distinct": len(set(hyps)) / len(hyps)}
    result = {"selected_by": "validation cider", "split": "validation", "n_images": len(val_references),
              "use_rerank": bool(scores["cider"] > plain_val_cider), "chosen": setting,
              "chosen_scores": scores, "plain_decoding_val_cider": plain_val_cider, "grid": rows}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RERANK_CHOICE_FILE).write_text(json.dumps(result, indent=2), encoding="utf-8")
    verdict = "use it" if result["use_rerank"] else "keep plain decoding"
    print(f"Reranking on validation: CIDEr-D {scores['cider']:.4f} vs plain {plain_val_cider:.4f} -> {verdict} "
          f"({setting}) -> {output_dir / RERANK_CHOICE_FILE}")
    return result


def load_rerank_choice(checkpoint_path: str | Path) -> dict:
    """The reranking setting chosen on validation, or {} when there is none or it lost to plain decoding."""
    path = Path(checkpoint_path).parent / RERANK_CHOICE_FILE
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return dict(payload["chosen"]) if payload.get("use_rerank") else {}


def main() -> None:
    import yaml

    from src.caption_inference import load_caption_decoder
    from src.training.train_caption import DEFAULTS, CachedSplit, _merge, caption_dataset_from_config

    parser = argparse.ArgumentParser(description="Choose consensus reranking settings on validation only.")
    parser.add_argument("--config", type=Path, default=Path("configs/caption_cider.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int, help="Debug only: first N validation images.")
    args = parser.parse_args()
    config = _merge(DEFAULTS, yaml.safe_load(args.config.read_text(encoding="utf-8")) or {})
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    decoder, vocab, meta = load_caption_decoder(args.checkpoint, None, device)
    max_length = int(meta.get("max_length") or config["data"]["max_length"])
    splits = {}
    for name, limit in (("train", None), ("validation", args.max_samples)):
        dataset = caption_dataset_from_config(config, name, vocab=vocab, max_samples=limit)
        if dataset.features_dir is None:
            raise SystemExit(f"{name} features are not cached; set data.features_dir to the cache folder.")
        splits[name] = CachedSplit(dataset, vocab, device, max_length)
    plain = None
    if args.max_samples:  # the saved plain score is for all of validation; recompute it on the subset
        from src.training.train_caption import generate_from_features

        choice = load_decoding_choice(args.checkpoint)
        plain = cider(generate_from_features(decoder, splits["validation"].features, vocab, max_length=max_length,
                                             **choice), splits["validation"].references)
    search_rerank(decoder, splits["validation"].features, splits["validation"].references, splits["train"].features,
                  splits["train"].references, vocab, args.checkpoint.parent, max_length=max_length,
                  plain_val_cider=plain)


if __name__ == "__main__":
    main()
