"""Choose caption decoding settings on VALIDATION only (Milestone 2, Task 2.2).

    python -m src.caption_decoding_search --config configs/caption_cider.yaml \
        --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0_cider/best_model.pth

Tries every combination of beam size, length penalty and n-gram blocking in
the grid on the 1,200 validation images, scores each with BLEU-1..4, ROUGE-L,
CIDEr-D and the share of distinct captions, and keeps the best by validation
CIDEr-D (ties: BLEU-4). The choice goes to ``decoding_choice.json`` next to the
checkpoint and the whole grid to ``decoding_search.csv``. The test set is never
read here; the single test run then uses the chosen settings
(``python -m src.evaluate_caption ... --use-decoding-choice``), and
``predict_caption`` picks them up too. ``train_caption`` runs this search at the
end of training when ``decoding_search.enabled`` is true.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import torch
import yaml

from src.caption_inference import DECODING_CHOICE_FILE
from src.metrics_caption import caption_metrics

DEFAULT_GRID = {"beam_size": [1, 2, 3, 5], "length_penalty": [0.0, 0.5, 1.0], "no_repeat_ngram_size": [0, 3]}
SETTING_KEYS = ("beam_size", "length_penalty", "no_repeat_ngram_size")


def grid_settings(grid: dict | None = None) -> list[dict]:
    """Every combination; greedy (beam 1) has no length penalty, so it is tried once per n-gram setting."""
    grid = {**DEFAULT_GRID, **{k: v for k, v in (grid or {}).items() if k in SETTING_KEYS}}
    settings, seen = [], set()
    for beam, penalty, ngram in itertools.product(grid["beam_size"], grid["length_penalty"],
                                                  grid["no_repeat_ngram_size"]):
        beam, penalty, ngram = int(beam), (0.0 if int(beam) <= 1 else float(penalty)), int(ngram)
        if (beam, penalty, ngram) not in seen:
            seen.add((beam, penalty, ngram))
            settings.append({"beam_size": beam, "length_penalty": penalty, "no_repeat_ngram_size": ngram})
    return settings


def search_decoding(decoder, features: torch.Tensor, references: list[list[str]], vocab, output_dir: str | Path,
                    grid: dict | None = None, metric: str = "cider", max_length: int = 27,
                    batch_size: int = 256) -> dict:
    """Score every grid setting on validation; save and return the best (by ``metric``)."""
    from src.training.train_caption import generate_from_features

    if metric not in {"cider", "bleu4", "rouge_l"}:
        raise ValueError(f"metric must be cider, bleu4 or rouge_l, got {metric!r}")
    rows = []
    for setting in grid_settings(grid):
        started = time.time()
        hyps = generate_from_features(decoder, features, vocab, max_length=max_length, batch_size=batch_size,
                                      **setting)
        scores = caption_metrics(hyps, references)
        row = {**setting, **scores, "distinct": len(set(hyps)) / len(hyps),
               "mean_words": sum(len(h.split()) for h in hyps) / len(hyps),
               "seconds": round(time.time() - started, 1)}
        rows.append(row)
        print(f"  beam {setting['beam_size']} | length penalty {setting['length_penalty']:.1f} | "
              f"no-repeat {setting['no_repeat_ngram_size']} -> CIDEr-D {scores['cider']:.4f} "
              f"BLEU-4 {scores['bleu4']:.4f} ROUGE-L {scores['rouge_l']:.4f} distinct {row['distinct']:.2f} "
              f"({row['seconds']}s)")
    best = max(rows, key=lambda r: (r[metric], r["bleu4"]))
    chosen = {k: best[k] for k in SETTING_KEYS}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "decoding_search.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"selected_by": f"validation {metric}", "split": "validation", "n_images": len(references),
              "chosen": chosen, "chosen_scores": {k: v for k, v in best.items() if k not in SETTING_KEYS},
              "grid": rows}
    (output_dir / DECODING_CHOICE_FILE).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Chosen on validation {metric}: {chosen} -> {output_dir / DECODING_CHOICE_FILE}")
    return result


def main() -> None:
    from src.caption_inference import load_caption_decoder
    from src.training.train_caption import DEFAULTS, CachedSplit, _merge, caption_dataset_from_config

    parser = argparse.ArgumentParser(description="Choose caption decoding settings on validation only.")
    parser.add_argument("--config", type=Path, default=Path("configs/caption_cider.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metric", default="cider", choices=["cider", "bleu4", "rouge_l"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int, help="Debug only: first N validation images.")
    args = parser.parse_args()
    config = _merge(DEFAULTS, yaml.safe_load(args.config.read_text(encoding="utf-8")) or {})
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    decoder, vocab, meta = load_caption_decoder(args.checkpoint, None, device)
    max_length = int(meta.get("max_length") or config["data"]["max_length"])
    dataset = caption_dataset_from_config(config, "validation", vocab=vocab, max_samples=args.max_samples)
    if dataset.features_dir is None:
        raise SystemExit("Validation features are not cached; set data.features_dir to the cache folder.")
    val = CachedSplit(dataset, vocab, device, max_length)
    search_decoding(decoder, val.features, val.references, vocab, args.checkpoint.parent,
                    grid=config.get("decoding_search"), metric=args.metric, max_length=max_length)


if __name__ == "__main__":
    main()
