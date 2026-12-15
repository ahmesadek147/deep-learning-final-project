"""Zero-shot BLIP captioning on our CUB test split, scored with our metrics.

    !pip install -q transformers
    !python -m src.benchmarks.blip_caption --config configs/caption.yaml

BLIP (Li et al., 2022) is a large vision-language model pre-trained on about
129 M web image-text pairs. It is used "zero-shot": no training on CUB at all.
Its captions are scored against the same cleaned CUB references, with the same
``src.metrics_caption`` code and on the same test images as our model, so the
numbers sit in the same table.

Expect BLIP to score low on BLEU even when it is right: it writes web-style
captions ("a bird sitting on a branch") while CUB annotators describe parts
and colours ("this bird has a red crown and white belly"). That gap is the
point of the comparison: a small model trained on the target caption style can
beat a much larger general model on n-gram metrics. Look at the example
captions next to the scores before drawing conclusions.

Decoding uses beam size 3, like our model, and at most 30 new tokens.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Sequence

import torch
import yaml

from src.data.caption_dataset import DEFAULT_CLEAN_TABLE_PATH, TEST_DATASET, CaptionDataset, Vocabulary
from src.evaluate_caption import DEFAULT_OUTPUT_DIR, HIGHER_IS_BETTER, METRICS, diversity
from src.final_evaluation_protocol import claim_test_run, save_json, utc_timestamp, write_results_table
from src.metrics_caption import caption_metrics

BLIP_MODEL = "Salesforce/blip-image-captioning-base"

#: A captioner turns a batch of PIL images into one caption string per image.
Captioner = Callable[[Sequence], list[str]]


def build_blip_captioner(model_name: str = BLIP_MODEL, device: str = "auto", beam_size: int = 3,
                         max_new_tokens: int = 30) -> Captioner:
    """Hugging Face BLIP, downloaded on first use; returns a batch captioning function."""
    from transformers import BlipForConditionalGeneration, BlipProcessor

    target = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                          else ("cpu" if device == "auto" else device))
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name).to(target).eval()

    @torch.no_grad()
    def caption(images: Sequence) -> list[str]:
        inputs = processor(images=list(images), return_tensors="pt").to(target)
        ids = model.generate(**inputs, num_beams=beam_size, max_new_tokens=max_new_tokens)
        return [text.strip() for text in processor.batch_decode(ids, skip_special_tokens=True)]

    return caption


def run_blip_benchmark(config: dict, output_dir: str | Path = DEFAULT_OUTPUT_DIR, device: str = "auto",
                       force: bool = False, max_samples: int | None = None, batch_size: int = 32,
                       captioner: Captioner | None = None, hf_dataset=None) -> dict:
    """Caption the CUB test images with BLIP and score them; writes ``open_source_blip.json``."""
    output_dir = claim_test_run(output_dir, result_file="open_source_blip.json", force=force)
    data = config.get("data", {})
    vocab = Vocabulary.load(data.get("vocab_path", "outputs/captions/vocab.json"))
    if hf_dataset is None:
        from datasets import load_dataset

        hf_dataset = load_dataset(TEST_DATASET, split="test")
    # Same rows and the same cleaned references as evaluate_caption; images come from hf_dataset.
    test_ds = CaptionDataset("test", vocab, features_dir=None, hf_dataset=hf_dataset, max_samples=max_samples,
                             captions_table=data.get("captions_table", DEFAULT_CLEAN_TABLE_PATH))
    captioner = captioner or build_blip_captioner(device=device)

    hyps: list[str] = []
    for start in range(0, len(test_ds), batch_size):
        rows = test_ds.rows[start:start + batch_size]
        images = [hf_dataset[int(row["index"])]["image"].convert("RGB") for row in rows]
        hyps.extend(captioner(images))
        print(f"\rBLIP: {len(hyps)}/{len(test_ds)} images", end="", flush=True)
    print()

    references = test_ds.all_references()
    result = {
        "task": "caption",
        "evaluated_at": utc_timestamp(),
        "split": "Multimodal-Fatima/CUB_test (official test split)",
        "n_images": len(test_ds),
        "model": BLIP_MODEL,
        "methods": {"blip_zero_shot": {"kind": "open source: BLIP base, zero-shot (no CUB training)",
                                       **caption_metrics(hyps, references)}},
        "diversity": {"blip_zero_shot": diversity(hyps, [])},
        "examples": [{"image_index": row["index"], "blip": hyp, "reference_1": refs[0]}
                     for row, hyp, refs in list(zip(test_ds.rows, hyps, references))[:20]],
    }
    save_json(result, output_dir / "open_source_blip.json")
    write_results_table(output_dir, METRICS, "Captioning on CUB test (corpus BLEU, ROUGE-L, CIDEr-D)",
                        HIGHER_IS_BETTER)
    scores = result["methods"]["blip_zero_shot"]
    print(f"BLIP zero-shot: BLEU-4 {scores['bleu4']:.4f} | ROUGE-L {scores['rouge_l']:.4f} "
          f"on {len(test_ds)} test images")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot BLIP captioning on our CUB test split.")
    parser.add_argument("--config", type=Path, default=Path("configs/caption.yaml"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    run_blip_benchmark(config, args.output_dir, args.device, args.force, args.max_samples, args.batch_size)


if __name__ == "__main__":
    main()
