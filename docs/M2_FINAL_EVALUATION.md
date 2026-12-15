# Milestone 2: final test evaluation, baselines and open-source comparison

Code: `src/evaluate_colorization.py`, `src/evaluate_caption.py`, `src/final_evaluation_protocol.py`,
`src/benchmarks/zhang_colorization.py`, `src/benchmarks/blip_caption.py`.
Tests: `tests/test_m2_final_evaluation.py`. Commands: `scripts/run_m2_final_evaluation.sh`.

## Protocol (course rule: choose on validation, test once)

- **Checkpoints are fixed before the test set is opened.** Colorization: best validation PSNR
  (`unet_effb0_finetune`, val PSNR 24.75). Captioning: best validation BLEU-4, decoded with beam
  size 3 because beam beat greedy on validation (`decoding_comparison.json`, val BLEU-4 0.681).
- **One test run per model.** Each evaluator refuses to write into a folder that already holds
  `metrics.json` unless `--force` is given. `--force` exists for a crashed run or a bug in the
  evaluation code, not for trying another checkpoint.
- **Pipeline checks never touch test.** `--eval-split val --max-eval-samples 64` runs the same
  code on validation into `<folder>_val_smoke/`.
- **Traceability.** `metrics.json` stores the checkpoint SHA-256, its epoch, the validation scores
  that selected it, the date and every setting that affects the numbers.
- **Baseline hyperparameters use training and validation data only.** The average colour is the
  mean a, b of the training pixels; the nearest-neighbour k is chosen on validation BLEU-4.

## Colorization

| Method | What it predicts for a and b |
|---|---|
| `model` | U-Net output on the P5 EfficientNet-B0 encoder |
| `grayscale` | 0 everywhere: the input itself, the "do nothing" baseline |
| `average_colour` | the training-set mean a, b on every pixel |
| `zhang_eccv16` | Zhang et al. (ECCV 2016), ImageNet-trained, never trained on CUB |

All methods get the same true L channel at the same 224 x 224 geometry, and the RGB image is
rebuilt with the same `lab_to_rgb`. Only the predicted colour can make two scores differ.

**Read the grayscale row first.** PSNR of the grey input is already in the low 20s dB on natural
photos, because L carries most of the signal. A model that predicts washed-out colours can sit
very close to it. The paired comparison answers the real question: on how many test images does
the model beat grey, and is the mean gain's 95% interval above zero?

Outputs in `outputs/evaluation/colorization/`: `metrics.json`, `per_image.csv`,
`results_table.md`, `best_psnr.png` and `worst_psnr.png` (grayscale / predicted / original),
`psnr_gain_over_grayscale.png`, and `open_source_zhang_eccv16.json`.

## Captioning

| Method | Caption for each test image |
|---|---|
| `model_beam3` | LSTM + attention decoder on frozen EfficientNet-B0 features, beam size 3 |
| `nearest_neighbour_k*` | Devlin et al. (2015): the consensus caption of the k most similar training images (cosine of pooled encoder features); consensus = highest mean TF-IDF n-gram cosine to the other candidates |
| `prior_caption` | one typical training caption, the same for every image |
| `blip_zero_shot` | BLIP base, no training on CUB |

**Why `prior_caption` matters.** CUB captions follow one template and each image has about 10
references, so BLEU is high even for a caption that ignores the image. Measured on validation
with the committed caption table: the prior caption "this bird has wings that are black and has a
white belly" scores BLEU-4 0.621 and CIDEr-D 0.326, against the model's validation BLEU-4 of
0.681. CIDEr-D, which down-weights n-grams shared by all captions, is therefore reported next to
BLEU and used in the paired comparisons. The gap between
`model_beam3` and `prior_caption` is what the model learned from the image. The gap between
`model_beam3` and `nearest_neighbour` shows whether generating new sentences beats retrieving
an old one with the same encoder features.

**Diversity.** `metrics.json` reports, for every method and for the human references, the share of
distinct captions, the most common caption, the number of distinct words and the share of
captions copied word for word from training. A decoder that repeats a few safe sentences can
score well on BLEU and still be poor.

**References.** Scores use the cleaned reference table that validation used. When the raw CUB test
captions can be loaded, `raw_reference_check` repeats the scores against the original captions
(lower-cased only, nothing fixed or dropped), to show that cleaning did not inflate the numbers.

**Attention figure.** `attention_example.png` shows the 7 x 7 attention weights for every word of
the best test caption (greedy decoding, which gives one map per word).

Outputs in `outputs/evaluation/caption/`: `metrics.json`, `captions.csv`, `results_table.md`,
`caption_examples_good.png`, `caption_examples_bad.png`, `attention_example.png`, and
`open_source_blip.json`.

## Fair comparison with open-source models

Published numbers use other splits, resolutions and metric code, so they are not comparable with
ours. Both open-source models are run on exactly our test images and scored with our metric
functions. Caveats for the report: Zhang's model and BLIP were trained on far more data (ImageNet
and web image-text pairs) and never on CUB; ImageNet contains some photos that also appear in
CUB, which can favour ImageNet-trained models (our encoder included); BLIP writes in a different
style from CUB annotators, so a low BLEU does not mean a wrong caption.

## References

- Devlin et al. *Exploring Nearest Neighbor Approaches for Image Captioning.* arXiv 2015.
- Zhang, Isola, Efros. *Colorful Image Colorization.* ECCV 2016.
- Li, Li, Xiong, Hoi. *BLIP: Bootstrapping Language-Image Pre-training.* ICML 2022.
- Vedantam et al. *CIDEr: Consensus-based Image Description Evaluation.* CVPR 2015.
