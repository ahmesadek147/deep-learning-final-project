# Milestone 2: final test evaluation, baselines and open-source comparison

Code: `src/evaluate_colorization.py`, `src/evaluate_caption.py`, `src/final_evaluation_protocol.py`,
`src/benchmarks/zhang_colorization.py`, `src/benchmarks/blip_caption.py`.
Tests: `tests/test_m2_final_evaluation.py`. Commands: `scripts/run_m2_final_evaluation.sh`.

## Protocol (course rule: choose on validation, test once)

- **Checkpoints are fixed before the test set is opened.** Colorization: best validation PSNR
  (`unet_effb0_finetune`, val PSNR 24.75). Captioning, first run: best validation BLEU-4, decoded with
  beam size 3 because beam beat greedy on validation (`decoding_comparison.json`, val BLEU-4 0.681).
  Captioning, final model: the CIDEr-D follow-up below, every setting chosen on validation CIDEr-D.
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

## Results (official CUB test split, evaluated once on 2026-12-15)

Evidence: `outputs/evaluation/colorization/`, `outputs/evaluation/caption/` (metrics, per-image
scores, figures) and `outputs/m2_training/` (training histories, curves and summaries of every
run). Each `metrics.json` holds the SHA-256 of the evaluated checkpoint.

### Colorization (5,790 colour test images; 4 grayscale photos skipped)

Model selection on validation: the fine-tuned encoder (`unet_effb0_finetune`, val PSNR 24.75 dB at
epoch 20) beat the frozen encoder (`unet_effb0_frozen`, 24.46 dB at epoch 17), so only the
fine-tuned model was evaluated on test.

| Method | PSNR (dB) ↑ | MAE ↓ | SSIM ↑ |
|---|---:|---:|---:|
| **U-Net, fine-tuned P5 EfficientNet-B0 encoder** | **24.57** | **0.0447** | **0.9350** |
| Grayscale input (a = b = 0) | 22.71 | 0.0587 | 0.9264 |
| Average training colour | 22.84 | 0.0564 | 0.9259 |

- Paired over the same images, the model beats grayscale by **+1.86 dB** (95% CI +1.77 to +1.96) and
  is better on **75.3%** of test images; against the average colour, +1.74 dB (CI +1.64 to +1.83).
  The model learned colour, not just a safe constant.
- Test PSNR (24.57) is close to validation (24.75), so the selection did not overfit validation.
- SSIM barely moves (0.926 → 0.935) because every method keeps the true L channel; it confirms the
  structure is preserved and says little about colour quality, as expected.
- `worst_psnr.png` shows the typical L1 failure: when a bird could plausibly be several colours, the
  model predicts a desaturated average (brownish/greyish) instead of a confident wrong colour.

### Captioning, first run (5,794 test images, beam size 3, ~10 references each)

The final captioning model is the follow-up in the next section (test CIDEr-D 0.835). This first run
is kept as the result it improves on, and its analysis is what motivated the follow-up.

| Method | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D |
|---|---:|---:|---:|---:|
| **LSTM + attention, beam 3** | 0.915 | **0.668** | **0.745** | 0.712 |
| Nearest neighbour (Devlin et al., k = 10 chosen on val) | 0.921 | 0.665 | 0.741 | **0.777** |
| Prior caption (same caption for every image) | 0.899 | 0.606 | 0.713 | 0.329 |

- **The model clearly uses the image**: against the image-blind prior caption it gains +0.38 CIDEr-D
  per image (CI +0.37 to +0.40) and +0.06 BLEU-4.
- **It does not beat retrieval.** BLEU-4 and ROUGE-L are a statistical tie with the nearest
  neighbour (BLEU-4 difference +0.003, CI −0.003 to +0.009), and nearest neighbour is better on
  CIDEr-D (−0.065, CI −0.076 to −0.053).
- **Why: the decoder collapsed onto the caption template.** Only 1.9% of its test captions are
  distinct, 23% of all images get "this bird has wings that are brown and has a white belly", and
  97.7% of its captions are copied word for word from training (human captions: 99.2% distinct).
  Beam search and BLEU-4-based checkpoint selection both reward the safest, most frequent sentence:
  on validation, beam 3 raised BLEU-4 from 0.575 (greedy) to 0.681 while making captions even more
  generic. CIDEr-D exposes this because it down-weights n-grams that every caption shares.
- Scores against the raw, uncleaned CUB captions are almost identical (model BLEU-4 0.668,
  CIDEr-D 0.755), so cleaning the references did not inflate the numbers.
- `attention_example.png` shows attention following the bird for content words ("yellow", "belly")
  and spreading to the background for function words ("a", "with"), as in Show, Attend and Tell.

**What would fix the captioning model (future work, not tuned on test):** select checkpoints by
validation CIDEr-D instead of BLEU-4, reduce the beam's preference for short generic sentences
(higher length penalty or diverse beam search), and add a penalty on repeated captions or
scheduled sampling, then re-evaluate on validation before any new test run.

### Final captioning model: training and selecting for CIDEr-D (test run once on 2026-12-16)

The fixes listed above were tried as a separate experiment (`configs/caption_cider.yaml`,
`docs/M2_CAPTION_CIDER.md`). The decoder architecture, frozen encoder features, splits and
vocabulary are the same. Every choice was made on validation, and the result was written to its own
folder, `outputs/evaluation/caption_cider/` (training evidence in
`outputs/m2_training/caption_lstm_attn_cider/`), so the run above stays untouched. The experiment
was planned after the result above was known, but nothing was tuned on test.

What changed: every training caption each epoch (instead of one per image), label smoothing 0.1,
checkpoint and early stopping on validation CIDEr-D, self-critical sequence training on a CIDEr-D
reward (Rennie et al. 2017), decoding settings chosen on validation CIDEr-D, and consensus
reranking of the beam candidates with the captions of the 20 nearest training images (Devlin et
al. 2015), kept because it beat plain decoding on validation.

| Method | BLEU-4 | ROUGE-L | CIDEr-D | Distinct captions |
|---|---:|---:|---:|---:|
| **Final model (CIDEr-D selection + SCST + consensus reranking)** | **0.687** | **0.756** | **0.835** | 2.3% |
| First run (BLEU-4 selection, beam 3) | 0.668 | 0.745 | 0.712 | 1.9% |
| Nearest neighbour (k = 10) | 0.665 | 0.741 | 0.777 | 6.6% |
| Prior caption | 0.606 | 0.713 | 0.329 | 0.0% |

- CIDEr-D rises by +0.123 (0.712 → 0.835), and the model now beats nearest-neighbour retrieval on
  all three paired comparisons: CIDEr-D +0.058 (95% CI +0.048 to +0.068), sentence BLEU-4 +0.024
  (+0.018 to +0.029), ROUGE-L +0.015 (+0.012 to +0.018). Before, it lost on CIDEr-D (−0.065).
  Paired against the original model on the same images: CIDEr-D +0.123 (+0.113 to +0.133),
  sentence BLEU-4 +0.020 (+0.016 to +0.024), ROUGE-L +0.011 (+0.009 to +0.014).
- Validation CIDEr-D: 0.786 after cross-entropy, 0.837 after self-critical training, 0.845 after
  reranking. Test: 0.835.
- Diversity barely moved (2.3% distinct captions, 35 words, 97% copied from training): the model
  now picks the right template and attribute words for more birds, but it still writes CUB
  template sentences.

### Open-source comparison (same test images, same metric code)

| Colorization method | PSNR (dB) ↑ | MAE ↓ | SSIM ↑ |
|---|---:|---:|---:|
| **Ours (U-Net, fine-tuned P5 encoder)** | **24.57** | **0.0447** | **0.9350** |
| Zhang et al. ECCV16 (ImageNet-trained, zero-shot on CUB) | 22.07 | 0.0578 | 0.9204 |
| Grayscale input | 22.71 | 0.0587 | 0.9264 |

Zhang et al.'s classification-loss model predicts vivid, saturated colours by design (it was built
to avoid the washed-out L1 average). On CUB that bold guess is often the wrong colour for the
species, and PSNR punishes a confident wrong colour more than a grey one, so it lands 0.6 dB below
the grayscale input and 2.5 dB below our CUB-trained model (paired: +2.50 dB for ours, 95% CI
+2.40 to +2.60, ours better on 74% of images). The comparison shows the value of
training on the target domain, and also a known limit of PSNR: it prefers cautious colours over
vivid ones, so the figures should be judged alongside the numbers.

| Captioning method | BLEU-4 ↑ | ROUGE-L ↑ | CIDEr-D ↑ | Distinct captions |
|---|---:|---:|---:|---:|
| **Ours, final model (CIDEr-D selection + SCST + consensus reranking)** | **0.687** | **0.756** | **0.835** | 2.3% |
| Ours, first run (LSTM + attention, beam 3) | 0.668 | 0.745 | 0.712 | 1.9% |
| Nearest neighbour (k = 10) | 0.665 | 0.741 | 0.777 | 6.6% |
| BLIP base, zero-shot | 0.075 | 0.330 | 0.034 | 25.0% |

BLIP writes short, fluent web-style captions ("a small bird perched on a branch of a tree",
"a bird flying over the ocean"), describing the scene rather than the plumage. CUB references
describe parts and colours, so BLIP shares almost no n-grams with them and scores near zero, even
though many of its captions are correct. This is the clearest evidence in the project that n-gram
metrics measure agreement with the annotation style: a small model trained on CUB captions wins by
an order of magnitude, while BLIP's captions are about ten times more varied than our final model's (25% vs 2.3%
distinct).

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
- Rennie et al. *Self-critical Sequence Training for Image Captioning.* CVPR 2017.
- Luo. *A Better Variant of Self-Critical Sequence Training.* arXiv 2020.
