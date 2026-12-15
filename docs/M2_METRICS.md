# Milestone 2: colorization data and metrics

Notes for the report (sections 2, 7 and 9). Code: `src/data/colorization.py`,
`src/metrics_colorization.py`, `src/metrics_caption.py`. Tests:
`tests/test_colorization_data.py`, `tests/test_m2_metrics.py`.

## Colorization data

**Pairs.** Each colour photo becomes one pair. It is resized (train: random crop and
flip), converted to CIE Lab (D65, sRGB, `kornia.color`), and split into:

- **input**: the lightness L, shown to the encoder as a grey RGB image (L kept, a = b = 0,
  converted back to sRGB, 3 equal channels) and normalised with the ImageNet mean/std
  used in Milestone 1. The encoder was trained on sRGB colour photos, so a grey image in
  the same sRGB space is the input closest to what it has seen.
- **target**: the colour channels a and b divided by 110, so they lie in [-1, 1] (every
  sRGB colour has a in [-86, 98] and b in [-108, 95]) and match a `tanh` output.

**Why Lab, not RGB.** L carries all brightness and edges, so the model predicts only 2
colour channels and the output keeps the input's sharpness. Expect slightly washed-out
(brownish or greyish) colours with an L1 loss: when a bird could be red or blue, the
average is the safest guess.

**Augmentation.** Geometric only (Milestone 1 RandomResizedCrop with scale 0.6-1.0, and
horizontal flip), applied to the colour photo before the L/ab split so input and target
always line up. No colour jitter, since it would change the target colours.

**Splits.** Train 4,794 and validation 1,200 from the v2 manifest
(`outputs/splits/cub_train_val_v2_seed42.json`), the same as Milestone 1. Test is the
official CUB_test (5,794), used once per final model. Photos stored without colour
(4 in CUB_train per the Milestone 1 audit) are skipped: they have no colour to learn.
`python -m src.data.colorization` prints which rows were skipped.

## Colorization metrics (RGB in [0, 1], one score per image, then the mean)

**MAE (mean absolute error).** This is the average absolute difference per pixel and
channel between the predicted and true RGB image. It runs from 0 to 1, and lower is
better. An MAE of 0.05 means that the colours are off by 5% of the full range on average
(about 13 of 255 levels). It treats every error equally, so it reads like "how far off
the colours are on average".

**PSNR (peak signal-to-noise ratio, dB).** PSNR is `10 * log10(1 / MSE)`. Higher is
better. Because it is built on the squared error, large mistakes (for example a red
breast predicted blue) cost much more than many small ones. +1 dB is about 21% less
squared error. Identical images give infinite PSNR, which is capped at 100 dB so averages
stay finite. On natural photos, automatic colorization typically lands in the low-to-mid
20s dB, and the grayscale input itself (doing nothing) is often not far below. That
makes the "do nothing" baseline important: measure it on CUB with these same functions,
and show that the model beats it before claiming that it learned colour.

**SSIM (structural similarity, optional).** SSIM compares local brightness, contrast and
structure in 11x11 Gaussian windows. It runs up to 1, and higher is better. Our model
keeps the input L, so structure is mostly preserved and SSIM is usually high (> 0.9) even
for poor colours. It is a weak signal for colour quality, so report it next to PSNR and
MAE, not instead of them.

**Limits of all three.** They reward closeness to *this* photo's colours. A plausible but
different colour (a bird coloured as a similar species) is counted as an error. That is
why colorization is also judged by looking at the grids of grayscale, predicted and
original images.

## Captioning metrics (10 human references per image)

Captions are cleaned with the Milestone 1 `clean_caption` (lowercase, punctuation removed)
before scoring, so the generated and reference captions are tokenised the same way.

**BLEU-1...4 (corpus BLEU, nltk, smoothing method 1).** BLEU-n is the share of the
generated caption's 1- to n-word sequences that appear in *any* of the 10 references.
Repeated words are not counted twice. The score is multiplied by a brevity penalty when
captions are shorter than the references. It runs from 0 to 1 (papers print x100), and
higher is better. BLEU-1 measures word choice ("brown", "wings"), and BLEU-4 measures
fluent 4-word phrases ("has a white belly"). Counts are summed over the whole test set
before dividing (corpus BLEU), which is the standard for captioning. BLEU-4 is the strict
headline number. On CUB, absolute BLEU is much higher than on COCO because the annotators
follow one template ("this bird has a ... crown and a ... belly") and every image has about
10 references, so even a caption that ignores the image matches many 4-grams. Our validation
BLEU-4 of 0.68 therefore only means something next to the baselines in
`src/evaluate_caption.py`: the same metric for one typical training caption given to every
image (`prior_caption`) and for the nearest-neighbour caption (`nearest_neighbour_k*`).

**ROUGE-L (F1, rouge-score).** ROUGE-L is the longest common subsequence (words in the
same order, gaps allowed) between the generated caption and a reference, as an F1 of
precision and recall. Each image takes its best-matching reference, and the score is
averaged over images. It runs from 0 to 1, and higher is better. It rewards getting the
sentence structure and order right, even when the exact phrases differ.

**CIDEr-D (official MS-COCO implementation, `pycocoevalcap`).** Every 1- to 4-gram is weighted by
TF-IDF over the reference sets: an n-gram that almost every CUB caption contains ("this bird
has") gets almost no weight, and one that describes this bird ("red crown") gets a lot. The
generated caption and each reference become TF-IDF vectors; the score is their cosine
similarity, averaged over references and n, with a penalty for length differences. It runs from
0 to 10 (usually 0 to 3), and higher is better. On validation, one fixed training caption given to
every image ("this bird has wings that are black and has a white belly") reaches BLEU-4 0.62 but
CIDEr-D only 0.33, so CIDEr-D separates image-specific captions from the template much better.

**Limits.** All three metrics count matching words, not meaning. "a small red bird" and "a
little crimson bird" share few n-grams. Zero-shot captioners such as BLIP write generic
captions ("a bird sitting on a branch") in a different style from the CUB annotators, so
they score lower on these metrics without being wrong. When benchmarking, use the same
split, the same cleaning and the same tooling: `pycocoevalcap`'s BLEU tokenises
differently and gives slightly different numbers from nltk.
