# Milestone 2 captioning follow-up: training and selecting for CIDEr-D

Code: `src/training/train_caption.py`, `src/training/scst.py`, `src/caption_decoding_search.py`,
`src/caption_rerank.py`, `src/caption_inference.py`, `src/metrics_caption.py` (`CiderD`). Config: `configs/caption_cider.yaml`.
Tests: `tests/test_caption_cider.py`.

This follow-up is the **final captioning model**. The first run (`configs/caption.yaml`,
`lstm_attn_effb0`, evaluated once in `outputs/evaluation/caption/`) is kept as the result it
improves on. The follow-up uses
the **same decoder architecture on the same frozen P5 EfficientNet-B0 features**. Only the training
signal, the checkpoint selection and the decoding settings change. Every choice is made on
validation, and its test run goes to a separate folder, `outputs/evaluation/caption_cider/`.

## Why

On the CUB test split, the original model scored BLEU-4 0.668 but CIDEr-D only 0.712, below the
nearest-neighbour retrieval baseline (0.777). Its captions are generic: 1.9% of them are distinct,
it uses 41 different words, and 23% of test images get the same sentence. Four causes:

1. **Checkpoint chosen by validation BLEU-4.** On CUB, BLEU-4 mostly rewards the shared caption
   template ("this bird has ... and a ... belly"). One fixed caption already scores BLEU-4 0.61.
   Validation BLEU-4 also jumped between 0.47 and 0.57 from epoch to epoch, so the "best" epoch
   (9) was largely noise.
2. **Undertrained.** One random caption per image per epoch means 75 updates per epoch. Early
   stopping on that noisy BLEU-4 ended training after epoch 15, about 1,100 updates in total,
   while the validation loss was still falling.
3. **Cross-entropy is not the metric.** Teacher forcing rewards the most likely next word, and the
   most likely words are the template words.
4. **Beam search without repetition control** and with one fixed length penalty (0.7).

## What changed

| Stage | Setting | Original | Follow-up |
|---|---|---|---|
| Cross-entropy | captions per image per epoch | 1 random | all ~10 (`data.caption_sampling: all`) |
| | label smoothing | 0 | 0.1 |
| | checkpoint and early stopping | val BLEU-4, greedy, patience 6 | **val CIDEr-D, beam 3, patience 8** (up to 30 epochs) |
| | lr halving | val BLEU-4 plateau | val CIDEr-D plateau |
| Self-critical | – | none | CIDEr-D reward, 5 samples per image, leave-one-out baseline |
| Decoding | beam, length penalty, n-gram blocking | 3, 0.7, off | chosen on val CIDEr-D from beam {1,2,3,5} x penalty {0, 0.5, 1} x blocking {off, 3} |
| Reranking | – | none | optional consensus reranking with the k nearest training images, kept only if it wins on val |

- **CIDEr-D every epoch.** `training.selection_metric: cider` scores the validation captions with
  BLEU-1..4, ROUGE-L and CIDEr-D (official pycocoevalcap) every epoch and keeps the epoch with the
  best CIDEr-D as `best_model.pth`. CIDEr-D down-weights n-grams that every caption shares, so it
  rewards image-specific words ("red crown", "yellow throat").
- **Self-critical sequence training** (Rennie et al., CVPR 2017; baseline from Luo, 2020). Starting
  from the best cross-entropy epoch (kept as `best_xe.pth`), the decoder samples 5 captions per
  training image. Each is scored with CIDEr-D against that image's training references
  (`src.metrics_caption.CiderD`, the same formula as the official scorer and tested equal to it,
  with document frequencies from the training references). A caption that scores above the mean
  of its 4 siblings is made more likely, and one below is made less likely (REINFORCE with a
  baseline). This optimises the evaluation metric directly. Validation CIDEr-D still picks the
  checkpoint, so `best_model.pth` changes only if self-critical training beats the cross-entropy
  model on validation.
- **Decoding chosen on validation.** `src.caption_decoding_search` tries 20 decoding settings on
  the 1,200 validation images and saves the best by validation CIDEr-D to `decoding_choice.json`.
  N-gram blocking forbids a word that would repeat a 3-word phrase already in the caption.
  `beam_search_batch` decodes a whole batch of images at once and gives exactly the same captions
  as the old one-image-at-a-time beam search (tested), so the search takes minutes, not hours.
- **Consensus reranking (optional, kept only if it wins on validation).** `src.caption_rerank`
  takes the decoder's best beam candidates (2 x beam size) for an image. It keeps the one that
  agrees most, by mean CIDEr-D, with the captions of the k most similar **training** images (cosine
  of the pooled frozen-encoder features, as in the nearest-neighbour baseline), plus a weight times
  the caption's length-normalised log-probability. This is Devlin et al. (2015) consensus
  reranking. The model still writes every caption; retrieval only chooses among them. Beam size,
  length penalty, k and the weight are chosen on validation CIDEr-D, and `rerank_choice.json`
  records `use_rerank: true` only if reranking beats the plain decoding chosen above on
  validation. The test run then follows that choice and labels the method `model_rerank`.
- **Speed.** The cached train and val features stay on the GPU in float16 (about 0.75 GB), and
  batches are built by indexing, so an epoch over all ~48,000 training captions takes seconds.

## Protocol

- Train, validation and test splits, the vocabulary, the feature cache and the encoder are the
  ones the original run used. The encoder stays frozen, and its weight fingerprint is checked.
- Every setting above (epoch, self-critical epoch, beam size, length penalty, blocking) is chosen
  on validation. The test set is read once, by `src.evaluate_caption`, into
  `outputs/evaluation/caption_cider/`. The evaluator refuses to overwrite an existing result.
- This experiment was planned after the original model's test result was known (it lost to the
  nearest-neighbour baseline on CIDEr-D). That result motivated it, but no setting was tuned on
  test: all choices were fixed on validation before the single test run.
- The test run reports the same baselines (nearest neighbour with k chosen on validation, and the
  prior caption), paired bootstrap comparisons, diversity statistics and the raw-reference check,
  so the follow-up and the original can be compared line by line.

## Commands (Colab, T4)

```bash
python -m src.cli train --task caption --config configs/caption_cider.yaml           # ~25-45 min
python -m src.cli train --task caption --config configs/caption_cider.yaml --resume  # after a disconnect
# optional: consensus reranking, chosen on validation only (writes rerank_choice.json next to the checkpoint)
python -m src.caption_rerank --config configs/caption_cider.yaml \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0_cider/best_model.pth
# pipeline check on 64 validation images (does not touch test)
python -m src.cli evaluate --task caption --config configs/caption_cider.yaml --use-decoding-choice \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0_cider/best_model.pth \
  --output-dir outputs/evaluation/caption_cider --eval-split val --max-eval-samples 64
# the single test run
python -m src.cli evaluate --task caption --config configs/caption_cider.yaml --use-decoding-choice \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0_cider/best_model.pth \
  --output-dir outputs/evaluation/caption_cider
```

To re-run only the decoding search on another checkpoint:
`python -m src.caption_decoding_search --config configs/caption_cider.yaml --checkpoint <best_model.pth>`.

## Outputs

`CUB_Team_Models/M2_captioning/lstm_attn_effb0_cider/` on Drive:

| File | What it is |
|---|---|
| `best_model.pth` | final model: best validation CIDEr-D over both stages |
| `best_xe.pth` | best cross-entropy epoch (start of self-critical training) |
| `history.csv`, `curves.png` | cross-entropy epochs: losses, val BLEU, ROUGE-L, CIDEr-D, share of distinct captions |
| `scst_history.csv`, `scst_curves.png` | self-critical epochs: mean training reward, val scores |
| `decoding_search.csv`, `decoding_choice.json` | every decoding setting on validation and the chosen one |
| `rerank_choice.json` | every reranking setting on validation, the best one, and whether it beat plain decoding |
| `decoding_comparison.json` | greedy vs beam 3 on validation |
| `summary.json`, `val_examples.json` | summary of both stages, example validation captions |

Everything in that table except the `.pth` checkpoints is also committed in
`outputs/m2_training/caption_lstm_attn_cider/`, next to the original run's `caption_lstm_attn/`.

`outputs/evaluation/caption_cider/`: `metrics.json`, `captions.csv`, `results_table.md` and the
figures, in the same format as `outputs/evaluation/caption/`.

## Results

### Validation (1,200 images; chooses everything, test never read)

| Step | Val BLEU-4 | Val ROUGE-L | Val CIDEr-D |
|---|---:|---:|---:|
| Cross-entropy, best epoch (4 of 12, early-stopped), beam 3 | 0.697 | 0.768 | 0.786 |
| + self-critical CIDEr-D fine-tuning (best epoch 14 of 20), beam 3 | 0.698 | 0.766 | 0.837 |
| + decoding chosen on validation (beam 3, length penalty 1.0, no blocking) | 0.698 | 0.766 | 0.837 |
| + consensus reranking (beam 5, length penalty 1.0, k = 20, weight 2.0; `rerank_choice.json`) | 0.698 | 0.767 | **0.845** |

- With every caption each epoch, validation CIDEr-D peaked at epoch 4 and fell after it, while
  the training loss kept dropping: the decoder overfits quickly, and CIDEr-D selection catches the
  right epoch. Early stopping ended cross-entropy at epoch 12.
- Self-critical training raised validation CIDEr-D from 0.786 to 0.837 (+0.051) at unchanged
  BLEU-4 and ROUGE-L. The mean CIDEr-D of sampled training captions rose from 0.34 to 0.91.
- After self-critical training, greedy and beam search are almost identical (0.835 vs 0.837), and
  the length penalty and n-gram blocking barely matter (all 20 settings fall between 0.835 and 0.837).

### Test (5,794 images, evaluated once on 2026-12-16; `outputs/evaluation/caption_cider/`)

| Method | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D | Distinct captions |
|---|---:|---:|---:|---:|---:|
| **This follow-up: CIDEr-D training + SCST + consensus reranking** | 0.917 | **0.687** | **0.756** | **0.835** | 2.3% |
| Original model (val BLEU-4 selection, beam 3), `outputs/evaluation/caption/` | 0.915 | 0.668 | 0.745 | 0.712 | 1.9% |
| Nearest neighbour (Devlin et al., k = 10 chosen on val) | 0.921 | 0.665 | 0.741 | 0.777 | 6.6% |
| Prior caption (same caption for every image) | 0.899 | 0.606 | 0.713 | 0.329 | 0.0% |

Paired over the same 5,794 test images (bootstrap 95% CI):

| Follow-up minus ... | sentence BLEU-4 | ROUGE-L | CIDEr-D |
|---|---|---|---|
| nearest neighbour | +0.024 (+0.018 to +0.029) | +0.015 (+0.012 to +0.018) | **+0.058 (+0.048 to +0.068)** |
| prior caption | +0.076 (+0.072 to +0.080) | +0.043 (+0.040 to +0.045) | +0.506 (+0.491 to +0.520) |
| original model (`outputs/evaluation/caption/`) | +0.020 (+0.016 to +0.024) | +0.011 (+0.009 to +0.014) | **+0.123 (+0.113 to +0.133)** |

The last row (`paired_vs_original.json`) re-scores the two runs' saved test captions with the same
per-image scores and bootstrap; no new captions were generated for it.

- **CIDEr-D 0.712 → 0.835 (+0.123, +17%)**, and the model now beats nearest-neighbour retrieval on
  every metric, with all three paired intervals above zero (it lost to retrieval on CIDEr-D before:
  −0.065, CI −0.076 to −0.053).
- Test CIDEr-D (0.835) is 0.010 below the final method's validation score (0.845). A small drop is
  expected after picking the best of 64 reranking settings on validation, and it is small next to
  the gain over the original model.
- **What did not change: diversity.** Only 2.3% of test captions are distinct (1.9% before), 35
  different words are used, 22% of images still get "this bird has wings that are brown and has a
  white belly", and 97% of captions appear word for word in the training set. The gain comes from
  choosing the right template and the right colour and part words for more images, not from more
  varied language. Human references are 99% distinct. Closing that gap would need a different
  objective, such as a diversity or discriminability reward, not more of the same training.
- Reranking uses only training captions, of the k training images whose frozen-encoder features
  are closest. The decoder still writes every candidate caption; retrieval only picks among them.
  Only one test run was made, so the test set cannot say how much of the gain comes from reranking
  and how much from self-critical training. On validation, self-critical training gave +0.051
  CIDEr-D (0.786 → 0.837) and reranking a further +0.008 (0.837 → 0.845).

## References

- Xu et al. *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention.* ICML 2015.
- Vedantam, Zitnick, Parikh. *CIDEr: Consensus-based Image Description Evaluation.* CVPR 2015.
- Rennie, Marcheret, Mroueh, Ross, Goel. *Self-critical Sequence Training for Image Captioning.* CVPR 2017.
- Luo. *A Better Variant of Self-Critical Sequence Training.* arXiv 2003.09971, 2020.
- Devlin et al. *Exploring Nearest Neighbor Approaches for Image Captioning.* arXiv 2015.
