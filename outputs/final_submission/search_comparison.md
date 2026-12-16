# Milestone 1 — Grid Search, Random Search, and Model Selection

## 1. Tuning results on the shared v2 split

P4 used Grid Search to choose the depth and width of a Residual CNN trained from scratch. P5 used seeded Random Search to tune a pretrained EfficientNet-B0. Both studies used the same CUB-200-2011 development split: 4,794 training images and 1,200 validation images, with seed 42. Validation macro-F1 was the primary selection metric.

| Item | P4 — Grid Search | P5 — Random Search |
|---|---|---|
| Model | Residual CNN trained from scratch | ImageNet-pretrained EfficientNet-B0, fully fine-tuned |
| Search space | Depth {4, 5} × base width {24, 32} | Learning rate {3e-5, 1e-4, 3e-4} × weight decay {1e-5, 1e-4, 1e-3} × dropout {0.2, 0.3, 0.4} |
| Completed trials | 4 of 4 possible configurations | 8 of 27 possible configurations |
| Training budget | 40 epochs per trial | Up to 10 epochs per trial, with early stopping |
| Batch size | 16 | 8 |
| Winning trial | `p4_residual_dw40-trial-04` | `random-dcc5d1d0-trial-007` |
| Winning configuration | Depth 5, base width 32 | Learning rate 0.0003, weight decay 0.0001, dropout 0.2 |
| Selected epoch within the search | 40 | 5 |
| **Validation macro-F1 at selection** | **30.13%** | **66.90%** |
| Validation accuracy at selection | 31.92% | 69.25% |
| Validation cross-entropy loss at selection | 3.0525 | 1.2109 |

The P4 grid took **118.3 minutes** of recorded training time across its four trials. The committed P5 v2 trial CSV records scores and epoch limits but omits elapsed time, so a wall-clock comparison for these two searches remains unavailable.

### What each search established

The P4 grid covered every depth–width combination, which makes it possible to compare the effect of depth at each width. Increasing depth from 4 to 5 improved validation macro-F1 by **17.09 percentage points** at width 24 and **16.60 points** at width 32. At depth 5, increasing width from 24 to 32 yielded a smaller **0.97-point** gain.

P5 sampled eight optimizer and dropout configurations. Trial 007 produced the highest observed validation macro-F1 among those eight. The remaining 19 combinations were unevaluated.

The common split makes the validation scores comparable as model outcomes. Architecture, pretraining, search dimensions, batch size, and epoch budget all differed. These experiments therefore cannot attribute the score difference to Grid Search or Random Search alone.

**Search evidence:** [P4 grid results](../../docs/P4_GRID_DEPTH_WIDTH_RESULTS.md) · [P4 trial CSV](../../docs/p4_grid_depth_width40/search/p4_residual_dw40_trials.csv) · [P5 v2 trial CSV](../search_summaries/p5_random_v2/p5_dcc5d1d0_trials.csv) · [P5 search configuration](../../configs/p5_random_search.yaml)

## 2. Scratch vs. transfer — validation results

The project also evaluated the P4 grid winner over a longer training budget and compared P5 transfer-learning configurations in a controlled study. These experiments answer a second question: what validation performance did the selected scratch and transfer models reach?

| Model and experiment | Training budget | Selected epoch | Validation macro-F1 | Validation accuracy |
|---|---|---:|---:|---:|
| P4 Residual CNN, depth 5 and width 32, continued from its grid checkpoint | 120 total epochs | **101** | **48.12%** | **49.08%** |
| P5 EfficientNet-B0, fully fine-tuned at learning rate 0.0001, best run in the controlled transfer study | Up to 10 epochs | **9** | **70.76%** | **72.75%** |
| **Final P4:** the same Residual CNN trained from scratch with Mixup/CutMix, label smoothing and warmup + cosine learning rate | 260 epochs | **221** | **58.44%** | **59.58%** |
| **Final P5:** the controlled-study winner retrained with a longer budget | Up to 40 epochs, early stopping (patience 5) ended it at epoch 20 | **15** | **72.83%** | **74.42%** |

For P4, the additional 80 epochs took **105.58 minutes** and raised the best validation macro-F1 by **17.99 percentage points** over the 40-epoch grid result. Macro-F1 peaked at epoch 101 and finished at **47.43%** at epoch 120. Between those epochs, training loss fell from 0.2664 to 0.2306 while validation loss rose from 2.6600 to 2.6963. P4 selected the epoch-101 checkpoint.

The 120-epoch continuation was then replaced by the 260-epoch Mixup/CutMix run, which raised validation macro-F1 by a further **10.32 points** to 58.44%. The continuation's history was removed from the repository at that point, so only its summary numbers above remain.

For P5, **66.90%** is the winning macro-F1 from the eight-trial Random Search. **70.76%** comes from the separate controlled transfer study. The latter configuration used a different learning rate, so the two scores belong to distinct runs.

Giving the controlled-study winner a longer budget raised P5 validation macro-F1 by **2.07 points** (70.76% to 72.83%).

**Model evidence:** [Final P4 training history and curves](../p4_scoped/runs/p4_residual_mix260/) · [P5 controlled transfer study](p5_transfer_study_report.md) · [Final P5 validation comparison](p5_extended/validation_comparison.json)

## 3. Official test results by checkpoint

The official CUB test partition contains 5,794 images. Each score below is tied to the checkpoint that produced it.

| Checkpoint | Official test accuracy | Official test macro-F1 |
|---|---:|---:|
| P4 Residual CNN, Trial 04 at epoch 40 | 32.69% | 32.45% |
| P5 corrected frozen ResNet18 | 44.96% | 44.16% |
| **Final P4:** Residual CNN from scratch, Mixup/CutMix, epoch 221 of 260, horizontal-flip test-time augmentation | **60.72%** | **60.73%** |
| **Final P5:** fine-tuned EfficientNet-B0, epoch 15 | **74.63%** | **74.28%** |

The epoch-101 continuation checkpoint and the 10-epoch EfficientNet-B0 were never evaluated on test, because both were replaced by the final runs before the test set was used. Flip test-time augmentation for P4 was chosen on validation (it raised validation macro-F1 from 58.44% to 59.27%) before the test run.

**Final scratch versus transfer (held-out test):** transfer learning beats training from scratch by **13.91 points** of accuracy and **13.55 points** of macro-F1. The scratch model still reaches 60.7% on 200 classes with no pretraining.

**Test evidence:** [P4 epoch-40 metrics](../P4_Unseen_Test_Results/metrics.json) · [P5 corrected ResNet18 metrics](../evaluation/p5_corrected/metrics.json) · [Final P4 metrics](../evaluation/p4_study_winner/metrics.json) · [Final P5 metrics](../evaluation/p5_study_winner/metrics.json)

## 4. Historical SimpleCNN and ResNet18 searches

The earlier experiments compared an exhaustive eight-configuration SimpleCNN grid with a seeded eight-trial ResNet18 Random Search over 36 configurations. The following tables preserve the results and MLflow timing evidence for those historical runs.

### Search coverage and runtime

| Quantity | Historical P4 SimpleCNN grid | Historical P5 ResNet18 random search |
|---|---:|---:|
| Completed trials | 8 | 8 |
| Possible configurations | 8 | 36 |
| Failed trials | 0 | 0 |
| Wall-clock span (s) | 7,732.527 | 5,238.028 |
| Sum of trial runtimes (s) | 7,715.024 | 5,218.765 |
| Mean trial runtime (s) | 964.378 | 652.346 |
| Trial runtime population SD (s) | 39.680 | 67.625 |

Wall-clock span runs from the first trial start to the last trial end. The sum of trial runtimes excludes inter-trial gaps.

### Validation statistics across historical trials

Accuracy and macro-F1 are shown as fractions in this table. SD is the population standard deviation across the eight trials. Best loss is the lowest recorded value.

| Metric | P4 mean | P4 SD | P4 best | P5 mean | P5 SD | P5 best |
|---|---:|---:|---:|---:|---:|---:|
| Validation macro-F1 | 0.038389 | 0.003496 | 0.043671 | 0.110077 | 0.161038 | 0.433089 |
| Validation accuracy | 0.053527 | 0.003625 | 0.058431 | 0.133347 | 0.165414 | 0.453255 |
| Validation loss | 4.656291 | 0.025361 | 4.615377 | 4.092829 | 0.868516 | 2.162699 |

### Historical winners

| Study | Winning trial | Learning rate | Weight decay | Dropout | Backbone | Val accuracy | Val macro-F1 |
|---|---|---:|---:|---:|---|---:|---:|
| SimpleCNN grid | `grid-18850aea-trial-003` | 0.001 | 0.00001 | 0.2 | From scratch | 5.84% | 4.37% |
| ResNet18 random search | `random-618382b5-trial-005` | 0.001 | 0.0001 | 0.2 | Frozen | 45.33% | 43.31% |

### Exact historical MLflow timing

All timestamps are on **2026-10-29 UTC**. P4 trial numbers refer to `grid-18850aea`. P5 trial numbers refer to `random-618382b5`.

| Trial | P4 start | P4 end | P4 duration (s) | P5 start | P5 end | P5 duration (s) |
|---|---|---|---:|---|---|---:|
| 001 | 19:50:19.845 | 20:06:08.895 | 949.050 | 22:09:57.969 | 22:21:32.936 | 694.967 |
| 002 | 20:06:11.425 | 20:21:48.406 | 936.981 | 22:21:35.501 | 22:33:09.953 | 694.452 |
| 003 | 20:21:50.880 | 20:37:32.499 | 941.619 | 22:33:13.485 | 22:44:50.780 | 697.295 |
| 004 | 20:37:34.721 | 20:53:06.841 | 932.120 | 22:44:53.397 | 22:56:31.650 | 698.253 |
| 005 | 20:53:09.529 | 21:09:26.478 | 976.949 | 22:56:34.141 | 23:06:42.037 | 607.896 |
| 006 | 21:09:28.862 | 21:26:48.438 | 1,039.576 | 23:06:44.877 | 23:14:58.683 | 493.806 |
| 007 | 21:26:50.974 | 21:43:46.108 | 1,015.134 | 23:15:01.227 | 23:25:40.994 | 639.767 |
| 008 | 21:43:48.777 | 21:59:12.372 | 923.595 | 23:25:43.668 | 23:37:15.997 | 692.329 |

**Historical evidence:** [SimpleCNN trial CSV](../search_summaries/p4_18850aea_trials.csv) · [ResNet18 trial CSV](../search_summaries/p5_618382b5_trials.csv)

**Historical figures:** [Metric comparison](figures/metric_comparison.png) · [Trial score distributions](figures/trial_score_distributions.png) · [Trial durations](figures/trial_durations.png)
