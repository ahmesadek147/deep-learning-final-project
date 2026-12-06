# P4 — Scratch CNN: Architecture Comparison, Depth × Width Grid Search and Mixup/CutMix Training

## Results summary

A 10-epoch architecture comparison selected the **residual CNN** over a baseline SimpleCNN and a delayed-pooling CNN (3.54% vs 3.00% and 1.96% validation macro-F1).

The grid compared four Residual CNN configurations trained from scratch for 40 epochs each. Trial 04 (depth 5, base width 32) won the grid with **30.13% validation macro-F1** and **31.92% validation accuracy** at epoch 40. On the official test split, this epoch-40 checkpoint reached **32.69% accuracy** and **32.45% macro-F1**.

The winning architecture was then retrained from scratch for 260 epochs with Mixup/CutMix, label smoothing and a warmup + cosine learning-rate schedule. Its best checkpoint (epoch 221) reached **58.44% validation macro-F1** and **59.58% validation accuracy**. On the official test split, evaluated once with horizontal-flip test-time augmentation, it reached **60.72% accuracy** and **60.73% macro-F1**, a gain of **28.03 accuracy points** over the epoch-40 grid winner.

| Model | Epochs | Val macro-F1 | Official test accuracy | Official test macro-F1 |
|---|---:|---:|---:|---:|
| Trial 04, grid winner | 40 | 30.13% | 32.69% | 32.45% |
| **Trial 04 architecture + Mixup/CutMix (final)** | **260 (best: 221)** | **58.44%** | **60.72%** | **60.73%** |

## Experimental setup

| Item | Configuration |
|---|---|
| Task | CUB-200-2011 bird-species classification across 200 classes |
| Model | Custom Residual CNN in `src/models/p4_variants.py`, initialized from scratch |
| Development dataset | `Multimodal-Fatima/CUB_train` |
| Development split | 4,794 training and 1,200 validation images |
| Split protocol | P2 `stratified_group`, version `v2`, seed `42` |
| Image size and batch size | 224 × 224 pixels and 16 images |
| Optimizer | AdamW, initial learning rate 0.001, weight decay 0.0001 |
| Fixed model settings | `max_channels=384`, `dropout=0.3`, `num_classes=200` |
| Early stopping and precision | Early stopping disabled and mixed precision enabled |
| Checkpoint selection | Highest validation macro-F1, with ties broken by higher validation accuracy and then lower validation loss |

Both stages used the same per-image training augmentation: random resized crops (scale 0.8–1.0), horizontal flips (probability 0.5), rotations up to 10°, brightness and contrast jitter (0.15), saturation jitter (0.1), hue jitter (0.01), and random erasing (probability 0.1).

## Stage 0: architecture comparison (10 epochs)

Three from-scratch designs were trained under identical conditions (same split, augmentation, AdamW with learning rate 0.001 and weight decay 0.0001, `ReduceLROnPlateau` on validation macro-F1, dropout 0.3, 10 epochs) to choose the architecture before tuning it. The delayed-pooling and residual variants both used depth 4 and base width 32 (`configs/p4_architecture.yaml`).

| Trial | Architecture | Parameters | Best epoch | Val accuracy | Val macro-F1 | Val loss | Training time | Peak GPU memory |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `trial-01` | SimpleCNN (baseline) | 440,776 | 9 | 4.75% | 3.00% | 4.7001 | 10.7 min | 343 MB |
| `trial-02` | Delayed-pooling CNN | 1,224,616 | 10 | 3.25% | 1.96% | 4.8297 | 12.0 min | 1,175 MB |
| **`trial-03`** | **Residual CNN** | **1,268,680** | **10** | **5.92%** | **3.54%** | **4.6666** | **12.5 min** | **1,424 MB** |

- **SimpleCNN:** three convolution–batch-norm–ReLU–max-pool blocks, a 256-channel convolution, global average pooling, dropout and a linear classifier.
- **Delayed-pooling CNN:** stages of two 3×3 convolutions with batch norm; the first stage keeps full resolution and later stages downsample after both convolutions, so fine detail survives longer.
- **Residual CNN:** the same stages plus a skip connection around each pair of convolutions (a 1×1 convolution where the channel count changes).

The residual CNN ranked first and was selected. The delayed-pooling and residual networks differ by only 44,064 parameters, the 1×1 skip projections; without skip connections the deeper network trained slowest of the three, and with them it trained fastest. This is consistent with skip connections easing gradient flow through deeper networks. The residual CNN was also still improving at its last epoch. All scores are low after 10 epochs and the gaps are small (5.92% vs 4.75% is about 14 of 1,200 validation images), so the ranking is a short-budget signal rather than a definitive result.

## Stage 1: 40-epoch grid search

**Search space:** depth {4, 5} × base width {24, 32}, 4 trials, 40 epochs each, cross-entropy loss, `ReduceLROnPlateau` on validation macro-F1 (factor 0.5, patience 5, minimum learning rate `1e-6`).

Each row reports the validation metrics at that trial's highest-macro-F1 checkpoint.

| Trial | Depth | Base width | Selected epoch | Val accuracy | Val macro-F1 | Val loss | Parameters | Training time | Peak GPU memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `trial-01` | 4 | 24 | 40 | 13.75% | 12.07% | 4.2005 | 724,040 | 25.5 min | 1,074.7 MB |
| `trial-02` | 4 | 32 | 39 | 15.67% | 13.53% | 4.1970 | 1,268,680 | 31.0 min | 1,424.5 MB |
| `trial-03` | 5 | 24 | 40 | 31.33% | 29.16% | 3.0628 | 2,829,128 | 28.4 min | 1,152.0 MB |
| **`trial-04`** | **5** | **32** | **40** | **31.92%** | **30.13%** | **3.0525** | **3,606,728** | **33.4 min** | **1,493.4 MB** |

The four trials took approximately **118.3 minutes** of recorded training time, excluding setup and download overhead. The learning rate and weight decay were fixed across the grid.

Depth produced the largest gains at the 40-epoch budget. Increasing depth from 4 to 5 raised validation macro-F1 by **17.09 percentage points** at width 24 and **16.60 points** at width 32. At depth 5, increasing width from 24 to 32 improved macro-F1 by **0.97 points** and accuracy by **0.58 points**, with **777,600** additional parameters and about **5 minutes** of additional training. Trial 03 offers a lower-cost configuration with **29.16%** validation macro-F1 and **2.83 million** parameters.

Three trials recorded their best macro-F1 at epoch 40, and Trial 02 peaked at epoch 39, so all four were still improving when the budget ended. The grid ranking applies to the common 40-epoch budget.

## Stage 2: Mixup/CutMix training for 260 epochs

The grid showed that the winning architecture was still improving at epoch 40. Training longer on only 4,794 images risks memorizing the training set, so the Trial 04 architecture was retrained **from scratch** with stronger regularization. Only the four items below changed; the model, split, per-image augmentation, optimizer, learning rate, weight decay, batch size and seed stayed identical to Trial 04.

| Change | Setting |
|---|---|
| Mixup / CutMix | Applied to 80% of batches; half of mixed batches use Mixup (α = 0.8), half use CutMix (α = 1.0). Loss is split between the two labels in proportion to the mix. |
| Label smoothing | 0.1 on the training loss only; validation loss stays plain cross-entropy |
| Learning-rate schedule | 5-epoch linear warmup, then cosine decay from 1e-3 to 1e-5, replacing `ReduceLROnPlateau` (Mixup makes validation scores noisy, which would trigger reductions at random points) |
| Training budget | 260 epochs, fixed; best epoch chosen by validation macro-F1 |

The Mixup/CutMix hyperparameters were set to commonly used defaults and were **not tuned**, because each run takes roughly 4 hours on a free Colab T4 GPU. Hyperparameter tuning is optional in Milestone 2; the required tuning for this model is the Stage 1 grid search.

### Training behaviour

| Epoch | Val accuracy | Val macro-F1 |
|---:|---:|---:|
| 40 | 23.33% | 21.91% |
| 100 | 50.08% | 49.30% |
| 150 | 57.08% | 56.16% |
| **221 (selected)** | **59.58%** | **58.44%** |
| 260 (final) | 58.42% | 56.61% |

Mixup/CutMix made early learning slower: at epoch 40 this run was about 8 points behind the plain grid run (23.33% vs 31.92% validation accuracy). It kept improving long after that point, however, and the largest gains came between epochs 50 and 120. From roughly epoch 150 onward, validation scores levelled off in the 56–59% range while the learning rate decayed; epoch-to-epoch differences there are within the noise of a 1,200-image validation set (about ±1.4 points). Training accuracy in this run is measured against the dominant label of each mixed image and is not comparable with Stage 1 training accuracy.

## Official test evaluation

**Test-time augmentation was chosen on validation, before the test set was used.** Averaging the softmax outputs of each image and its horizontal mirror raised validation accuracy from 59.58% to 60.50% and validation macro-F1 from 58.44% to 59.27% for the epoch-221 checkpoint, so flip TTA was used for the single official test run.

| Metric (official test, 5,794 images) | Epoch-40 grid winner | Final model (epoch 221, flip TTA) |
|---|---:|---:|
| Accuracy | 32.69% | **60.72%** |
| Macro precision | 37.38% | **62.76%** |
| Macro recall | 32.86% | **60.92%** |
| Macro F1 | 32.45% | **60.73%** |
| Test loss | 2.9952 | 2.0518 |

The final model's test scores (≈ 60.7%) match its validation scores (≈ 59–60%), so the model generalizes to unseen images rather than memorizing the training set. The final test loss is the negative log-likelihood of the flip-averaged probabilities.

## Split integrity

The P2 split manifest is `outputs/splits/cub_train_val_v2_seed42.json`. The known exact duplicate pair falls entirely within the training split.

The cross-split audit compared hashes of decoded RGB pixels and image dimensions for **5,994 development images** and **5,794 official test images**. It found **zero exact matches**. The audit covers pixel-identical images. Near-duplicates such as resized, cropped, or recompressed copies fall outside its scope.

The official test labels were never used for grid selection, checkpoint selection, or the test-time augmentation decision. The test split was evaluated once per reported model.

## Evidence and reproducibility

- The architecture comparison is in `outputs/p4_scoped/runs/p4_architectures-trial-01` to `-03` (config, `epochs.csv`, result and curves per trial) and `outputs/p4_scoped/search/` (trials CSV, selection JSON). Reproduce: `python -m src.training.p4_experiments architectures --config configs/p4_architecture.yaml`.
- [40-epoch grid evidence](p4_grid_depth_width40/) contains the configurations, results, curves, and all 160 epoch records from the four completed trials. The `search/` directory includes the search summary CSV, selection JSON, and search state.
- The epoch-40 official test result is in `outputs/P4_Unseen_Test_Results/` (`metrics.json`, `predictions.csv`, classification report). It was produced in Colab outside the `src.cli evaluate` command, so its file format differs from the other evaluation folders.
- The 260-epoch run is in `outputs/p4_scoped/runs/p4_residual_mix260/`: `config.json`, `result.json`, the full `epochs.csv`, and the `loss.png`, `accuracy.png`, `macro_f1.png` and `learning_rate.png` curves.
- The final official test result is in `outputs/evaluation/p4_study_winner/` (`metrics.json`, classification report, confusion matrix).
- Code: model in `src/models/p4_variants.py`; grid runner in `src/training/p4_experiments.py`; Mixup/CutMix trainer in `src/training/p4_mixup.py` with config `configs/p4_mixup_260.yaml` and CPU tests in `tests/test_p4_mixup.py`. The Colab notebook used to launch and resume the run is `notebooks/p4_mixup_260_training.ipynb`.
- Reproduce the 260-epoch run from the repository root: `python -m src.training.p4_mixup --config configs/p4_mixup_260.yaml --output-root outputs/p4_scoped --run-id p4_residual_mix260` (add `--resume` to continue after a disconnect).
- The original grid results archive is `P4_Grid_DepthWidth40_COMPLETE.zip`. Its SHA-256 is `0daef393bae3ac1a6e20d38b6c25ed95cedfcc69d34573382097d4e30a9e9f24`. The grid CSV and trial result files agree on the selected epochs and validation metrics.
- The original P2 manifest file SHA-256 is `8f761ce564db71a32dfa8549210a66fc4cbfec282018609fa5709707298713eb`. Its internally stored manifest hash is `6b003471157d8245087172e0792843b2413d0e8e5c5529f2ce534d82bb1925b2`.
- [Final model checkpoint — epoch 221](https://drive.google.com/file/d/129L_pA1xfkQG0vy-OwNageHnkGIDhDWg/view?usp=drive_link
): 58.44% validation macro-F1, 60.72% official test accuracy.

The study uses one split and one seed. Stage 2 changes several training settings at once (Mixup/CutMix, label smoothing, schedule, and length), so it measures the combined effect of the new recipe rather than each change separately. The earlier 100-epoch residual and cosine-schedule experiments used different training settings and are outside this comparison.