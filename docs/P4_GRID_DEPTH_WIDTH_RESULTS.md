# P4 — Scratch Residual CNN: Depth × Width Grid Search and Trial 04 Continuation

## Results summary

The grid compared four Residual CNN configurations trained from scratch for 40 epochs each. Trial 04 (depth 5, base width 32) won the grid with **30.13% validation macro-F1** and **31.92% validation accuracy** at epoch 40.

Trial 04 then resumed from its epoch-40 training state and completed 80 additional epochs. Its best validation macro-F1 was **48.12% at epoch 101**, a gain of **17.99 percentage points** over epoch 40. The selected checkpoint achieved **49.08% validation accuracy**. The complete epoch history runs through epoch 120.

## Experimental setup

| Item | Configuration |
|---|---|
| Task | CUB-200-2011 bird-species classification across 200 classes |
| Model | Custom Residual CNN in `src/models/p4_variants.py`, initialized from scratch |
| Development dataset | `Multimodal-Fatima/CUB_train` |
| Development split | 4,794 training and 1,200 validation images |
| Split protocol | P2 `stratified_group`, version `v2`, seed `42` |
| Image size and batch size | 224 × 224 pixels and 16 images |
| Optimizer and loss | AdamW and cross-entropy |
| Initial learning rate and weight decay | 0.001 and 0.0001 |
| Learning-rate schedule | `ReduceLROnPlateau` on validation macro-F1, factor 0.5, patience 5, minimum learning rate `1e-6` |
| Grid search space | Depth {4, 5} × base width {24, 32} |
| Fixed model settings | `max_channels=384`, `dropout=0.3`, `num_classes=200` |
| Training budget | 40 epochs per grid trial, followed by 80 additional epochs for Trial 04 |
| Early stopping and precision | Early stopping disabled and mixed precision enabled |
| Checkpoint selection | Highest validation macro-F1, with ties broken by higher validation accuracy and then lower validation loss |

Training augmentation used random resized crops (scale 0.8–1.0), horizontal flips (probability 0.5), rotations up to 10°, brightness and contrast jitter (0.15), saturation jitter (0.1), hue jitter (0.01), and random erasing (probability 0.1).

## 40-epoch grid search

Each row reports the validation metrics at that trial’s highest-macro-F1 checkpoint.

| Trial | Depth | Base width | Selected epoch | Val accuracy | Val macro-F1 | Val loss | Parameters | Training time | Peak GPU memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `trial-01` | 4 | 24 | 40 | 13.75% | 12.07% | 4.2005 | 724,040 | 25.5 min | 1,074.7 MB |
| `trial-02` | 4 | 32 | 39 | 15.67% | 13.53% | 4.1970 | 1,268,680 | 31.0 min | 1,424.5 MB |
| `trial-03` | 5 | 24 | 40 | 31.33% | 29.16% | 3.0628 | 2,829,128 | 28.4 min | 1,152.0 MB |
| **`trial-04`** | **5** | **32** | **40** | **31.92%** | **30.13%** | **3.0525** | **3,606,728** | **33.4 min** | **1,493.4 MB** |

The four trials took approximately **118.3 minutes** of recorded training time, excluding setup and download overhead. The learning rate and weight decay were fixed across the grid.

Depth produced the largest gains at the 40-epoch budget. Increasing depth from 4 to 5 raised validation macro-F1 by **17.09 percentage points** at width 24 and **16.60 points** at width 32. At depth 5, increasing width from 24 to 32 improved macro-F1 by **0.97 points** and accuracy by **0.58 points**, with **777,600** additional parameters and about **5 minutes** of additional training. Trial 03 offers a lower-cost configuration with **29.16%** validation macro-F1 and **2.83 million** parameters.

Three trials recorded their best macro-F1 at epoch 40, and Trial 02 peaked at epoch 39. This motivated a longer run for the selected architecture. The grid ranking applies to the common 40-epoch budget.

## Trial 04 continuation to 120 epochs

The continuation restored Trial 04’s epoch-40 training state, including its optimizer and learning-rate scheduler. Epochs 41–120 took **105.58 minutes** of recorded training time, bringing the total for Trial 04 to **138.98 minutes** across both stages.

| Metric | Epoch 40 — grid winner | Epoch 101 — selected checkpoint | Epoch 120 — final epoch |
|---|---:|---:|---:|
| Validation macro-F1 | 30.13% | **48.12%** | 47.43% |
| Validation accuracy | 31.92% | **49.08%** | 48.42% |
| Validation loss | 3.0525 | **2.6600** | 2.6963 |
| Training accuracy | 48.75% | 93.76% | 94.60% |
| Training loss | 1.9343 | 0.2664 | 0.2306 |

At epoch 101, validation macro-precision was **51.17%** and validation macro-recall was **50.83%**. Validation macro-F1 began to plateau around epoch 80. From epoch 101 to epoch 120, training loss continued to fall while validation loss rose slightly and validation macro-F1 declined by **0.69 percentage points**. The final training–validation accuracy gap was **46.18 percentage points**. These trends suggest late-stage overfitting and support using the **epoch-101 checkpoint** for final evaluation.

## Split integrity and official test evaluation

The P2 split manifest is `outputs/splits/cub_train_val_v2_seed42.json`. The known exact duplicate pair falls entirely within the training split.

The cross-split audit compared hashes of decoded RGB pixels and image dimensions for **5,994 development images** and **5,794 official test images**. It found **zero exact matches**. The audit covers pixel-identical images. Near-duplicates such as resized, cropped, or recompressed copies fall outside its scope.

The official test labels were held out of grid and checkpoint selection. The previously recorded official-test accuracy of **32.69%** and macro-F1 of **32.45%** apply to the **epoch-40 checkpoint**, as recorded in `outputs/P4_Unseen_Test_Results/metrics.json`. Official test evaluation of the **epoch-101 checkpoint** is pending.

## Evidence and reproducibility

- [40-epoch grid evidence](p4_grid_depth_width40/) contains the configurations, results, curves, and all 160 epoch records from the four completed trials. The `search/` directory includes the search summary CSV, selection JSON, and search state.
- [Trial 04 continuation evidence](p4_trial04_continuation_120/) contains the full `epochs.csv` and the accuracy, loss, macro-F1, and learning-rate plots.
- The model and experiment runner are in `src/models/p4_variants.py` and `src/training/p4_experiments.py`. The continuation entry point is `src/training/p4_continue.py`.
- The original results archive is `P4_Grid_DepthWidth40_COMPLETE.zip`. Its SHA-256 is `0daef393bae3ac1a6e20d38b6c25ed95cedfcc69d34573382097d4e30a9e9f24`. The grid CSV and trial result files agree on the selected epochs and validation metrics.
- The original P2 manifest file SHA-256 is `8f761ce564db71a32dfa8549210a66fc4cbfec282018609fa5709707298713eb`. Its internally stored manifest hash is `6b003471157d8245087172e0792843b2413d0e8e5c5529f2ce534d82bb1925b2`.
- [Trial 04 selected checkpoint — epoch 101](https://drive.google.com/file/d/1T4B7PfKdT0hgUaEF0W6TWcCVG5j8J9sc/view?usp=drive_link) achieved 48.12% validation macro-F1 and 49.08% validation accuracy.
  
The study uses one split and one seed. Only Trial 04 ran beyond epoch 40, so the longer run measures improvement within that architecture. The earlier 100-epoch residual and cosine-schedule experiments used different training settings and are outside this comparison.
