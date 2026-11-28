# P4 — From-scratch CNNs and residual architecture grid search

## Models and rationale

The project includes a SimpleCNN baseline and two custom CNN variants
implemented in `src/models/p4_variants.py`. SimpleCNN downsamples after
each of its first three convolutional blocks. The delayed-pooling CNN
preserves spatial resolution through its first stage, which can help retain
fine details in bird plumage at the cost of more computation. The residual
CNN uses the same pooling pattern and adds skip connections. All three
architectures use randomly initialized weights.

The verified grid search evaluated four configurations of the residual CNN.
The available artifacts contain no completed scores for the three-model
architecture pilot.

## Evaluation protocol

The grid used the team's stratified, duplicate-aware v2 split of the
official CUB training partition with seed 42. The split contains 4,794
training images and 1,200 validation images across 200 classes. The one
known exact duplicate pair was grouped within training. The shared split
is recorded in `outputs/splits/cub_train_val_v2_seed42.json`.

All four trials used 224 × 224 images, the same augmentation settings,
AdamW, a learning rate of 0.001, a weight decay of 0.0001, and a 40-epoch
budget. Depth and starting width were the two search dimensions.
Checkpoints were selected by validation macro-F1, with ties broken by
higher validation accuracy and then lower validation loss.

## Verified depth × width grid search

Validation metrics in each row come from that trial's selected checkpoint.

| Trial | Depth | Starting width | Parameters | Best epoch | Val accuracy | Val macro-F1 | Training time |
|---|---:|---:|---:|---:|---:|---:|---:|
| 01 | 4 | 24 | 724,040 | 40 | 13.75% | 12.07% | 25.5 min |
| 02 | 4 | 32 | 1,268,680 | 39 | 15.67% | 13.53% | 31.0 min |
| 03 | 5 | 24 | 2,829,128 | 40 | 31.33% | 29.16% | 28.4 min |
| **04** | **5** | **32** | **3,606,728** | **40** | **31.92%** | **30.13%** | **33.4 min** |

Trial 04 achieved the highest validation macro-F1. At depth 5, increasing
the starting width from 24 to 32 added 777,600 parameters and improved
validation macro-F1 by 0.97 percentage points. Increasing depth from 4 to 5
improved macro-F1 by 17.09 points at width 24 and 16.60 points at width 32.
These results describe one split and one seed.

## Official test results for the 40-epoch checkpoint

The saved evaluation for trial 04 covers 5,794 images from the official
CUB test partition. It recorded 32.69% accuracy, 37.38% macro-precision,
32.86% macro-recall, and 32.45% macro-F1. These scores apply to the epoch-40
checkpoint. The source is `outputs/P4_Unseen_Test_Results/metrics.json`.

## Trial 04 continuation to 120 epochs

Status: In progress.

Trial 04 was selected using the 40-epoch validation results. The continuation
restores its epoch-40 training state and runs for 80 additional epochs.
It uses ReduceLROnPlateau with scheduler patience 5 and early stopping
disabled. The final checkpoint is selected using validation metrics across
epochs 1–120. The official test scores above are excluded from selection.

| Continuation metric | Result |
|---|---:|
| Best validation macro-F1 through epoch 40 | 30.13% |
| Best validation macro-F1 through epoch 120 | Pending |
| Validation accuracy at the selected epoch | Pending |
| Selected epoch | Pending |
| Validation macro-F1 at epoch 120 | Pending |

After training, use the loss and validation macro-F1 curves to explain
whether performance kept improving, plateaued, or degraded. Report the
selected checkpoint and the epoch-120 score separately.
