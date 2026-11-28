# P4 Colab guide — CUB-200 residual CNN continuation

## Completed 40-epoch grid search

P4 compared four Residual CNN configurations implemented in
[`src/models/p4_variants.py`](../src/models/p4_variants.py).
The grid tested depths 4 and 5 with starting widths 24 and 32.
Each trial trained from scratch for 40 epochs using a learning rate of
0.001, weight decay of 0.0001, and the team's v2 train/validation split
with seed 42.

Trial 04, with depth 5 and width 32, achieved the highest validation
macro-F1. At epoch 40, it reached **31.92% validation accuracy** and
**30.13% validation macro-F1**. See the
[40-epoch grid report](P4_GRID_DEPTH_WIDTH_RESULTS.md) for all four trials.

## Trial 04 continuation to 120 epochs

**Status:** In progress. Results will be added after training finishes.

The continuation restores trial 04's epoch-40 checkpoint, including its
optimizer and learning-rate scheduler state. It trains the selected
architecture for 80 additional epochs, through epoch 120. The four-trial
grid remains a 40-epoch comparison.

The run uses the original split assignments and augmentation settings.
The final checkpoint is selected by validation macro-F1 across epochs
1–120, with ties broken by higher validation accuracy and then lower
validation loss. The official test set is excluded from checkpoint selection.

## Run in Google Colab

1. Open the
   [trial 04 continuation notebook](../notebooks/p4_trial04_continuation_120.ipynb)
   and select a GPU runtime.
2. Run setup and mount Google Drive. Use the original project and checkpoint
   archives, `deep-learning-final-project-main.zip` and
   `P4_Grid_DepthWidth40_COMPLETE.zip`. The notebook prompts for missing ZIPs.
3. Run the verification cell to check the shared split, exact duplicate groups,
   and the trial 04 checkpoint.
4. Run the training cell with `TRIALS = [4]`. The first continuation starts at
   epoch 41. After a disconnect, rerun setup and verification, then resume
   training from the last checkpoint saved to `My Drive/P4_DW120`.
5. Run the final evaluation summary cell after trial 04 reaches epoch 120.

## Results

| Metric | Value |
|---|---:|
| Best validation macro-F1 through epoch 40 | 30.13% |
| Best validation macro-F1 through epoch 120 | Pending |
| Validation accuracy at the selected checkpoint | Pending |
| Selected checkpoint epoch | Pending |
| Validation macro-F1 at epoch 120 | Pending |

After the run, add the summary CSV, training curves, epoch history, saved
configuration, continuation record, and data verification record to
`docs/p4_trial04_continuation_120/`. Keep model checkpoints on Google Drive
and link the selected checkpoint from the project README.

Use the training and validation curves to discuss overfitting. Report the
selected checkpoint's metrics alongside the epoch-120 metrics so readers
can see whether performance improved or declined after the selected epoch.
