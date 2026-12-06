# P5 Transfer-Learning Study

Controlled comparison: one factor changes per run, everything else (split, seed, image size, augmentation, batch size, epoch limit, optimizer, weight decay) is held constant by the `common` section of `configs/p5_transfer_study.yaml`. All figures are **validation** metrics on the duplicate-safe `stratified_group_v2` split; no test data was used.

## Results

| Run | Architecture | Backbone | Learning rate | Best epoch | Val accuracy | Val macro F1 | Val loss | Duration | Peak GPU memory |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| efficientnet_b0-finetune-lr1e-4 | efficientnet_b0 | fine-tuned | 0.0001 | 9 | 72.75% | 70.76% | 1.0015 | 854.9s | 434.4 MB |
| resnet18-finetune-lr1e-4 | resnet18 | fine-tuned | 0.0001 | 9 | 64.42% | 63.05% | 1.3675 | 634.3s | 332.8 MB |
| resnet18-finetune-lr3e-5 | resnet18 | fine-tuned | 3e-05 | 10 | 63.67% | 61.11% | 1.4859 | 655.2s | 466.5 MB |
| efficientnet_b0-frozen-lr1e-3 | efficientnet_b0 | frozen | 0.001 | 9 | 47.42% | 45.11% | 2.1109 | 585.3s | 81.1 MB |
| resnet18-frozen-lr1e-3 | resnet18 | frozen | 0.001 | 10 | 44.25% | 40.95% | 2.3354 | 551.5s | 93.7 MB |

## Reading

The strongest configuration is **efficientnet_b0-finetune-lr1e-4** at 72.75% validation accuracy and 70.76% macro F1.
Best frozen-backbone run: efficientnet_b0-frozen-lr1e-3 at 45.11% macro F1. Best fine-tuned run: efficientnet_b0-finetune-lr1e-4 at 70.76%, 25.65 points above it. Compare this against the original random search, where every fine-tuned trial used a learning rate of 1e-3 or 3e-3 and scored between 1.92% and 5.76% accuracy: the collapse there was caused by the learning rate, not by fine-tuning itself.
Across architectures: efficientnet_b0 reaches 70.76% macro F1 (efficientnet_b0-finetune-lr1e-4); resnet18 reaches 63.05% macro F1 (resnet18-finetune-lr1e-4).

## Extended 40-Epoch Follow-Up (Selected Winner)

Starting fresh from the same ImageNet-pretrained `efficientnet_b0` weights and seed 42 on the corrected `stratified_group_v2` split (`outputs/splits/cub_train_val_v2_seed42.json`), we extended only the epoch budget (`10 -> 40`) and early-stopping patience (`3 -> 5`, selecting by validation macro F1) while keeping all other hyperparameters identical to `efficientnet_b0-finetune-lr1e-4`.

| Run | Split | Images | Best / Total epochs | Loss | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `efficientnet_b0-finetune-lr1e-4` (10-epoch baseline) | Validation | 1,200 | 9 / 10 | 1.0015 | 72.75% | 72.89% | 73.25% | 70.76% |
| `efficientnet_b0-finetune-lr1e-4-ep40` (extended winner) | Validation (reloaded) | 1,200 | 15 / 20 | 1.0261 | **74.42%** | **75.25%** | **74.60%** | **72.83%** |
| `efficientnet_b0-finetune-lr1e-4-ep40` (extended winner) | Official test (`CUB_test`) | 5,794 | 15 / 20 | **0.9693** | **74.63%** | **75.65%** | **74.82%** | **74.28%** |

- Validation gain over the 10-epoch baseline: **+2.0750 percentage points** macro F1 (`0.728300` vs `0.707550`) and **+1.6667 percentage points** accuracy (`0.744167` vs `0.727500`).
- Checkpoint SHA-256: `4e2c146a9ca700e3ad2e39d7504a55b22a1a044ef9e3e50d5e702ffe2d8e50b5` (MLflow training run `317a9631839e482a938a64dca29422e5`, final test run `08a7382d835c41c78c257adbd42043c9`).

## Files

- `study_results.csv`, `study_results.json`: 10-epoch controlled study per-run metrics
- `figures/transfer_study.png`: validation accuracy and macro F1 per run
- `outputs/evaluation/p5_study_winner/`: official test metrics, per-class classification report, and 200x200 confusion matrix for the extended winner
- `outputs/final_submission/p5_extended/`: extended run config, epoch history, validation comparison, and Grad-CAM panels
