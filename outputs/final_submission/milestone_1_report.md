# From Pixels to Language: CUB-200-2011
## Milestone 1 Report - Image Classification

**Project:** CSE Deep Learning Final Project

**Dataset:** CUB-200-2011 via `Multimodal-Fatima/CUB_train` and `Multimodal-Fatima/CUB_test`

**Report scope:** Milestone 1 classification, search, evaluation, explainability, and data-quality work

**Environment:** Python 3.14, PyTorch 2.9.1+cu128, torchvision 0.24.1+cu128, NVIDIA RTX 3050 Laptop GPU

> This report is assembled from persisted repository artifacts and MLflow records. No model was retrained for report preparation. Historical legacy results and the corrected leakage-safe P4 and P5 results are labeled separately.

## 1. Introduction

The project studies fine-grained bird classification as the first stage of “From Pixels to Language.” Milestone 1 establishes a reproducible image-encoder workflow on the 200-class CUB-200-2011 bird dataset. It covers dataset inspection, preprocessing and augmentation, a convolutional network trained from scratch, ImageNet transfer learning, exhaustive Grid Search, seeded Random Search, MLflow tracking, held-out evaluation, error analysis, and Grad-CAM explanations.

The classification task maps an input bird image to one of 200 species classes. Image colorization and image captioning are Milestone 2 objectives and are not claimed complete here.

## 2. Dataset Description

The training source is the Hugging Face dataset `Multimodal-Fatima/CUB_train` (`train` split), with 5,994 images and 200 `ClassLabel` classes. The untouched test source is `Multimodal-Fatima/CUB_test` (`test` split), with 5,794 images. Class names and class-to-index mappings are taken from the dataset metadata and were checked for consistency between training and test.

Each training image has ten associated captions (59,940 raw captions). Caption artifacts are used for analysis only; captions are not inputs to the Milestone 1 classifier.

Two split generations must be distinguished:

| Split generation | Train | Validation | Use |
|---|---:|---:|---|
| Legacy random split (`seed=42`) | 4,796 | 1,198 | Historical P4/P5 searches and their original evaluations |
| Corrected `stratified_group_v2` | 4,794 | 1,200 | Corrected P4 and P5 training, model selection and final test evaluations |
| Untouched test split | - | - | 5,794 images, used only for final evaluation |

## 3. Exploratory Data Analysis

Persisted EDA is under `outputs/eda/`.

- Class counts range from 29 to 30 in the 5,994-image training source; no class is missing.
- Image widths range from 121 to 500 pixels and heights from 120 to 500 pixels.
- Channel modes are RGB for 5,990 images and grayscale (`L`) for 4 images.
- No corrupted or missing images were detected.
- Caption analysis found 59,940 captions, raw vocabulary size 6,690, cleaned vocabulary size 4,086, 1,879 hapax words, 27 non-ASCII captions, 641 within-image duplicate captions, and 13,448 captions without a final period.
- 506 caption typo candidates were recorded for review; no source labels or images were changed.

Figures include the class distribution, image dimensions, representative samples, captions-per-image, caption lengths, top words, and word-rank frequency:

![Class distribution](../eda/class_distribution.png)

![Representative samples](../eda/representative_samples.png)

## 4. Data Cleaning and Preprocessing

The audit is non-destructive. It identified one exact duplicate pixel-hash group, zero corrupted images, four grayscale images, and caption-quality candidates. Derived caption normalization and conservative typo-candidate files were saved separately under `outputs/data_audit/`; the original dataset, labels, class mapping, and images were not modified, and no samples were silently removed.

Training uses 224x224 images with:

```text
RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.75, 1.3333))
RandomHorizontalFlip(p=0.5)
RandomRotation(±15 degrees)
ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)
ToTensor()
ImageNet Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
RandomErasing(p=0.1, scale=(0.02, 0.15), ratio=(0.3, 3.3))
```

Validation and test use only deterministic resize, tensor conversion, and the same ImageNet normalization. No random training augmentation is applied to either evaluation split. The augmentation audit and eight original/augmented examples are in `outputs/eda/augmentation_audit.md` and `outputs/eda/augmentation_examples.png`.

![Augmentation examples](../eda/augmentation_examples.png)

## 5. Data Leakage Investigation and Correction

The audit found identical normalized pixel SHA-256 values for dataset indices 1712 and 1731, both label 57 (Pigeon Guillemot). Under the legacy random permutation split, index 1712 was in training and 1731 in validation. This creates a possible model-selection leakage because validation contains an exact duplicate of a training image.

The corrected split groups identical image hashes before splitting and uses a deterministic stratified group split with seed 42. It produces 4,794 training and 1,200 validation images, preserves all 200 classes in both subsets, and has zero duplicate groups crossing the boundary. Manifest:

`outputs/splits/cub_train_val_v2_seed42.json`

Manifest SHA-256: `6b003471157d8245087172e0792843b2413d0e8e5c5529f2ce534d82bb1925b2`

The historical searches and their checkpoints were not retroactively changed. The corrected P4 and P5 runs are new, separately namespaced experiments; legacy and corrected numbers must not be conflated.

## 6. Classification Models

### 6.1 P4 Scratch CNN

The P4 scratch model was developed in four stages: an initial baseline, an architecture comparison, a depth × width Grid Search, and a final longer training run with stronger regularization. Every stage after the baseline uses the corrected `stratified_group_v2` split, and every selection is made on validation macro F1.

**Initial baseline (legacy split).** `src/models/simple_cnn.py` implements a `SimpleCNN` with three convolutional blocks (convolution, batch normalization, ReLU, 2x2 max pooling), a 256-channel convolution with batch normalization and ReLU, adaptive global average pooling, dropout and a 200-way linear classifier. Its first Grid Search (8 configurations of learning rate, weight decay and dropout, 15 epochs, legacy split) reached only 5.94% test accuracy (Section 8). This weak result motivated the architecture work below.

**Architecture comparison.** `src/models/p4_variants.py` adds two deeper designs. The delayed-pooling CNN uses stages of two 3x3 convolutions and keeps full resolution in its first stage. The residual CNN uses the same stages with a skip connection around each pair of convolutions, using a 1x1 projection where the channel count changes. All three were trained for 10 epochs under identical settings:

<!-- AUTO:p4_architectures -->
Three from-scratch architectures were compared on identical data, seed, augmentation, learning rate, weight decay and epoch budget (`configs/p4_architecture.yaml`): the baseline `SimpleCNN`, a delayed-pooling CNN that keeps spatial resolution for longer, and a residual CNN with projection shortcuts. Selection is by validation macro F1.

| Architecture | Parameters | Best epoch | Val accuracy | Val macro F1 | Val loss | Train time (s) |
|---|---:|---:|---:|---:|---:|---:|
| residual_cnn | 1,268,680 | 10 | 5.92% | 3.54% | 4.6666 | 752 |
| simple_cnn | 440,776 | 9 | 4.75% | 3.00% | 4.7001 | 640 |
| delayed_pool_cnn | 1,224,616 | 10 | 3.25% | 1.96% | 4.8297 | 719 |

The strongest scratch architecture is **residual_cnn** at 3.54% validation macro F1. That is +0.54 macro-F1 points against the `SimpleCNN` baseline, whose single 256-channel bottleneck before global average pooling leaves only 256 features to separate 200 classes.
<!-- /AUTO:p4_architectures -->

The delayed-pooling and residual CNNs differ by only 44,064 parameters, the 1x1 shortcut projections. Without skip connections the deeper network learned slowest; with them it learned fastest, which is consistent with skip connections easing gradient flow. All scores are low after 10 epochs and the gaps are small, so this ranking is a short-budget signal. The residual CNN was still improving at its last epoch, which supported longer training in the next stages.

**Final P4 model.** The residual CNN selected by the Grid Search (Section 7: depth 5, base width 32, 3,606,728 parameters, `max_channels=384`, dropout 0.3) was retrained from scratch for 260 epochs with batch-level Mixup/CutMix, label smoothing and a warmup + cosine learning-rate schedule (`src/training/p4_mixup.py`, `configs/p4_mixup_260.yaml`):

| Setting | Value |
|---|---|
| Mixup / CutMix | Applied to 80% of batches; half Mixup (alpha 0.8), half CutMix (alpha 1.0) |
| Label smoothing | 0.1, on the training loss only |
| Schedule | 5-epoch linear warmup, then cosine decay from 1e-3 to 1e-5 |
| Unchanged from the grid | Split, seed, image size 224, batch size 16, AdamW, weight decay 0.0001, per-image augmentation |
| Selection | Best validation macro F1 over all 260 epochs; early stopping disabled |

The Mixup/CutMix hyperparameters were set to common defaults and were not tuned, because each 260-epoch run takes about five hours on a free Colab T4 GPU.

### 6.2 P5 ResNet18 Transfer Learning

`src/models/transfer_learning.py` constructs ImageNet-pretrained ResNet18, freezes the backbone for the selected best configuration, and replaces the original fully connected layer with dropout 0.2 plus a trainable 200-class linear head. The corrected P5 run used batch size 8, AdamW, learning rate 0.001, weight decay 0.0001, AMP, and a 10-epoch limit.

## 7. Hyperparameter Optimization

P4 uses exhaustive Grid Search. The final P4 grid searched the residual CNN's capacity on the corrected split: depth {4, 5} x base width {24, 32}, 4 trials of 40 epochs each, with learning rate and weight decay fixed (`docs/P4_GRID_DEPTH_WIDTH_RESULTS.md`). The initial SimpleCNN grid (8 configurations from 2 learning rates x 2 weight decays x 2 dropout values, legacy split) is kept as the historical baseline. P5 uses reproducible seeded Random Search: 8 unique trials sampled from a 36-configuration space (3 learning rates x 2 weight decays x 3 dropout values x 2 backbone-freezing choices).

**P4 residual CNN grid (corrected split, 40 epochs):**

| Trial | Depth | Base width | Parameters | Val accuracy | Val macro F1 | Val loss | Training time |
|---|---:|---:|---:|---:|---:|---:|---:|
| trial-01 | 4 | 24 | 724,040 | 13.75% | 12.07% | 4.2005 | 25.5 min |
| trial-02 | 4 | 32 | 1,268,680 | 15.67% | 13.53% | 4.1970 | 31.0 min |
| trial-03 | 5 | 24 | 2,829,128 | 31.33% | 29.16% | 3.0628 | 28.4 min |
| **trial-04** | **5** | **32** | **3,606,728** | **31.92%** | **30.13%** | **3.0525** | **33.4 min** |

Depth produced the largest gain: going from depth 4 to 5 raised validation macro F1 by about 17 points at both widths, while widening from 24 to 32 at depth 5 added under 1 point. All four trials were still improving at epoch 40, which motivated the longer final run in Section 6.1. On the official test split, the trial-04 grid winner reached 32.69% accuracy and 32.45% macro F1 (Section 8).

Historical best configurations of the original searches (legacy split) were:

| Part | Search | Best configuration | Best validation accuracy | Best validation macro F1 | Best validation loss |
|---|---|---|---:|---:|---:|
| P4 (initial SimpleCNN) | Grid, trial 003 | lr 0.001, wd 0.00001, dropout 0.2 | 5.8431% | 4.3671% | 4.61538 |
| P5 | Random, trial 005 | lr 0.001, wd 0.0001, dropout 0.2, frozen backbone | 45.3255% | 43.3089% | 2.16270 |

The recorded search wall-clock spans were 7,732.527 seconds for the initial P4 grid and 5,238.028 seconds for P5; the residual grid used 7,100 seconds of recorded training time. P4 and P5 use different architectures, batch sizes, training configurations, and search spaces. Consequently, their scores do not isolate Grid Search versus Random Search, and Random Search is not declared superior from these results.

Details and timing evidence are in `outputs/final_submission/search_comparison.md`.

<!-- AUTO:transfer_study -->
The random search in section 7 varied four factors at once and only ever fine-tuned at learning rates of 1e-3 and 3e-3. This controlled study changes one factor at a time, holding split, seed, image size, augmentation, batch size, epoch limit, optimizer and weight decay constant (`configs/p5_transfer_study.yaml`). All values are validation metrics on the duplicate-safe `stratified_group_v2` split.

| Run | Architecture | Backbone | Learning rate | Best epoch | Val accuracy | Val macro F1 | Val loss |
|---|---|---|---:|---:|---:|---:|---:|
| efficientnet_b0-finetune-lr1e-4 | efficientnet_b0 | fine-tuned | 0.0001 | 9 | 72.75% | 70.76% | 1.0015 |
| resnet18-finetune-lr1e-4 | resnet18 | fine-tuned | 0.0001 | 9 | 64.42% | 63.05% | 1.3675 |
| resnet18-finetune-lr3e-5 | resnet18 | fine-tuned | 3e-05 | 10 | 63.67% | 61.11% | 1.4859 |
| efficientnet_b0-frozen-lr1e-3 | efficientnet_b0 | frozen | 0.001 | 9 | 47.42% | 45.11% | 2.1109 |
| resnet18-frozen-lr1e-3 | resnet18 | frozen | 0.001 | 10 | 44.25% | 40.95% | 2.3354 |

Fine-tuning at an appropriate learning rate outperforms the frozen backbone by 25.65 macro-F1 points (efficientnet_b0-finetune-lr1e-4 at 70.76% against efficientnet_b0-frozen-lr1e-3 at 45.11%). In the original random search every fine-tuned trial scored between 1.92% and 5.76% accuracy; the cause was the learning rate, not fine-tuning itself. See section 12.1.

Across the two pretrained architectures: efficientnet_b0 peaks at 70.76% macro F1 (efficientnet_b0-finetune-lr1e-4); resnet18 peaks at 63.05% macro F1 (resnet18-finetune-lr1e-4).

![Transfer study](../transfer_study/figures/transfer_study.png)
<!-- /AUTO:transfer_study -->

![Search metric comparison](figures/metric_comparison.png)

## 8. Experimental Results

### Historical legacy test results

These results use the original legacy split-trained checkpoints and are retained for reproducibility:

| Model | Checkpoint | Test loss | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---:|---:|---:|---:|---:|
| P4 Scratch CNN | `outputs/checkpoints/p4_grid/grid-18850aea-trial-003/best_model.pth` | 4.58949 | 5.9372% | 6.3863% | 5.9414% | 4.5710% |
| P5 ResNet18 Transfer | `outputs/checkpoints/p5_random/random-618382b5-trial-005/best_model.pth` | 2.18142 | 45.3918% | 53.5463% | 45.7139% | 44.2733% |

### Final P4 model — residual CNN with Mixup/CutMix

Validation macro F1 selected epoch 221 of 260. Before the test set was used, horizontal-flip test-time augmentation (averaging the softmax of each image and its mirror) was compared on validation: it raised validation accuracy from 59.58% to 60.50% and macro F1 from 58.44% to 59.27%, so it was used for the single official test evaluation.

| Split | Images | Loss | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Validation (epoch 221, no TTA) | 1,200 | 2.13506 | 59.5833% | 62.5735% | 60.4854% | 58.4400% |
| Official test (flip TTA) | 5,794 | 2.05185 | 60.7180% | 62.7583% | 60.9233% | 60.7253% |

| P4 stage | Official test accuracy | Official test macro F1 |
|---|---:|---:|
| Initial SimpleCNN grid (legacy split) | 5.94% | 4.57% |
| Residual grid winner, trial 04, 40 epochs | 32.69% | 32.45% |
| **Residual + Mixup/CutMix, epoch 221, flip TTA** | **60.72%** | **60.73%** |

Mixup/CutMix slowed early learning (23.33% validation accuracy at epoch 40, against 31.92% for the grid run) but kept improving much longer; validation scores levelled off in the 56–59% range from about epoch 150. Test and validation scores agree (about 60%), so the model generalizes to unseen images. The test loss is the negative log-likelihood of the flip-averaged probabilities. Training accuracy in this run is measured against the dominant label of each mixed image and is not comparable with other runs. Evidence: `outputs/evaluation/p4_study_winner/`, `outputs/p4_scoped/runs/p4_residual_mix260/` and `outputs/P4_Unseen_Test_Results/` (grid winner; evaluated in Colab outside the CLI).

![P4 final run validation macro F1](../p4_scoped/runs/p4_residual_mix260/macro_f1.png)

### Final P5 model — fine-tuned EfficientNet-B0

We extended the training budget from 10 to 40 epochs and early-stopping patience from three to five epochs on the corrected split. We fine-tuned the full ImageNet-pretrained backbone with AdamW, learning rate 0.0001, batch size 8 and dropout 0.2. Validation macro F1 selected epoch 15. Training stopped at epoch 20. Reloading the checkpoint reproduced its validation macro F1 exactly.

| Split | Images | Loss | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 1,200 | 1.02608 | 74.4167% | 75.2520% | 74.6043% | 72.8300% |
| Official test | 5,794 | 0.96931 | 74.6289% | 75.6511% | 74.8227% | 74.2789% |

The extended run gained 2.0750 percentage points in validation macro F1 over the 10-epoch EfficientNet-B0 baseline (70.7550%). The test confusion matrix records 4,324 correct predictions. Its largest off-diagonal entry was 15 Caspian Terns predicted as Elegant Terns. Western Wood Pewee had the lowest class F1 (0.0588, 30 test images). [Per-class results](p5_extended/classification_report.csv)

### Earlier corrected ResNet18 test result

The corrected P5 checkpoint was trained with `stratified_group_v2` and evaluated once on the untouched 5,794-image test split:

| Test loss | Accuracy | Macro precision | Macro recall | Macro F1 |
|---:|---:|---:|---:|---:|
| 2.18914 | **44.9603%** | 52.8782% | 45.2582% | 44.1557% |

Evidence: `outputs/evaluation/p5_corrected/metrics.json`; MLflow final-test run `de57392f5f5e45a7861f39760775986e`.

<!-- AUTO:eval_geometry -->
> **Not run yet.** This section is generated by `python -m src.reporting.update_report` from `outputs/evaluation/p5_corrected_center_crop/metrics.json`. Produce it with `scripts/run_milestone1_completion.ps1 -Stage eval`, then rerun the updater.
<!-- /AUTO:eval_geometry -->

<!-- AUTO:final_results -->
All figures below are measured on the untouched 5,794-image `Multimodal-Fatima/CUB_test:test` split, used only after model selection.

| Model | Test loss | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| P4 Scratch CNN (legacy split) | 4.58949 | 5.94% | 6.39% | 5.94% | 4.57% |
| P5 ResNet18 Transfer (legacy split) | 2.18142 | 45.39% | 53.55% | 45.71% | 44.27% |
| P5 ResNet18 Transfer (corrected split) | 2.18914 | 44.96% | 52.88% | 45.26% | 44.16% |
| P4 best scratch architecture (corrected split) | 2.05185 | 60.72% | 62.76% | 60.92% | 60.73% |

Rows appear here only once their `metrics.json` exists; nothing is carried over by hand.
<!-- /AUTO:final_results -->

Training curves below use actual MLflow epoch histories for the historical best trials. The historical P4 SimpleCNN shows slow learning and substantial underfitting; the final P4 model's curves are in `outputs/p4_scoped/runs/p4_residual_mix260/`. P5 converges faster through transfer learning; validation loss reaches its minimum at epoch 8 and then increases, consistent with mild overfitting after that point. These observations are documented in `outputs/final_submission/training_curves_analysis.md`.

![Training and validation loss](figures/training_curves/loss_curves.png)

![Training and validation accuracy](figures/training_curves/accuracy_curves.png)

## 9. Error Analysis

The detailed error analysis in `outputs/evaluation/error_analysis.md` refers to the **historical legacy P5 checkpoint**, not the corrected P5 checkpoint. It reports the strongest classes as Brown Pelican (F1 0.8814), White Pelican (0.8780), and Green Violetear/Heermann Gull (0.8727). The weakest include five classes with F1 0.0000, including Common Tern, Fish Crow, Long-tailed Jaeger, Rusty Blackbird, and Western Gull.

Frequent measured confusions include Arctic Tern -> Forster's Tern (24), Common Tern -> Forster's Tern (23), Western Gull -> California Gull (22), and several other gull, tern, cormorant, hummingbird, tanager, and vireo pairs. These are visually related species groups, but that characterization is a domain interpretation of the measured confusion matrix, not a causal claim.

![Per-class F1](../evaluation/p5_per_class_f1.png)

![Most frequent confusions](../evaluation/p5_top_confusions.png)

## 10. Explainability

For the final EfficientNet-B0, we generated predicted-class Grad-CAM panels for the first four correct and four incorrect test predictions encountered. This small sample illustrates individual decisions. The examples below show the input, heatmap and overlay for one prediction of each kind.

![Final EfficientNet-B0, correct prediction](p5_extended/gradcam/correct_01.png)

![Final EfficientNet-B0, incorrect prediction](p5_extended/gradcam/wrong_01.png)

### Earlier ResNet18 analysis

Grad-CAM targets the final ResNet18 convolution (`model.layer4[-1].conv2`). It captures activations and gradients, computes channel-weighted activation maps, applies ReLU, upsamples, and normalizes each map to [0, 1]. The target class defaults to the model's predicted class unless explicitly supplied.

Eight corrected-P5 panels are under `outputs/gradcam_corrected/` (four correct and four incorrect). Each panel contains the original image, heatmap, overlay, true class, predicted class, and confidence. The maps are coarse attribution visualizations, not segmentation masks. They show some spatial structure but do not justify a general claim that the model focuses on the bird. Historical improved panels remain under `outputs/gradcam_improved/` and are not silently relabeled as corrected-P5 evidence.

![Corrected P5 Grad-CAM correct example](../gradcam_corrected/correct_01.png)

![Corrected P5 Grad-CAM incorrect example](../gradcam_corrected/wrong_01.png)

## 11. Published Benchmark

The contextual comparison is documented in `outputs/final_submission/published_benchmark_comparison.md` and `outputs/final_submission/figures/published_benchmark_reference.png`.

The paper *Explain via Any Concept: Concept Bottleneck Model with Open Vocabulary Concepts* reports 79.9% for a standard black-box ResNet18 on CUB-200-2011. It describes ImageNet-pretrained models, a 200-class head, 100 training epochs, and a default train/validation split. The value is a published reference only. It is not directly comparable to this project's corrected 44.9603% test accuracy because split, training duration, preprocessing, augmentation, optimization, checkpoint selection, and other protocol details differ. The accuracy gap is not attributed to any single factor.

## 12. Discussion and Limitations

- The scratch CNN improved from 5.94% (initial SimpleCNN) to 60.72% test accuracy (residual CNN with Mixup/CutMix), but remains 13.9 points below the pretrained EfficientNet-B0 (74.63%).
- The final P4 and P5 results are leakage-safe for the identified duplicate group, but the initial SimpleCNN grid and the ResNet18 random search were not rerun on the corrected split.
- The final P4 run changed several settings at once (Mixup/CutMix, label smoothing, schedule, length), so it measures the combined effect of the new recipe; its Mixup/CutMix settings were not tuned.
- The P4 architecture comparison used only 10 epochs, so its ranking is a short-budget signal.
- The corrected P5 test result is based on one selected checkpoint and one untouched test evaluation.
- Class-level performance is uneven; fine-grained seabird and related-species confusions remain prominent in the historical error analysis.
- The RTX 3050's memory constrained batch sizes and contributed to a relatively short corrected training budget.
- The requirements file is unpinned, and exact Hugging Face cache/network state is external to the repository.
- Team-member contributions were not present in the inspected documentation; placeholders are provided below rather than invented assignments.

## 13. Conclusion and Future Work

The final P5 EfficientNet-B0 achieved 74.6289% accuracy and 74.2789% macro F1 on the 5,794-image official test set. The final P4 scratch residual CNN, trained with Mixup/CutMix, achieved 60.7180% accuracy and 60.7253% macro F1 on the same test set, up from 32.69% for the 40-epoch grid winner and 5.94% for the initial SimpleCNN. Both selections used the corrected validation split. The earlier corrected ResNet18 achieved 44.9603% test accuracy and 44.1557% test macro F1.

Future work should rerun the initial P4/P5 searches under the corrected split if strictly comparable results are required, tune the Mixup/CutMix settings, expand training under a controlled compute budget, and investigate class-balanced or fine-grained modeling. Milestone 2 will address image colorization and image captioning.
