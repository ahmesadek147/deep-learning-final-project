# Published Benchmark Comparison

## Purpose

This compares the final P5 classifier (fine-tuned EfficientNet-B0) with a published CUB-200-2011
result. It is a contextual comparison, not a controlled benchmark. The two evaluations use
different protocols, and the paper's result was not reproduced in this repository.

The first version of this file (30 Oct) compared the earlier frozen ResNet18 P5 model, because the
final EfficientNet-B0 model did not exist yet (it was trained on 6–7 Dec). That row is kept below
as history.

## Results

| Model | Backbone | Test data | Accuracy | Protocol |
|---|---|---|---:|---|
| **Final P5 (this project)** | ImageNet-pretrained EfficientNet-B0, fully fine-tuned, 200-class head | `Multimodal-Fatima/CUB_test` (5,794 images) | **74.63%** | Budget of 40 epochs; early stopping (patience 5) ended training at epoch 20, best epoch 15; lr 1e-4, batch 8, trained on 4,794 images of the duplicate-safe `stratified_group_v2` split, selected on validation macro F1, test evaluated once |
| Published reference | Standard black-box ResNet18 | CUB-200-2011 test | **79.9%** | Reported in *Explain via Any Concept* (ECCV 2024): ImageNet-pretrained, 200-class head, 100 epochs, default train/validation split |
| Earlier P5 (historical) | ImageNet-pretrained ResNet18, frozen backbone | `Multimodal-Fatima/CUB_test` (5,794 images) | 44.96% | 10 epochs, `stratified_group_v2` split |

Final P5 test metrics: accuracy 74.63%, macro precision 75.65%, macro recall 74.82%, macro F1
74.28%, loss 0.969. Evidence: `outputs/evaluation/p5_study_winner/metrics.json`,
`outputs/final_submission/p5_extended/` and MLflow run `08a7382d835c41c78c257adbd42043c9`.

Earlier P5 evidence: `outputs/evaluation/p5_corrected/metrics.json` and MLflow run
`de57392f5f5e45a7861f39760775986e`.

## Where the 5.3-point gap comes from

The published value is a reference point only. The accuracies are not directly comparable because:

- **Training data.** The project trains on 4,794 images and holds 1,200 out for validation and
  checkpoint selection. A default CUB protocol trains on all 5,994 training images, which is 25% more
  data, or about 30 per class instead of about 24.
- **Training length.** The project's run had a 40-epoch budget, but early stopping on validation
  macro F1 ended it at epoch 20 (best epoch 15). The paper states 100 epochs.
- **Backbone.** EfficientNet-B0 and ResNet18 have similar ImageNet accuracy, but they respond
  differently to fine-tuning recipes. Our own 10-epoch transfer study (validation only,
  `outputs/transfer_study/study_results.csv`) shows the effect of the recipe. Fine-tuning instead of
  freezing raised validation accuracy from 44.3% to 64.4% for ResNet18, and from 47.4% to 72.8% for
  EfficientNet-B0. The fine-tuned EfficientNet-B0 was the best of the four.
- **Split.** The project's split removes an exact duplicate image pair that would otherwise appear
  in both training and validation (see `outputs/data_audit/`).
- **Other details.** Preprocessing, augmentation, optimizer settings and checkpoint selection may
  differ, and the paper's full evaluation protocol is not reproduced here.

These differences mean the gap cannot be attributed to any single factor. The comparison shows that
the final model is in the expected range for a fine-tuned ImageNet backbone on CUB. It was trained
with less data and far fewer epochs than the reference, and it reaches about 93% of the reference
accuracy.

## Reference

*Explain via Any Concept: Concept Bottleneck Model with Open Vocabulary Concepts.* European
Conference on Computer Vision (ECCV), 2024.
[Paper PDF](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11588.pdf).

## Figure

`figures/published_benchmark_reference.png` shows the final P5, the earlier P5 and the published value side by side. The published bar is hatched to mark it as an external reference, not a controlled experiment.
