# outputs/: what each folder is

Final results are marked **final**. Everything marked *historical* is kept on purpose. These are
earlier runs that the reports discuss (what did not work, the leakage fix), and they are not the
submitted models. Model checkpoints (`.pth`) are on Google Drive (see the top of `README.md`), not
in Git.

## Milestone 1: classification

| Folder | What it is | Accuracy / macro F1 (test unless marked) |
|---|---|---|
| `evaluation/p4_study_winner/` | **final P4**, residual CNN from scratch, Mixup/CutMix, epoch 221 of 260, flip TTA | **60.72% / 60.73%** |
| `evaluation/p5_study_winner/` | **final P5**, EfficientNet-B0 fully fine-tuned, best epoch 15 of 20 (early stopping) | **74.63% / 74.28%** |
| `final_submission/p5_extended/` | final P5 training record: per-epoch metrics, classification report, Grad-CAM (4 correct, 4 wrong) | same model as above |
| `p4_scoped/runs/p4_residual_mix260/` | final P4 training record (curves, history) | validation 59.58% / 58.44% (no test score here; see `p4_study_winner`) |
| `p4_scoped/runs/p4_architectures-trial-0*/`, `p4_scoped/search/` | P4 architecture comparison (SimpleCNN, delayed pooling, residual) on the corrected split | validation only |
| `P4_Unseen_Test_Results/` | P4 depth x width grid winner after 40 epochs (made in Colab, outside the CLI) | 32.69% / 32.45% |
| `transfer_study/` | P5 controlled transfer study (ResNet18 vs EfficientNet-B0, frozen vs fine-tuned) | validation only |
| `evaluation/p5_corrected/`, `gradcam_corrected/` | earlier P5 ResNet18, retrained on the corrected (leak-free) split, and its Grad-CAM | 44.96% / 44.16% |
| `search_summaries/` | trial tables of the Grid Search (P4) and Random Search (P5) | validation only, by design |
| `final_submission/` | Milestone 1 report (`.md`, `.pdf`), search comparison, benchmark comparison, figures | see the rows above |
| `evaluation/p4/` | *historical*: initial SimpleCNN grid winner, legacy split | 5.94% / 4.57% |
| `evaluation/p5/` | *historical*: P5 ResNet18 random-search winner, legacy split | 45.39% / 44.27% |
| `evaluation/comparison.csv`, `evaluation/error_analysis.md`, `evaluation/p5_per_class_f1.png`, `evaluation/p5_top_confusions.png` | *historical*: comparison and error analysis of the two legacy checkpoints above | see `evaluation/p4/` and `evaluation/p5/` |

## Data understanding (Task 1.1)

| Folder | What it is |
|---|---|
| `eda/` | class distribution, image sizes, caption lengths, word frequencies, augmentation examples and audit |
| `data_audit/` | broken images, duplicate images (the leak that led to the corrected split), channel modes, caption typos |
| `splits/` | the corrected train/validation split (seed 42) used by all final models |
| `captions/` | cleaned captions, training-only vocabulary, typo corrections, length statistics |
| `colorization/` | example grayscale / colour pairs |

## Milestone 2: colorization and captioning

| Folder | What it is | Result (test unless marked) |
|---|---|---|
| `evaluation/colorization/` | **final colorization**, U-Net on fine-tuned EfficientNet-B0, with baselines and Zhang et al. | PSNR 24.57 dB, SSIM 0.935 |
| `evaluation/caption_cider/` | **final captioning model**, the same decoder after CIDEr-D self-critical training and consensus reranking | **BLEU-4 0.687, ROUGE-L 0.756, CIDEr-D 0.835** |
| `evaluation/caption/` | captioning first run (the result the final model improves on), LSTM + attention, beam 3, with baselines and BLIP | CIDEr-D 0.712 |
| `m2_training/colorization_frozen/`, `m2_training/colorization_finetune/` | colorization training curves and histories | validation PSNR 24.46 dB (frozen) / 24.75 dB (fine-tuned) |
| `m2_training/caption_lstm_attn/`, `m2_training/caption_lstm_attn_cider/` | captioning training curves, decoding comparisons | validation only (BLEU-4 0.681 with beam 3; follow-up CIDEr-D 0.837) |
| `m2_training/mlflow_export/` | MLflow export: every Milestone 2 run (table plus metric curves) | tracking evidence, no score of its own |

Each test set was evaluated once, after every choice was made on validation.
