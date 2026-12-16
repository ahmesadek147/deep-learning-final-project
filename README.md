# Deep Learning Final Project

## From Pixels to Language (CUB-200-2011)

This project is developed using Python and PyTorch on the CUB-200-2011 bird dataset
(`Multimodal-Fatima/CUB_train` and `Multimodal-Fatima/CUB_test`).

The system supports all three project tasks through one unified CLI (`python -m src.cli`):
- **Milestone 1:** Image Classification (`--task classification`)
- **Milestone 2 (Task 2.1):** Image Colorization (`--task colorization`)
- **Milestone 2 (Task 2.2):** Image Captioning (`--task caption`)

**Trained models.** The `.pth` checkpoints are too large for Git. They are in the shared Google Drive
folder [`CUB_Team_Models`](https://drive.google.com/drive/folders/1-2r54a3vu1g-DVe_K3K2UNUUcd1l5Wt8):

| Drive path | Model |
|---|---|
| `P4_scratch_cnn/best_model.pth` | Milestone 1, P4 residual CNN trained from scratch |
| `P5_efficientnet_b0/best_model.pth` | Milestone 1, P5 fine-tuned EfficientNet-B0 (also the encoder both Milestone 2 tasks build on) |
| `M2_colorization/unet_effb0_finetune/best_model.pth` | Colorization U-Net with fine-tuned encoder (final model, evaluated on test) |
| `M2_colorization/unet_effb0_frozen/best_model.pth` | Colorization U-Net with frozen encoder (compared on validation) |
| `M2_captioning/lstm_attn_effb0_cider/best_model.pth` | Captioning LSTM + attention decoder after CIDEr-D self-critical training (final model, evaluated on test) |
| `M2_captioning/lstm_attn_effb0/best_model.pth` | Captioning LSTM + attention decoder, first run (evaluated on test; the final model improves on it) |

---

## Requirements

- Python 3.12+ (verified on Python 3.14, PyTorch 2.9.1+cu128, torchvision 0.24.1+cu128)
- Git
- PyTorch, torchvision, MLflow, Hugging Face `datasets`, `kornia`, `nltk`, `rouge-score`, `pycocoevalcap` (CIDEr-D), `PyYAML`
  (full list with versions in `requirements.txt`)

## Setup

### Local Machine

```bash
git clone https://github.com/ahmesadek147/deep-learning-final-project.git
cd deep-learning-final-project
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### Fresh Google Colab + Shared Google Drive

1. Open the shared folder [`CUB_Team_Models`](https://drive.google.com/drive/folders/1-2r54a3vu1g-DVe_K3K2UNUUcd1l5Wt8).
   In Google Drive (**Shared with me**), right-click `CUB_Team_Models` -> **Organize -> Add shortcut -> My Drive**,
   so Colab finds it under `MyDrive`.
2. In a fresh Colab notebook (GPU runtime), run:

```python
from google.colab import drive
drive.mount("/content/drive")
!ls /content/drive/MyDrive/CUB_Team_Models
# expected: M2_captioning  M2_colorization  M2_results  P4_scratch_cnn  P5_efficientnet_b0

!git clone https://github.com/ahmesadek147/deep-learning-final-project.git
%cd deep-learning-final-project
# Colab already has PyTorch and torchvision, so install only the missing packages.
# Don't run `pip install -r requirements.txt` here: it would replace Colab's PyTorch build.
!pip install -q kornia nltk rouge-score pycocoevalcap mlflow datasets
```

---

## Milestone 2 — Image Colorization and Image Captioning

Both Milestone 2 tasks reuse the Milestone 1 fine-tuned **P5 EfficientNet-B0** encoder
(`/content/drive/MyDrive/CUB_Team_Models/P5_efficientnet_b0/best_model.pth`) and the exact
duplicate-safe v2 split manifest (`outputs/splits/cub_train_val_v2_seed42.json`: 4,794 train /
1,200 validation from `CUB_train`, and official `CUB_test` with 5,794 images reserved strictly for
final test evaluation).

### 1. Prepare / Verify Milestone 2 Data Artifacts

The shared clean caption table and training-only vocabulary are committed in `outputs/captions/`
(`clean_captions.json`, `vocab.json`, `caption_stats.json`, `typo_corrections.json`). To rebuild
them from scratch or regenerate the colorization pair figure:

```bash
# Rebuild clean caption tables (train/val/test), training-only vocab (1,143 tokens, min_freq=5),
# length statistics (p95 = 25 words -> max_length = 27 tokens), and length plot:
python -m src.data.caption_dataset

# Verify colorization pairs and regenerate the 8-pair grayscale | colour grid:
python -m src.data.colorization --figure outputs/colorization/example_pairs.png
```

### 2. Task 2.1 — Image Colorization (`--task colorization`)

**Smoke test (local CPU/GPU, 64 train / 32 val images, 2 epochs):**

```bash
python -m src.cli train --task colorization --config configs/colorization.yaml \
  --encoder-checkpoint path/to/P5_efficientnet_b0/best_model.pth \
  --checkpoint-dir outputs/checkpoints/colorization \
  --tracking-uri sqlite:///outputs/mlflow.db \
  --run-name smoke --epochs 2 --max-train-samples 64 --max-val-samples 32
```

**Full training on Google Colab (paths in YAML point to `CUB_Team_Models` on Drive):**

```bash
# Experiment 1: frozen EfficientNet-B0 encoder (decoder only)
python -m src.cli train --task colorization --config configs/colorization.yaml

# Experiment 2: frozen for epochs 1-5, then fine-tune encoder at 0.1x lr from epoch 6
python -m src.cli train --task colorization --config configs/colorization_finetune.yaml

# Resume after a Colab disconnect (continues weights, optimizer, history, and MLflow run)
python -m src.cli train --task colorization --config configs/colorization.yaml --resume
```

Test results (5,790 colour images of `CUB_test`, evaluated once; `outputs/evaluation/colorization/`):

| Method | PSNR (dB) ↑ | MAE ↓ | SSIM ↑ |
|---|---:|---:|---:|
| **U-Net on the fine-tuned EfficientNet-B0 encoder (final)** | **24.57** | **0.0447** | **0.935** |
| Average training colour baseline | 22.84 | 0.0564 | 0.926 |
| Grayscale baseline (a = b = 0) | 22.71 | 0.0587 | 0.926 |
| Zhang et al. ECCV16, zero-shot | 22.07 | 0.0578 | 0.920 |

**Predict (colorize one photo at its original resolution and save an output image):**

```bash
# unet_effb0_finetune is the final model (chosen on validation, evaluated on test)
python -m src.cli predict --task colorization \
  --image path/to/bird.jpg \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_colorization/unet_effb0_finetune/best_model.pth \
  --output outputs/colorization/bird_colorized.png
```

### 3. Task 2.2 — Image Captioning (`--task caption`)

The encoder stays **frozen** as required by the project brief. Settings live in
`configs/caption.yaml` (using `outputs/captions/clean_captions.json`,
`outputs/captions/vocab.json`, and cached encoder features in `data.features_dir`).

**Train on Google Colab (with MLflow and checkpoints saved to Drive):**

```bash
# Full training run
python -m src.cli train --task caption --config configs/caption.yaml

# Resume after a Colab disconnect
python -m src.cli train --task caption --config configs/caption.yaml --resume

# Local smoke run (override epochs, sample counts, checkpoint dir, and local MLflow DB)
python -m src.cli train --task caption --config configs/caption.yaml \
  --checkpoint-dir outputs/checkpoints/caption \
  --tracking-uri sqlite:///outputs/mlflow.db \
  --run-name smoke --epochs 2 --max-train-samples 64 --max-val-samples 32
```

**Final captioning model: the CIDEr-D follow-up (improves on the first run above; `configs/caption_cider.yaml`,
details in `docs/M2_CAPTION_CIDER.md`):** the same
decoder and frozen features, but every training caption each epoch, checkpoints chosen by
validation CIDEr-D, self-critical fine-tuning on a CIDEr-D reward, and decoding settings (beam,
length penalty, n-gram blocking, optional consensus reranking) chosen on validation only.

Test results (5,794 images, each run evaluated once; `outputs/evaluation/caption/` and
`outputs/evaluation/caption_cider/`):

| Method | BLEU-4 | ROUGE-L | CIDEr-D |
|---|---:|---:|---:|
| **Final model: CIDEr-D follow-up** (self-critical training + consensus reranking) | **0.687** | **0.756** | **0.835** |
| First run (`configs/caption.yaml`, beam 3), the starting point it improves on | 0.668 | 0.745 | 0.712 |
| Nearest neighbour baseline (k = 10) | 0.665 | 0.741 | 0.777 |
| Prior caption baseline | 0.606 | 0.713 | 0.329 |
| BLIP base, zero-shot | 0.075 | 0.330 | 0.034 |

```bash
python -m src.cli train --task caption --config configs/caption_cider.yaml        # ~25 min on a T4
python -m src.caption_rerank --config configs/caption_cider.yaml \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0_cider/best_model.pth
python -m src.cli evaluate --task caption --config configs/caption_cider.yaml --use-decoding-choice \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0_cider/best_model.pth \
  --output-dir outputs/evaluation/caption_cider
```

**Predict (generate and print a caption for one image):**

```bash
# Final model (CIDEr-D follow-up), beam 5 as chosen on validation. Consensus reranking needs the
# training-image features, so it runs in `evaluate` only; predict uses plain beam search.
python -m src.cli predict --task caption \
  --image path/to/bird.jpg \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0_cider/best_model.pth \
  --vocab outputs/captions/vocab.json \
  --beam-size 5

# First run, beam search (beam size 3, default)
python -m src.cli predict --task caption \
  --image path/to/bird.jpg \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0/best_model.pth \
  --vocab outputs/captions/vocab.json \
  --beam-size 3

# First run, greedy decoding (beam size 1)
python -m src.cli predict --task caption \
  --image path/to/bird.jpg \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0/best_model.pth \
  --vocab outputs/captions/vocab.json \
  --beam-size 1
```

### 4. Final Test Evaluation, Baselines and Open-Source Comparison

The test set is opened once per model, after the checkpoint was chosen on validation. Each
evaluator refuses to overwrite an existing `metrics.json` (`--force` is only for re-running a
crashed evaluation). Check the pipeline on validation first; `--eval-split val` never reads test.
The whole sequence for Colab is in `scripts/run_m2_final_evaluation.sh`; design notes in
`docs/M2_FINAL_EVALUATION.md`.

```bash
# Pipeline check on 64 validation images (writes outputs/evaluation/<task>_val_smoke/)
python -m src.cli evaluate --task colorization --config configs/colorization_finetune.yaml \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_colorization/unet_effb0_finetune/best_model.pth \
  --eval-split val --max-eval-samples 64

# Cache the test features with the same frozen encoder (existing train/val caches are kept)
python -m src.training.train_caption --config configs/caption.yaml --cache-only

# Official test run, once: colorization vs grayscale and average-colour baselines
python -m src.cli evaluate --task colorization --config configs/colorization_finetune.yaml \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_colorization/unet_effb0_finetune/best_model.pth

# Official test run, once: captioning (beam 3) vs nearest-neighbour and prior-caption baselines
python -m src.cli evaluate --task caption --config configs/caption.yaml --beam-size 3 \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0/best_model.pth

# Open-source models on the same test split with the same metrics
git clone https://github.com/richzhang/colorization /content/zhang_colorization
python -m src.benchmarks.zhang_colorization --repo-dir /content/zhang_colorization
pip install transformers && python -m src.benchmarks.blip_caption
```

Results land in `outputs/evaluation/colorization/` and `outputs/evaluation/caption/`:
`metrics.json`, per-image scores, `results_table.md` (every method in one table) and the
figures (best/worst PSNR grids, PSNR gain histogram, good/bad caption examples, attention map).

### 5. View MLflow Experiments

The Milestone 2 runs were tracked in two SQLite databases in the Drive folder
(`M2_colorization/mlflow.db` and `M2_captioning/mlflow.db`). A committed export of every run
(runs table and metric curves) is in `outputs/m2_training/mlflow_export/`.

```bash
# Open the Drive databases (copy them first so the originals are never written to)
mlflow ui --backend-store-uri sqlite:///path/to/M2_captioning/mlflow.db
mlflow ui --backend-store-uri sqlite:///path/to/M2_colorization/mlflow.db

# A local smoke run's database
mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db

# Re-export a tracking store as tables and curves (read-only)
python -m src.reporting.export_mlflow --tracking-uri sqlite:///path/to/mlflow.db
```

Open `http://127.0.0.1:5000` in your browser.

### 6. Run Unit Tests

The tests run on CPU with synthetic data. The few tests that read the real CUB data from Hugging Face
are skipped when it is unavailable (222 tests pass on a fresh Colab clone):

```bash
python -m pytest -q
```

---

## Milestone 1 — Image Classification (`--task classification`)

All classification runs use `Multimodal-Fatima/CUB_train` (5,994 images) with the duplicate-safe
v2 split (`outputs/splits/cub_train_val_v2_seed42.json`: 4,794 train / 1,200 validation). Models
are selected on validation macro F1; the official `CUB_test` split (5,794 images) was evaluated
once per final model. Full results: `outputs/final_submission/milestone_1_report.md`.

**Data understanding and EDA (Task 1.1)** (results committed in `outputs/eda/`, `outputs/data_audit/`,
`outputs/splits/` and `outputs/captions/`):

```bash
# Class distribution, image sizes, caption statistics, broken images, duplicate images, channel modes
python -m src.data.run_dataset_audit          # writes outputs/eda/ and outputs/data_audit/
# Augmentation examples and audit of the configured transforms
python -m src.data.run_augmentation_audit     # writes outputs/eda/augmentation_*
# Duplicate-safe stratified train/validation split (fixes the duplicate leak found by the audit)
python -m src.data.build_split_manifest       # writes outputs/splits/
# Clean caption tables and training-only vocabulary (see Milestone 2, step 1)
python -m src.data.caption_dataset
```

**Final models** (checkpoints in the Drive folder above):

| Model | Test accuracy | Test macro F1 | Checkpoint |
|---|---:|---:|---|
| P4: residual CNN trained from scratch, Mixup/CutMix, epoch 221 of 260 (flip test-time augmentation) | 60.72% | 60.73% | `P4_scratch_cnn/best_model.pth` |
| P5: ImageNet-pretrained EfficientNet-B0, fully fine-tuned | 74.63% | 74.28% | `P5_efficientnet_b0/best_model.pth` |

**Train the final models:**

```bash
# P4: the grid-selected residual CNN (depth 5, width 32), trained from scratch for 260 epochs
# with Mixup/CutMix, label smoothing and warmup + cosine LR (writes outputs/p4_scoped/runs/p4_residual_mix260/)
python -m src.training.p4_mixup --config configs/p4_mixup_260.yaml \
  --output-root outputs/p4_scoped --run-id p4_residual_mix260
# ... add --resume to continue after a Colab disconnect

# P5: controlled transfer study (ResNet18 and EfficientNet-B0, frozen vs fine-tuned, one factor at a time)
python -m src.training.transfer_study --config configs/p5_transfer_study.yaml
# ... or only the final model's configuration
python -m src.training.transfer_study --config configs/p5_transfer_study.yaml --only efficientnet_b0-finetune-lr1e-4
```

The final P5 checkpoint is `efficientnet_b0-finetune-lr1e-4` with a longer budget: set
`common.training.epochs: 40` and `common.early_stopping.patience: 5` in
`configs/p5_transfer_study.yaml` (the committed study uses 10 epochs and patience 3).

**Evaluate on the official test split** (writes metrics, classification report, confusion matrix
and Grad-CAM panels; use new output folders so the committed results are not overwritten):

```bash
python -m src.cli evaluate --part p5 --config configs/experiment.yaml \
  --checkpoint-p5 /content/drive/MyDrive/CUB_Team_Models/P5_efficientnet_b0/best_model.pth \
  --output-dir outputs/evaluation/p5_rerun --gradcam-dir outputs/gradcam_p5_rerun

python -m src.cli evaluate --part p4 --config configs/experiment.yaml \
  --checkpoint-p4 /content/drive/MyDrive/CUB_Team_Models/P4_scratch_cnn/best_model.pth \
  --output-dir outputs/evaluation/p4_rerun --gradcam-dir outputs/gradcam_p4_rerun
```

The committed P4 test result (`outputs/evaluation/p4_study_winner/`) averaged each image with its
horizontal mirror (chosen on validation, see `docs/P4_GRID_DEPTH_WIDTH_RESULTS.md`); `src.cli
evaluate` scores single images, so its P4 numbers come out slightly lower.

**Predict one image** with the final model:

```bash
python -m src.cli predict --task classification \
  --image path/to/bird.jpg \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/P5_efficientnet_b0/best_model.pth
```

**Hyperparameter searches** (report section 7). These ran first, on the earlier random split, and
produced the Grid Search vs Random Search comparison:

```bash
# Part 4: grid search over the initial SimpleCNN (8 configurations)
python -m src.cli search --part p4 --config configs/experiment.yaml

# Part 5: seeded random search over ResNet18 (8 trials)
python -m src.cli search --part p5 --config configs/experiment.yaml

# P4 architecture comparison on the v2 split (SimpleCNN vs delayed pooling vs residual, 10 epochs)
python -m src.training.p4_experiments architectures --config configs/p4_architecture.yaml
# The residual depth x width grid (4 trials x 40 epochs) that chose depth 5, width 32:
# configs/p4_residual_depth_width_40.yaml, results in docs/P4_GRID_DEPTH_WIDTH_RESULTS.md
```

Direct smoke training runs:

```bash
python -m src.cli train --task classification --part p4 --epochs 1 --max-train-samples 16 --max-val-samples 8
python -m src.cli train --task classification --part p5 --epochs 1 --max-train-samples 16 --max-val-samples 8
```

---

## Project Structure

- `configs/`: YAML configurations (`experiment.yaml`, `colorization.yaml`, `colorization_finetune.yaml`, `caption.yaml`, `caption_cider.yaml`, P4/P5 study configs)
- `docs/`: Technical design notes and report documentation (`M2_METRICS.md`, `M2_COLORIZATION_MODEL.md`, `M2_CAPTION_DATA_AND_CLI.md`, `M2_CAPTION_MODEL.md`, `M2_CAPTION_CIDER.md`, `M2_FINAL_EVALUATION.md`)
- `notebooks/`: Exploratory notebooks
- `src/cli.py`, `src/predict.py`: Unified CLI and single-image inference entry points
- `src/caption_inference.py`: Caption decoding (greedy and beam search) used by prediction and evaluation
- `src/caption_decoding_search.py`, `src/caption_rerank.py`: CIDEr-D follow-up: decoding settings and consensus reranking chosen on validation
- `src/data/`: Dataset handling (`captions.py`, `caption_dataset.py`, `colorization.py`, `augmentation.py`, `splits.py`) and the EDA / audit scripts (`run_dataset_audit.py`, `run_augmentation_audit.py`, `build_split_manifest.py`)
- `src/models/`: Encoders and task models (`encoder_adapter.py`, `colorization.py`, `caption_decoder.py`, `simple_cnn.py`, `p4_variants.py`, `transfer_learning.py`)
- `src/training/`: Training pipelines (`train_colorization.py`, `train_caption.py`, `scst.py`, `run_training.py`, `trainer.py`, `search.py`, `search_comparison.py`, `p4_experiments.py`, `p4_mixup.py`, `transfer_study.py`)
- `src/metrics_colorization.py`, `src/metrics_caption.py`, `src/evaluation.py`: Evaluation and metric functions
- `src/evaluate_colorization.py`, `src/evaluate_caption.py`, `src/final_evaluation_protocol.py`: Milestone 2 final test evaluation with baselines (test used once)
- `src/benchmarks/`: Open-source comparisons on our split and metrics (Zhang et al. colorization, zero-shot BLIP)
- `src/visualization/`: Grad-CAM and EDA plotting helpers
- `src/reporting/`: MLflow export and report PDF builder
- `scripts/`: End-to-end run scripts (`run_m2_final_evaluation.sh`, Milestone 1 completion scripts)
- `tests/`: Offline CPU unit and regression tests
- `outputs/`: Committed evidence (splits, EDA, caption tables & vocab, colorization examples, evaluation results, reports; `outputs/README.md` says which folders are final and which are historical); heavy `.pth` checkpoints live on Google Drive ([`CUB_Team_Models`](https://drive.google.com/drive/folders/1-2r54a3vu1g-DVe_K3K2UNUUcd1l5Wt8))

---

## Team Contributions

### Milestone 1
- **Ahmed Sadek (P1):** Project setup, training loop, MLflow, CLI
- **Abdulrahman Mostafa (P2):** Dataset, metrics, benchmarking
- **Ahmed Hesham (P3):** Captions, augmentation, Grad-CAM
- **Marwan Wagih (P4):** CNN from scratch and Grid Search
- **Ahmed Mostafa (P5):** Transfer learning and Random Search

### Milestone 2
- **Abdulrahman Mostafa:** Shared encoder adapter (`src/models/encoder_adapter.py`) + colorization U-Net model and training (`src/models/colorization.py`, `src/training/train_colorization.py`)
- **Ahmed Hesham:** Official test evaluation, visualizations, baselines, and open-source benchmarking for both tasks (`src/evaluate_colorization.py`, `src/evaluate_caption.py`, `src/benchmarks/`); improved captioning model, the final one: CIDEr-D 0.712 → 0.835 (`configs/caption_cider.yaml`, `src/training/scst.py`, `src/caption_decoding_search.py`, `src/caption_rerank.py`, `docs/M2_CAPTION_CIDER.md`)
- **Ahmed Mostafa:** Caption data pipeline (`src/data/caption_dataset.py`, clean caption table, train-only `vocab.json`, length/OOV stats, unit tests) + unified CLI (`src/cli.py`, `src/predict.py`, `configs/caption.yaml`) and `README.md` commands for both tasks
- **Ahmed Sadek:** Captioning model: LSTM + attention decoder (`src/models/caption_decoder.py`), feature caching and training (`src/training/train_caption.py`), greedy/beam search inference (`src/caption_inference.py`), with tests (`tests/test_caption_model.py`) and design notes (`docs/M2_CAPTION_MODEL.md`)
- **Marwan Wagih:** Colorization data pipeline (`src/data/colorization.py`) + all metric functions for both tasks (`src/metrics_colorization.py`, `src/metrics_caption.py`) with tests
