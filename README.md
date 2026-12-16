# Deep Learning Final Project

## From Pixels to Language (CUB-200-2011)

This project is developed using Python and PyTorch on the CUB-200-2011 bird dataset
(`Multimodal-Fatima/CUB_train` and `Multimodal-Fatima/CUB_test`).

The system supports all three project tasks through one unified CLI (`python -m src.cli`):
- **Milestone 1:** Image Classification (`--task classification`)
- **Milestone 2 (Task 2.1):** Image Colorization (`--task colorization`)
- **Milestone 2 (Task 2.2):** Image Captioning (`--task caption`)

---

## Requirements

- Python 3.12+ (verified on Python 3.14, PyTorch 2.9.1+cu128, torchvision 0.24.1+cu128)
- Git
- PyTorch, torchvision, MLflow, Hugging Face `datasets`, `kornia`, `nltk`, `rouge-score`, `PyYAML`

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

1. In Google Drive (**Shared with me**), right-click `CUB_Team_Models` -> **Organize -> Add shortcut -> My Drive**.
2. In a fresh Colab notebook (GPU runtime), run:

```python
from google.colab import drive
drive.mount("/content/drive")
!ls /content/drive/MyDrive/CUB_Team_Models
# expected: M2_captioning  M2_colorization  P4_scratch_cnn  P5_efficientnet_b0

!git clone https://github.com/ahmesadek147/deep-learning-final-project.git
%cd deep-learning-final-project
!pip install -q -r requirements.txt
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

**Predict (colorize one photo at its original resolution and save an output image):**

```bash
python -m src.cli predict --task colorization \
  --image path/to/bird.jpg \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_colorization/unet_effb0_frozen/best_model.pth \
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

**CIDEr-D follow-up (`configs/caption_cider.yaml`, details in `docs/M2_CAPTION_CIDER.md`):** the same
decoder and frozen features, but every training caption each epoch, checkpoints chosen by
validation CIDEr-D, self-critical fine-tuning on a CIDEr-D reward, and decoding settings (beam,
length penalty, n-gram blocking, optional consensus reranking) chosen on validation only.

Test results (5,794 images, each run evaluated once; `outputs/evaluation/caption/` and
`outputs/evaluation/caption_cider/`):

| Method | BLEU-4 | ROUGE-L | CIDEr-D |
|---|---:|---:|---:|
| CIDEr-D follow-up (self-critical training + consensus reranking) | **0.687** | **0.756** | **0.835** |
| Original model (`configs/caption.yaml`, beam 3) | 0.668 | 0.745 | 0.712 |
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
# Beam search (beam size 3, default)
python -m src.cli predict --task caption \
  --image path/to/bird.jpg \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0/best_model.pth \
  --vocab outputs/captions/vocab.json \
  --beam-size 3

# Greedy decoding (beam size 1)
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

```bash
# Local tracking database
mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db

# Or start an MLflow tracking server
mlflow server --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` in your browser.

### 6. Run Unit Tests

All unit tests run offline on CPU with synthetic data (no GPU or dataset download required):

```bash
python -m pytest -q
```

---

## Milestone 1 — Image Classification (`--task classification`)

Both classification experiment paths (`p4` scratch CNN and `p5` transfer learning) use
`Multimodal-Fatima/CUB_train` (5,994 images), with `configs/experiment.yaml` holding shared
settings under `common`. Validation metrics are accuracy, macro precision, macro recall, and
macro F1.

```bash
# Part 4: complete grid search (8 configurations)
python -m src.cli search --part p4 --config configs/experiment.yaml

# Part 5: reproducible random search (8 trials)
python -m src.cli search --part p5 --config configs/experiment.yaml

# Run P4 followed by P5 with the same common configuration
python -m src.cli search --part both --config configs/experiment.yaml
```

Direct smoke training runs:

```bash
python -m src.cli train --task classification --part p4 --epochs 1 --max-train-samples 16 --max-val-samples 8
python -m src.cli train --task classification --part p5 --epochs 1 --max-train-samples 16 --max-val-samples 8
```

Single-image classification prediction:

```bash
python -m src.cli predict --task classification \
  --image path/to/bird.jpg \
  --checkpoint outputs/checkpoints/p5_random/<run-id>/best_model.pth
```

Final test evaluation on the untouched `CUB_test` split (this command reproduces the first
baseline checkpoints; the final P4 and P5 models reported in
`outputs/final_submission/milestone_1_report.md` are in the Drive folders `P4_scratch_cnn` and
`P5_efficientnet_b0`):

```bash
python -m src.cli evaluate --part both --config configs/experiment.yaml \
  --checkpoint-p4 outputs/checkpoints/p4_grid/grid-18850aea-trial-003/best_model.pth \
  --checkpoint-p5 outputs/checkpoints/p5_random/random-618382b5-trial-005/best_model.pth
```

Metrics and reports are written to `outputs/evaluation/`; Grad-CAM panels are written to
`outputs/gradcam/`.

---

## Project Structure

- `configs/`: YAML configurations (`experiment.yaml`, `colorization.yaml`, `colorization_finetune.yaml`, `caption.yaml`, `caption_cider.yaml`, P4/P5 study configs)
- `docs/`: Technical design notes and report documentation (`M2_METRICS.md`, `M2_COLORIZATION_MODEL.md`, `M2_CAPTION_DATA_AND_CLI.md`, `M2_CAPTION_MODEL.md`, `M2_CAPTION_CIDER.md`, `M2_FINAL_EVALUATION.md`)
- `notebooks/`: Exploratory notebooks
- `src/cli.py`, `src/predict.py`: Unified CLI and single-image inference entry points
- `src/data/`: Dataset handling (`captions.py`, `caption_dataset.py`, `colorization.py`, `augmentation.py`, `splits.py`)
- `src/models/`: Encoders and task models (`encoder_adapter.py`, `colorization.py`, `simple_cnn.py`, `p4_variants.py`, `transfer_learning.py`)
- `src/training/`: Training pipelines (`train_colorization.py`, `run_training.py`, `trainer.py`, `search.py`, `transfer_study.py`)
- `src/metrics_colorization.py`, `src/metrics_caption.py`, `src/evaluation.py`: Evaluation and metric functions
- `src/evaluate_colorization.py`, `src/evaluate_caption.py`, `src/final_evaluation_protocol.py`: Milestone 2 final test evaluation with baselines (test used once)
- `src/benchmarks/`: Open-source comparisons on our split and metrics (Zhang et al. colorization, zero-shot BLIP)
- `src/visualization/`: Grad-CAM and EDA plotting helpers
- `tests/`: Offline CPU unit and regression tests
- `outputs/`: Committed evidence (splits, EDA, caption tables & vocab, colorization examples, evaluation results, reports); heavy `.pth` checkpoints live on Google Drive (`CUB_Team_Models`)

---

## Team Contributions

### Milestone 1
- **P1:** Project setup, training loop, MLflow, CLI
- **P2:** Dataset, metrics, benchmarking
- **P3:** Captions, augmentation, Grad-CAM
- **P4:** CNN from scratch and Grid Search
- **P5:** Transfer learning and Random Search

### Milestone 2
- **Abdulrahman Mostafa:** Shared encoder adapter (`src/models/encoder_adapter.py`) + colorization U-Net model and training (`src/models/colorization.py`, `src/training/train_colorization.py`)
- **Ahmed Hesham:** Official test evaluation, visualizations, baselines, and open-source benchmarking for both tasks (`src/evaluate_colorization.py`, `src/evaluate_caption.py`, `src/benchmarks/`)
- **Ahmed Mostafa:** Caption data pipeline (`src/data/caption_dataset.py`, clean caption table, train-only `vocab.json`, length/OOV stats, unit tests) + unified CLI (`src/cli.py`, `src/predict.py`, `configs/caption.yaml`) and `README.md` commands for both tasks
- **Ahmed Sadek:** Captioning model (feature caching, LSTM + attention decoder, training, greedy/beam search inference)
- **Marwan:** Colorization data pipeline (`src/data/colorization.py`) + colorization and captioning metric functions (`src/metrics_colorization.py`, `src/metrics_caption.py`) with tests; CIDEr-D captioning follow-up (`configs/caption_cider.yaml`, `src/training/scst.py`, `src/caption_decoding_search.py`, `src/caption_rerank.py`, `docs/M2_CAPTION_CIDER.md`)
