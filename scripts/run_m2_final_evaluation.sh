#!/usr/bin/env bash
# Milestone 2 final evaluation on Colab (GPU runtime, Drive mounted, repo cloned and requirements installed).
# Run from the repository root:  bash scripts/run_m2_final_evaluation.sh
#
# Order matters: the validation checks run first, and the test set is only opened in step 3, once.
set -euo pipefail

DRIVE=/content/drive/MyDrive/CUB_Team_Models
COLOR_CKPT=$DRIVE/M2_colorization/unet_effb0_finetune/best_model.pth
CAPTION_CKPT=$DRIVE/M2_captioning/lstm_attn_effb0/best_model.pth

# 1. Pipeline check on 64 VALIDATION images (writes to outputs/evaluation/<task>_val_smoke/).
python -m src.cli evaluate --task colorization --config configs/colorization_finetune.yaml \
  --checkpoint "$COLOR_CKPT" --eval-split val --max-eval-samples 64

# 2. Cache the test features with the frozen encoder (train/val caches already exist and are skipped).
python -m src.training.train_caption --config configs/caption.yaml --cache-only

python -m src.cli evaluate --task caption --config configs/caption.yaml \
  --checkpoint "$CAPTION_CKPT" --beam-size 3 --eval-split val --max-eval-samples 64

# 3. The official test run, once per model.
python -m src.cli evaluate --task colorization --config configs/colorization_finetune.yaml \
  --checkpoint "$COLOR_CKPT"
python -m src.cli evaluate --task caption --config configs/caption.yaml \
  --checkpoint "$CAPTION_CKPT" --beam-size 3

# 4. Open-source models on the same test split with the same metrics.
[ -d /content/zhang_colorization ] || git clone https://github.com/richzhang/colorization /content/zhang_colorization
python -m src.benchmarks.zhang_colorization --repo-dir /content/zhang_colorization \
  --config configs/colorization_finetune.yaml
pip install -q transformers
python -m src.benchmarks.blip_caption --config configs/caption.yaml

# 5. Keep a copy on Drive (the small JSON/CSV/PNG results are also meant to be committed).
mkdir -p "$DRIVE/M2_evaluation"
cp -r outputs/evaluation/colorization outputs/evaluation/caption "$DRIVE/M2_evaluation/"
cat outputs/evaluation/colorization/results_table.md outputs/evaluation/caption/results_table.md
