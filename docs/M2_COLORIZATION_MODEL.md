# Milestone 2: encoder adapter and colorization model

Code: `src/models/encoder_adapter.py`, `src/models/colorization.py`,
`src/training/train_colorization.py`, `configs/colorization*.yaml`.
Tests: `tests/test_encoder_adapter.py`, `tests/test_colorization_model.py`.
Data and metrics: `docs/M2_METRICS.md`.

## Encoder adapter

`build_encoder(name, checkpoint)` loads a Milestone 1 classifier, drops its
classification head, and returns a module whose forward pass gives a list of
feature maps from high to low resolution, plus `encoder.channels`.

| Encoder | Feature maps (224 input) | Channels |
|---|---|---|
| `p5_efficientnet_b0` (main, 74.6% test acc.) | 112, 56, 28, 14, 7 px (`model.features` blocks 1, 2, 3, 5, 8) | 16, 24, 40, 112, 1280 |
| `p4_residual` (scratch, 60.7%) | 224, 112, 56, 28, 14 px (its 5 stages) | 32, 64, 128, 256, 384 |

The blocks of EfficientNet-B0 are the last block at each resolution. Their
outputs are the natural skip connections, the same choice that U-Net libraries
make for this backbone. `encoder.freeze()` turns off gradients *and* keeps
BatchNorm in eval mode. A frozen encoder must not update its running statistics
on grey images, or its features drift even though no weight is trained. Captioning
uses `build_encoder(..., freeze=True)` and the last map (7x7x1280 = 49 regions).

## U-Net decoder

The deepest map (7x7x1280) is upsampled step by step to 14, 28, 56 and 112 px. At
each step, the encoder map of the same size is concatenated, followed by
two 3x3 conv + BatchNorm + ReLU (256, 128, 64 and 32 channels). A last step
upsamples to 224 px and concatenates the grey input itself, so colour edges follow
the real edges. A 1x1 conv gives 2 channels and `tanh` maps them to [-1, 1],
which is the a/b scale of the dataset. Bilinear upsampling is used rather than
transposed convolutions, which avoids checkerboard artefacts (Odena et al., 2016).
Parameters: encoder 4.0 M, decoder 4.5 M.

## Training

- **Loss:** L1 on a/b. L1 is used rather than L2 because L2 punishes large errors
  quadratically, so it averages harder and gives even greyer colours. Zhang et
  al. (2016) show that regression losses give desaturated results, which is
  why they classify over colour bins instead. We keep regression for simplicity
  and explain the trade-off in the report. Expect desaturated birds: when a bird
  could be red or blue, the safest L1 guess lies between them.
- **Optimiser:** AdamW, lr 1e-3 for the decoder, weight decay 1e-4. One warm-up
  epoch, then cosine decay. Mixed precision on GPU, gradient clipping at 1.0.
- **Experiment 1** (`configs/colorization.yaml`): the encoder stays frozen and
  only the decoder learns. This tests how much colour information the
  classification features already hold.
- **Experiment 2** (`configs/colorization_finetune.yaml`): the encoder is frozen
  for epochs 1-5, then fine-tuned at a 10x smaller learning rate. The decoder
  first learns to use the features, and only then are the features adjusted
  gently. This avoids random decoder gradients destroying the pretrained weights.
- **Selection:** the best epoch by validation PSNR is saved as `best_model.pth`.
  Training stops early after 6 epochs without a better PSNR. The test set is not
  used here.
- **Colab safety:** `last.pth` is written to Drive every epoch, and `--resume`
  continues the same run, including the optimiser, the history and the MLflow run.

## Commands

```bash
# Smoke test (CPU is fine): 64 images, 2 epochs, nothing on Drive
python -m src.training.train_colorization --config configs/colorization.yaml \
  --encoder-checkpoint path/to/P5/best_model.pth --checkpoint-dir outputs/checkpoints/colorization \
  --tracking-uri sqlite:///outputs/mlflow.db --run-name smoke \
  --epochs 2 --max-train-samples 64 --max-val-samples 32

# Experiment 1 and 2 on Colab (paths in the configs point at the shared Drive folder)
python -m src.training.train_colorization --config configs/colorization.yaml
python -m src.training.train_colorization --config configs/colorization_finetune.yaml

# After a disconnect: the same command plus --resume
python -m src.training.train_colorization --config configs/colorization.yaml --resume

# Colorize one photo with a trained model (output at the photo's own resolution)
python -m src.training.train_colorization --colorize bird.jpg \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_colorization/unet_effb0_frozen/best_model.pth \
  --output outputs/colorization/bird_colorized.png
```

Each run folder holds `best_model.pth`, `last.pth`, `history.csv`, `curves.png`
(train/val L1 and val PSNR, with a dashed line where the encoder was unfrozen) and
`summary.json`.

`best_model.pth` stores the full model and its settings, so
`load_colorization_model(path)` rebuilds it without the encoder checkpoint.
This is the hook for the CLI `predict --task colorization`.

## References

- Ronneberger, Fischer, Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
- Zhang, Isola, Efros. *Colorful Image Colorization.* ECCV 2016.
- Iizuka, Simo-Serra, Ishikawa. *Let there be Color!* SIGGRAPH 2016 (global + local features for colorization).
- Tan, Le. *EfficientNet: Rethinking Model Scaling for CNNs.* ICML 2019.
- Odena, Dumoulin, Olah. *Deconvolution and Checkerboard Artifacts.* Distill 2016.
- Loshchilov, Hutter. *Decoupled Weight Decay Regularization (AdamW).* ICLR 2019.
