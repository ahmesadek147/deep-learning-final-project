# Milestone 2: captioning model

Code: `src/models/caption_decoder.py`, `src/caption_inference.py`,
`src/training/train_caption.py`, `configs/caption.yaml`. Tests: `tests/test_caption_model.py`.
Data, vocabulary and CLI: `docs/M2_CAPTION_DATA_AND_CLI.md`. Metrics: `docs/M2_METRICS.md`.

## Architecture (Show, Attend and Tell, Xu et al. 2015)

- **Encoder (frozen):** the P5 EfficientNet-B0 from Milestone 1, without its head
  (`build_encoder(..., freeze=True)`). Its last feature map, 7x7x1280, is treated as
  49 image regions with 1280 numbers each. The brief requires the encoder to be frozen.
  A fingerprint of its weights is checked at the end of training to prove that it
  did not change.
- **Initial state:** h0 and c0 = tanh(Linear(mean of the 49 regions)), so the LSTM
  starts from a summary of the whole image.
- **Additive (Bahdanau) attention:** at every word, a score is computed for each region
  from the region and the LSTM state. A softmax turns the scores into 49 weights, and
  the context is the weighted sum of the regions. A sigmoid gate from the state scales
  the context, so the model can rely less on the image for words such as "a" and "the".
  This is how "red" can look at the breast and "beak" at the head.
- **LSTM cell (512 units):** its input is the previous word's embedding (256 numbers)
  joined with the context (1280 numbers). Dropout 0.3 is applied before the linear
  layer, which outputs scores over the 1,143-word vocabulary.
- **Parameters:** about 7.5 M, all in the decoder.

## Training

- **Teacher forcing:** the decoder sees `<start>` plus the true caption, and at every
  position it predicts the next word. A random one of the image's 10 captions is used
  each epoch, which acts as data augmentation for the text.
- **Loss:** cross-entropy that ignores `<pad>`, plus the doubly stochastic attention
  penalty `alpha_c * (1 - sum over time of the attention)^2`. The penalty pushes the
  attention to visit every region over the course of a caption.
- **Optimiser:** AdamW at lr 1e-3, weight decay 1e-4, gradients clipped at 5. The
  learning rate is halved after 2 epochs without a better validation BLEU-4, and
  training stops early after 6.
- **Selection:** every epoch, greedy captions for all 1,200 validation images are scored
  with BLEU-1 to 4 and ROUGE-L against all their references. The best BLEU-4 epoch is
  saved as `best_model.pth`.
- **Speed:** the features are cached once (`train.pt`, `val.pt` in float16), so an
  epoch is a few seconds on a T4 and about a minute on a laptop CPU.

## Decoding

- **Greedy:** take the most likely word at each step, until `<end>` or 27 tokens.
- **Beam search (k = 3):** keep the 3 best partial captions by total log-probability.
  Finished captions are compared by log-probability / length^0.7, so short captions are
  not automatically preferred. Beam search usually gives slightly higher BLEU than
  greedy, at the cost of a little speed.
- At the end of training, the best model is scored on validation with both methods, in
  `decoding_comparison.json`. That is the greedy vs beam experiment for the report.

## Commands

```bash
# Colab: train (caches train/val features to Drive on the first run)
python -m src.cli train --task caption --config configs/caption.yaml
python -m src.cli train --task caption --config configs/caption.yaml --resume       # after a disconnect

# Ablation: no attention (context = mean of the regions)
# set model.decoder_type: lstm and checkpoint.run_name: lstm_noattn_effb0 in a copy of the config

# Test features for the final evaluation (Ahmed Hesham), once
python -m src.training.train_caption --config configs/caption.yaml --cache-only

# One photo
python -m src.cli predict --task caption --image bird.jpg \
  --checkpoint /content/drive/MyDrive/CUB_Team_Models/M2_captioning/lstm_attn_effb0/best_model.pth --beam-size 3
```

Each run folder holds `best_model.pth` (the decoder, its settings and the vocabulary),
`last.pth`, `history.csv`, `curves.png` (loss and validation BLEU/ROUGE-L),
`val_examples.json` (generated vs reference captions) and `summary.json`.

## References

- Xu et al. *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention.* ICML 2015.
- Bahdanau, Cho, Bengio. *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR 2015.
- Vinyals et al. *Show and Tell: A Neural Image Caption Generator.* CVPR 2015.
- Papineni et al. *BLEU.* ACL 2002. Lin. *ROUGE.* 2004.
