# Captioning on CUB test (corpus BLEU, ROUGE-L, CIDEr-D)

| Method | Kind | bleu1 ↑ | bleu2 ↑ | bleu3 ↑ | bleu4 ↑ | rouge_l ↑ | cider ↑ |
|---|---|---|---|---|---|---|---|
| model_rerank | ours (LSTM + attention, p5_efficientnet_b0 encoder, frozen, self-critical CIDEr-D fine-tuning) + consensus reranking with the 20 nearest training images | 0.9168 | 0.8402 | 0.7620 | 0.6866 | 0.7559 | 0.8351 |
| nearest_neighbour_k10 | baseline: Devlin et al. 2015, k chosen on val | 0.9205 | 0.8367 | 0.7494 | 0.6654 | 0.7411 | 0.7771 |
| prior_caption | baseline: one typical training caption for every image | 0.8987 | 0.7972 | 0.7000 | 0.6056 | 0.7134 | 0.3293 |
