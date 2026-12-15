# Captioning on CUB test (corpus BLEU, ROUGE-L, CIDEr-D)

| Method | Kind | bleu1 ↑ | bleu2 ↑ | bleu3 ↑ | bleu4 ↑ | rouge_l ↑ | cider ↑ |
|---|---|---|---|---|---|---|---|
| model_beam3 | ours (LSTM + attention, p5_efficientnet_b0 encoder, frozen) | 0.9154 | 0.8329 | 0.7488 | 0.6677 | 0.7447 | 0.7123 |
| nearest_neighbour_k10 | baseline: Devlin et al. 2015, k chosen on val | 0.9205 | 0.8367 | 0.7494 | 0.6654 | 0.7411 | 0.7771 |
| prior_caption | baseline: one typical training caption for every image | 0.8987 | 0.7972 | 0.7000 | 0.6056 | 0.7134 | 0.3293 |
| blip_zero_shot | open source: BLIP base, zero-shot (no CUB training) | 0.4322 | 0.2546 | 0.1489 | 0.0747 | 0.3298 | 0.0338 |
