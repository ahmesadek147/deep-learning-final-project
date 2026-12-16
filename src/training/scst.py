"""Self-critical sequence training with a CIDEr-D reward (Milestone 2, Task 2.2, follow-up).

Cross-entropy training teaches the decoder to predict the next human word, but
the caption is judged as a whole by CIDEr-D. Self-critical sequence training
(Rennie et al., CVPR 2017) closes that gap with REINFORCE:

1. For each training image, sample ``n`` captions from the decoder
   (multinomial sampling, word by word), keeping the log-probability of each word.
2. Score every sampled caption with CIDEr-D against that image's training
   references (``src.metrics_caption.CiderD``, document frequencies from the
   training references).
3. Baseline: the mean reward of the image's other ``n - 1`` samples
   (Luo, 2020, "A Better Variant of Self-Critical Sequence Training"). A caption
   better than its siblings gets a positive advantage, a worse one a negative.
4. Loss = - advantage * sum of the caption's word log-probabilities, averaged
   over the sampled words. Minimising it makes better-than-average captions
   more likely and worse ones less likely.

Only training images and references are used. Validation CIDEr-D (greedy
decoding) picks the checkpoint, exactly like the cross-entropy stage.
"""
from __future__ import annotations

from typing import Sequence

import torch

from src.metrics_caption import CiderD


def sample_captions(decoder, features: torch.Tensor, start_id: int, end_id: int, max_length: int,
                    samples_per_image: int = 5, temperature: float = 1.0
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample ``samples_per_image`` captions per image, with gradients.

    features (B, C, H, W) -> tokens (B*n, T), log_probs (B*n, T), mask (B*n, T).
    Rows are grouped by image: rows i*n .. i*n+n-1 belong to image i. ``mask``
    is 1 for every sampled word up to and including <end>, 0 after it.
    """
    regions = decoder.flatten_regions(features).repeat_interleave(samples_per_image, dim=0)
    state = decoder.init_state(regions)
    rows = regions.shape[0]
    tokens = torch.full((rows,), start_id, dtype=torch.long, device=regions.device)
    alive = torch.ones(rows, dtype=torch.bool, device=regions.device)
    sequence, log_probs, masks = [], [], []
    for _ in range(max_length - 1):
        logits, state, _ = decoder.step(tokens, state)
        step_log_probs = torch.log_softmax(logits / temperature, dim=1)
        tokens = torch.multinomial(step_log_probs.detach().exp(), 1).squeeze(1)
        masks.append(alive)
        sequence.append(tokens)
        log_probs.append(step_log_probs.gather(1, tokens.unsqueeze(1)).squeeze(1))
        alive = alive & (tokens != end_id)
        if not alive.any():
            break
    return torch.stack(sequence, 1), torch.stack(log_probs, 1), torch.stack(masks, 1).float()


def leave_one_out_baseline(rewards: torch.Tensor, samples_per_image: int) -> torch.Tensor:
    """Mean reward of the image's other samples, for every sample (rewards grouped by image)."""
    if samples_per_image < 2:
        raise ValueError("The leave-one-out baseline needs at least 2 samples per image.")
    grouped = rewards.view(-1, samples_per_image)
    return ((grouped.sum(dim=1, keepdim=True) - grouped) / (samples_per_image - 1)).view(-1)


def self_critical_loss(log_probs: torch.Tensor, mask: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """REINFORCE with a baseline: - advantage x log p(word), averaged over the sampled words."""
    return -(advantages.unsqueeze(1) * log_probs * mask).sum() / mask.sum().clamp(min=1.0)


class CiderReward:
    """CIDEr-D reward of sampled token sequences against their training image's references."""

    def __init__(self, references: Sequence[Sequence[str]], vocab):
        self.scorer = CiderD(references)
        self.vocab = vocab

    def __call__(self, tokens: torch.Tensor, images: Sequence[int]) -> tuple[torch.Tensor, list[str]]:
        captions = [self.vocab.decode(row) for row in tokens.tolist()]
        rewards = self.scorer.scores(captions, [int(i) for i in images])
        return torch.tensor(rewards, dtype=torch.float32, device=tokens.device), captions
