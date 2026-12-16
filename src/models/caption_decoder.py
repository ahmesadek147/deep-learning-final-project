"""Caption decoder for Milestone 2 (Task 2.2): LSTM with additive attention.

"Show, Attend and Tell" style (Xu et al., 2015) on top of the frozen
EfficientNet-B0 encoder:

    features (B, 1280, 7, 7)  -> 49 regions of 1280 numbers each
    h0, c0 = tanh(Linear(mean of the 49 regions))
    for every word position t:
        alpha_t   = softmax(w . tanh(W_e regions + W_h h_{t-1}))   (Bahdanau attention, 49 weights)
        context_t = gate(h_{t-1}) * sum_i alpha_ti * region_i       (what the word should look at)
        h_t, c_t  = LSTMCell([embed(word_{t-1}), context_t], (h_{t-1}, c_{t-1}))
        logits_t  = Linear(dropout(h_t))                            (scores over the vocabulary)

Training uses teacher forcing: the input at step t is the true word t-1.
``use_attention=False`` replaces the attended context with the plain mean of
the regions, which is the "without attention" ablation from the plan.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class BahdanauAttention(nn.Module):
    """Additive attention: one weight per image region, summing to 1."""

    def __init__(self, encoder_dim: int, hidden_dim: int, attention_dim: int):
        super().__init__()
        self.encoder_proj = nn.Linear(encoder_dim, attention_dim)
        self.hidden_proj = nn.Linear(hidden_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1)

    def forward(self, regions: torch.Tensor, projected_regions: torch.Tensor,
                hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # regions (B, N, E), projected_regions (B, N, A), hidden (B, H)
        energy = self.score(torch.tanh(projected_regions + self.hidden_proj(hidden).unsqueeze(1))).squeeze(2)
        alpha = F.softmax(energy, dim=1)                        # (B, N)
        context = (regions * alpha.unsqueeze(2)).sum(dim=1)     # (B, E)
        return context, alpha


class CaptionDecoder(nn.Module):
    def __init__(self, vocab_size: int, encoder_dim: int = 1280, embed_dim: int = 256,
                 attention_dim: int = 256, hidden_dim: int = 512, dropout: float = 0.3,
                 use_attention: bool = True, pad_id: int = 0):
        super().__init__()
        self.vocab_size, self.encoder_dim, self.hidden_dim = vocab_size, encoder_dim, hidden_dim
        self.use_attention = use_attention
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.attention = BahdanauAttention(encoder_dim, hidden_dim, attention_dim)
        self.gate = nn.Linear(hidden_dim, encoder_dim)
        self.init_h = nn.Linear(encoder_dim, hidden_dim)
        self.init_c = nn.Linear(encoder_dim, hidden_dim)
        self.lstm = nn.LSTMCell(embed_dim + encoder_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocab_size)
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        nn.init.zeros_(self.output.bias)
        nn.init.uniform_(self.output.weight, -0.1, 0.1)

    # ------------------------------------------------------------------
    @staticmethod
    def flatten_regions(features: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) feature map or (B, N, C) regions -> (B, N, C) float regions."""
        if features.ndim == 4:
            features = features.flatten(2).transpose(1, 2)
        if features.ndim != 3:
            raise ValueError(f"Expected (B, C, H, W) or (B, N, C) features, got {tuple(features.shape)}")
        return features.float()

    def init_state(self, regions: torch.Tensor) -> dict:
        """Everything the decoder needs from the image, computed once per caption."""
        mean = regions.mean(dim=1)
        return {"regions": regions, "projected": self.attention.encoder_proj(regions), "mean": mean,
                "h": torch.tanh(self.init_h(mean)), "c": torch.tanh(self.init_c(mean))}

    def step(self, tokens: torch.Tensor, state: dict) -> tuple[torch.Tensor, dict, torch.Tensor]:
        """One word: previous tokens (B,) -> logits (B, V), new state, attention (B, N)."""
        h, c = state["h"], state["c"]
        if self.use_attention:
            context, alpha = self.attention(state["regions"], state["projected"], h)
        else:
            context = state["mean"]
            alpha = torch.full(state["regions"].shape[:2], 1.0 / state["regions"].shape[1],
                               device=h.device)
        context = torch.sigmoid(self.gate(h)) * context
        h, c = self.lstm(torch.cat([self.embedding(tokens), context], dim=1), (h, c))
        logits = self.output(self.dropout(h))
        return logits, {**state, "h": h, "c": c}, alpha

    def forward(self, features: torch.Tensor, captions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher forcing. captions (B, T) start with <start>.

        Returns logits (B, T-1, V) predicting captions[:, 1:], and attention (B, T-1, N).
        """
        state = self.init_state(self.flatten_regions(features))
        logits, alphas = [], []
        for t in range(captions.shape[1] - 1):
            step_logits, state, alpha = self.step(captions[:, t], state)
            logits.append(step_logits)
            alphas.append(alpha)
        return torch.stack(logits, dim=1), torch.stack(alphas, dim=1)


def caption_loss(logits: torch.Tensor, captions: torch.Tensor, alphas: torch.Tensor | None = None,
                 pad_id: int = 0, alpha_c: float = 1.0, label_smoothing: float = 0.0) -> torch.Tensor:
    """Cross-entropy on the next word, ignoring <pad>, plus the doubly stochastic
    attention penalty of Xu et al.: over a caption each region should get about
    one unit of attention in total, which spreads attention over the bird.

    ``label_smoothing`` (e.g. 0.1) moves that share of each target's
    probability onto the other words, so the decoder is less over-confident in
    the most frequent template words ("this bird has ...")."""
    targets = captions[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=pad_id,
                           label_smoothing=float(label_smoothing))
    if alphas is not None and alpha_c > 0:
        mask = (targets != pad_id).unsqueeze(2).float()
        loss = loss + alpha_c * ((1.0 - (alphas * mask).sum(dim=1)) ** 2).mean()
    return loss


def build_caption_decoder(vocab_size: int, model_config: dict | None = None, encoder_dim: int = 1280,
                          pad_id: int = 0) -> CaptionDecoder:
    cfg = dict(model_config or {})
    decoder_type = cfg.get("decoder_type", "lstm_attention")
    if decoder_type not in {"lstm_attention", "lstm"}:
        raise ValueError(f"Unsupported decoder_type {decoder_type!r}; use lstm_attention or lstm")
    return CaptionDecoder(vocab_size, encoder_dim=encoder_dim, embed_dim=int(cfg.get("embed_dim", 256)),
                          attention_dim=int(cfg.get("attention_dim", 256)),
                          hidden_dim=int(cfg.get("hidden_dim", 512)), dropout=float(cfg.get("dropout", 0.3)),
                          use_attention=decoder_type == "lstm_attention", pad_id=pad_id)
