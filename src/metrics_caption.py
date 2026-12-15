"""Captioning metrics for Milestone 2 (Task 2.2).

``hyps`` is one generated caption per image; ``refs`` is the list of human
captions for the same image (10 per image in CUB). Strings are normalised with
the Milestone 1 ``clean_caption`` (lowercase, punctuation removed) and split
on spaces, so a hypothesis and its references are always tokenised the same
way. Already-tokenised lists of words are accepted too.

- ``bleu``    : corpus BLEU-1 ... BLEU-4 (nltk), all references per image, smoothing method 1.
- ``rouge_l`` : ROUGE-L F1 (rouge-score); per image the best-matching
                reference counts, then the mean over images.
- ``cider``   : CIDEr-D (official MS-COCO implementation, ``pycocoevalcap``).
                Each n-gram is weighted by TF-IDF over the reference sets, so
                n-grams that almost every CUB caption contains ("this bird
                has") count little and image-specific ones ("red crown")
                count a lot. That makes it the metric least fooled by the CUB
                caption template. Range 0 to 10 (x10 scale, usually 0-3).

BLEU and ROUGE-L are in [0, 1]; papers often print them x100. See
docs/M2_METRICS.md for how to read them.
"""
from __future__ import annotations

from typing import Sequence, Union

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

from src.data.captions import clean_caption

__all__ = ["tokenize_caption", "bleu", "rouge_l", "cider", "caption_metrics"]

Caption = Union[str, Sequence[str]]
_BLEU_WEIGHTS = {
    1: (1.0, 0.0, 0.0, 0.0),
    2: (0.5, 0.5, 0.0, 0.0),
    3: (1 / 3, 1 / 3, 1 / 3, 0.0),
    4: (0.25, 0.25, 0.25, 0.25),
}


def tokenize_caption(caption: Caption) -> list[str]:
    """String -> cleaned word list. A list of words is cleaned word by word."""
    if isinstance(caption, str):
        return clean_caption(caption).split()
    return [word for token in caption for word in clean_caption(str(token)).split()]


def _check(hyps: Sequence[Caption], refs: Sequence[Sequence[Caption]]) -> None:
    if len(hyps) != len(refs):
        raise ValueError(f"{len(hyps)} hypotheses but {len(refs)} reference lists.")
    if not hyps:
        raise ValueError("No captions to score.")
    if isinstance(refs[0], str):
        raise ValueError("refs must be a list of reference lists, one list per image.")
    if any(len(r) == 0 for r in refs):
        raise ValueError("Every image needs at least one reference caption.")


def bleu(hyps: Sequence[Caption], refs: Sequence[Sequence[Caption]], max_n: int = 4,
         smoothing: bool = True) -> dict[str, float]:
    """Corpus BLEU-1..max_n with every reference of each image.

    Returns ``{"bleu1": ..., "bleu2": ..., "bleu3": ..., "bleu4": ...}``.
    Corpus BLEU sums n-gram matches over the whole test set before dividing,
    which is the standard for captioning (it is not the mean of per-sentence
    BLEU).
    """
    _check(hyps, refs)
    if max_n not in _BLEU_WEIGHTS:
        raise ValueError("max_n must be 1, 2, 3 or 4")
    hyp_tokens = [tokenize_caption(h) for h in hyps]
    ref_tokens = [[tokenize_caption(r) for r in image_refs] for image_refs in refs]
    smooth = SmoothingFunction().method1 if smoothing else None
    return {f"bleu{n}": float(corpus_bleu(ref_tokens, hyp_tokens, weights=_BLEU_WEIGHTS[n],
                                          smoothing_function=smooth))
            for n in range(1, max_n + 1)}


def rouge_l(hyps: Sequence[Caption], refs: Sequence[Sequence[Caption]], reduction: str = "mean",
            use_stemmer: bool = False):
    """ROUGE-L F1: per image the best of its references, then the mean over images."""
    from rouge_score import rouge_scorer

    _check(hyps, refs)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=use_stemmer)
    scores = []
    for hyp, image_refs in zip(hyps, refs):
        hyp_text = " ".join(tokenize_caption(hyp))
        ref_texts = [" ".join(tokenize_caption(r)) for r in image_refs]
        scores.append(scorer.score_multi(ref_texts, hyp_text)["rougeL"].fmeasure)
    if reduction == "none":
        return scores
    if reduction == "mean":
        return float(sum(scores) / len(scores))
    raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")


def cider(hyps: Sequence[Caption], refs: Sequence[Sequence[Caption]], reduction: str = "mean"):
    """CIDEr-D over the whole set (document frequencies come from these references).

    Uses our tokenisation (``tokenize_caption``) for hypotheses and references,
    so it is consistent with BLEU and ROUGE-L here; numbers differ slightly
    from papers that use the PTB tokenizer.
    """
    from pycocoevalcap.cider.cider import Cider

    _check(hyps, refs)
    gts = {i: [" ".join(tokenize_caption(r)) for r in image_refs] for i, image_refs in enumerate(refs)}
    res = {i: [" ".join(tokenize_caption(h))] for i, h in enumerate(hyps)}
    score, scores = Cider().compute_score(gts, res)
    if reduction == "none":
        return [float(s) for s in scores]
    if reduction == "mean":
        return float(score)
    raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")


def caption_metrics(hyps: Sequence[Caption], refs: Sequence[Sequence[Caption]]) -> dict[str, float]:
    """BLEU-1..4, ROUGE-L and CIDEr-D in one dict, ready for MLflow or metrics.json."""
    return {**bleu(hyps, refs), "rouge_l": rouge_l(hyps, refs), "cider": cider(hyps, refs)}
