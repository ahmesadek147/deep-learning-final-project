"""Milestone 2 metric tests: hand-checked cases plus agreement with reference libraries."""
import math

import numpy as np
import pytest
import torch

from src.metrics_caption import bleu, caption_metrics, rouge_l, tokenize_caption
from src.metrics_colorization import MAX_PSNR, colorization_metrics, mae, psnr, ssim


def _images(batch=4, size=32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    target = torch.rand(batch, 3, size, size, generator=generator)
    noise = 0.05 * torch.randn(batch, 3, size, size, generator=generator)
    return (target + noise).clamp(0, 1), target


# --------------------------------------------------------------------------
# Colorization
# --------------------------------------------------------------------------
def test_identical_images_give_zero_mae_and_infinite_psnr():
    _, target = _images()
    assert mae(target, target) == 0.0
    assert psnr(target, target, cap=None) == math.inf
    assert psnr(target, target) == MAX_PSNR
    assert ssim(target, target) == pytest.approx(1.0, abs=1e-5)


def test_known_values():
    target = torch.zeros(1, 3, 8, 8)
    pred = torch.full((1, 3, 8, 8), 0.1)
    assert mae(pred, target) == pytest.approx(0.1)
    assert psnr(pred, target) == pytest.approx(20.0, abs=1e-4)  # 10*log10(1/0.01)


def test_psnr_mae_ssim_match_skimage_per_image():
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    pred, target = _images(batch=3, size=48)
    ours_psnr = psnr(pred, target, reduction="none")
    ours_ssim = ssim(pred, target, reduction="none")
    for i in range(3):
        p = pred[i].permute(1, 2, 0).double().numpy()
        t = target[i].permute(1, 2, 0).double().numpy()
        assert float(ours_psnr[i]) == pytest.approx(peak_signal_noise_ratio(t, p, data_range=1.0), abs=1e-3)
        reference_ssim = structural_similarity(t, p, data_range=1.0, channel_axis=2,
                                               gaussian_weights=True, sigma=1.5,
                                               use_sample_covariance=False)
        assert float(ours_ssim[i]) == pytest.approx(reference_ssim, abs=1e-3)
    assert mae(pred, target) == pytest.approx(float(np.abs(pred.numpy() - target.numpy()).mean()), abs=1e-6)


def test_better_prediction_scores_better():
    _, target = _images()
    close = (target + 0.02).clamp(0, 1)
    far = (target + 0.2).clamp(0, 1)
    assert psnr(close, target) > psnr(far, target)
    assert mae(close, target) < mae(far, target)
    assert ssim(close, target) > ssim(far, target)


def test_single_image_numpy_and_reduction_none():
    pred, target = _images(batch=2)
    assert psnr(pred[0].numpy(), target[0].numpy()) == pytest.approx(float(psnr(pred, target, reduction="none")[0]))
    assert mae(pred, target, reduction="none").shape == (2,)


def test_rejects_bad_inputs():
    pred, target = _images()
    with pytest.raises(ValueError):
        mae(pred, target[:2])
    with pytest.raises(ValueError):
        psnr(pred * 255, target)  # 0-255 images must be rescaled first


def test_colorization_metrics_dict_is_finite():
    _, target = _images()
    scores = colorization_metrics(target, target)
    assert set(scores) == {"psnr", "mae", "ssim"}
    assert all(math.isfinite(v) for v in scores.values())


# --------------------------------------------------------------------------
# Captioning
# --------------------------------------------------------------------------
REFS = [
    "this bird is brown with a lighter brown crest.",
    "aquatic large bird with long hooked bill, white face, and brown body.",
    "bird has brown body feathers, brown breast feathers, and brown beak",
]


def test_caption_identical_to_a_reference_scores_one():
    hyp = "aquatic large bird with long hooked bill, white face, and brown body."
    scores = bleu([hyp], [REFS])
    assert all(value == pytest.approx(1.0) for value in scores.values())
    assert rouge_l([hyp], [REFS]) == pytest.approx(1.0)


def test_tokenization_ignores_case_and_punctuation():
    assert tokenize_caption("This bird, is BROWN!") == ["this", "bird", "is", "brown"]
    assert bleu(["THIS BIRD IS BROWN WITH A LIGHTER BROWN CREST"], [REFS])["bleu4"] == pytest.approx(1.0)


def test_bleu_matches_nltk_with_all_references():
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    hyps = ["a brown bird with a white face", "small yellow bird with black wings"]
    refs = [REFS, ["this is a yellow bird with black wings", "small bird with a yellow belly and black wings"]]
    ours = bleu(hyps, refs)
    ref_tokens = [[r.lower().replace(",", " ").replace(".", " ").split() for r in image] for image in refs]
    hyp_tokens = [h.split() for h in hyps]
    for n, weights in enumerate([(1, 0, 0, 0), (0.5, 0.5, 0, 0), (1 / 3, 1 / 3, 1 / 3, 0), (0.25,) * 4], 1):
        expected = corpus_bleu(ref_tokens, hyp_tokens, weights=weights,
                               smoothing_function=SmoothingFunction().method1)
        assert ours[f"bleu{n}"] == pytest.approx(expected)
    assert ours["bleu1"] >= ours["bleu2"] >= ours["bleu3"] >= ours["bleu4"]


def test_bleu1_hand_computed():
    # hyp "brown bird" vs ref "the brown bird is small": 2/2 unigrams match,
    # brevity penalty exp(1 - 5/2).
    scores = bleu(["brown bird"], [["the brown bird is small"]])
    assert scores["bleu1"] == pytest.approx(math.exp(1 - 5 / 2))


def test_rouge_l_takes_best_reference_and_matches_rouge_score():
    from rouge_score import rouge_scorer

    hyp = "a brown bird with a white face"
    scorer = rouge_scorer.RougeScorer(["rougeL"])
    expected = max(scorer.score(r.lower().replace(",", "").replace(".", ""), hyp)["rougeL"].fmeasure for r in REFS)
    assert rouge_l([hyp], [REFS]) == pytest.approx(expected)
    per_image = rouge_l([hyp, REFS[0]], [REFS, REFS], reduction="none")
    assert per_image[1] == pytest.approx(1.0)


def test_unrelated_caption_scores_low():
    scores = caption_metrics(["red car parked outside"], [REFS])
    assert scores["bleu4"] < 0.05 and scores["rouge_l"] == pytest.approx(0.0)


def test_caption_input_validation():
    with pytest.raises(ValueError):
        bleu(["a bird"], [])
    with pytest.raises(ValueError):
        bleu(["a bird"], ["a bird"])  # refs must be a list per image


def test_cider_rewards_image_specific_words_over_the_shared_template():
    from src.metrics_caption import cider

    refs = [["this bird has a red crown and black wings", "a bird with a red crown"],
            ["this bird has a yellow belly and grey wings", "a bird with a yellow belly"],
            ["this bird has a blue back and white belly", "a small bird with a blue back"]]
    specific = ["this bird has a red crown", "this bird has a yellow belly", "this bird has a blue back"]
    template = ["this bird has a"] * 3
    assert cider(specific, refs) > cider(template, refs)
    assert len(cider(specific, refs, reduction="none")) == 3
