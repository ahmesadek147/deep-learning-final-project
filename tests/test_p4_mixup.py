"""CPU-only checks for the Mixup/CutMix P4 recipe (no dataset download)."""
import math

import numpy as np
import pytest
import torch

from src.training.p4_mixup import mix_batch, mix_settings, warmup_cosine

SETTINGS = mix_settings({"mix": {"mixup_alpha": 0.8, "cutmix_alpha": 1.0, "prob": 1.0,
                                 "switch_prob": 0.5, "label_smoothing": 0.1}})


def test_prob_zero_returns_batch_unchanged():
    x, y = torch.randn(4, 3, 16, 16), torch.tensor([0, 1, 2, 3])
    out, ya, yb, lam, kind = mix_batch(x, y, {**SETTINGS, "prob": 0.0})
    assert kind == "none" and lam == 1.0 and out is x and torch.equal(ya, yb)


@pytest.mark.parametrize("switch", [0.0, 1.0])
def test_mix_kinds_keep_shape_and_valid_lambda(switch):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x, y = torch.randn(8, 3, 32, 32), torch.arange(8)
    out, ya, yb, lam, kind = mix_batch(x, y, {**SETTINGS, "switch_prob": switch}, rng)
    assert kind == ("cutmix" if switch == 1.0 else "mixup")
    assert out.shape == x.shape and 0.0 <= lam <= 1.0
    assert torch.equal(ya, y) and sorted(yb.tolist()) == y.tolist()


def test_cutmix_lambda_matches_pasted_area():
    torch.manual_seed(1)
    x = torch.zeros(4, 1, 20, 20)
    x[1:] = 1.0  # every image differs from at least one other
    out, ya, yb, lam, kind = mix_batch(x, torch.arange(4), {**SETTINGS, "switch_prob": 1.0},
                                       np.random.default_rng(3))
    changed = (out != x).float().mean().item()
    assert kind == "cutmix" and changed <= (1 - lam) + 1e-6


def test_warmup_then_cosine():
    f = warmup_cosine(total_epochs=20, warmup_epochs=5, min_lr_ratio=0.01)
    assert math.isclose(f(0), 0.2) and math.isclose(f(4), 1.0)
    assert math.isclose(f(5), 1.0)
    assert all(f(i) >= f(i + 1) for i in range(5, 19))
    assert f(19) >= 0.01 and f(10_000) == pytest.approx(0.01)
