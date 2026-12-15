"""Milestone 2 final evaluation: protocol, colorization, captioning and open-source benchmarks.

Everything runs offline on CPU with tiny synthetic CUB-like data and stand-in
models, so the pipeline is checked end to end without the real dataset.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from src import cli
from src.data.colorization import ColorizationDataset
from src.final_evaluation_protocol import (
    TestSetAlreadyUsed,
    claim_test_run,
    paired_bootstrap,
    write_results_table,
)
from tests.test_caption_model import _synthetic_cub, caption_setup  # noqa: F401  (pytest fixture)
from tests.test_cli_m2 import _save_tiny_colorization_checkpoint
from tests.test_colorization_data import _fake_cub, _fake_manifest


# --------------------------------------------------------------------------
# Protocol: the test set is used once, comparisons are paired
# --------------------------------------------------------------------------
def test_second_test_run_is_refused_unless_forced(tmp_path):
    out = claim_test_run(tmp_path / "eval")
    (out / "metrics.json").write_text("{}")
    with pytest.raises(TestSetAlreadyUsed):
        claim_test_run(out)
    assert claim_test_run(out, force=True) == out


def test_paired_bootstrap_sign_interval_and_error_metrics():
    better = paired_bootstrap([3.0, 4.0, 5.0, 6.0], [1.0, 2.0, 3.0, 4.0])
    assert better["mean_difference"] == pytest.approx(2.0)
    assert better["ci95"][0] <= 2.0 <= better["ci95"][1] and better["a_better_fraction"] == 1.0
    lower_error = paired_bootstrap([0.1, 0.2], [0.3, 0.4], higher_is_better=False)
    assert lower_error["a_better_fraction"] == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 2.0])


def test_results_table_merges_every_result_file(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps({"methods": {"model": {"kind": "ours", "psnr": 24.0}}}))
    (tmp_path / "open_source_x.json").write_text(json.dumps({"methods": {"x": {"kind": "other", "psnr": 22.5}}}))
    table = write_results_table(tmp_path, ["psnr"], "t", {"psnr": True}).read_text()
    assert "| model | ours | 24.0000 |" in table and "| x | other | 22.5000 |" in table


# --------------------------------------------------------------------------
# Colorization
# --------------------------------------------------------------------------
@pytest.fixture
def colorization_setup(tmp_path):
    ckpt = _save_tiny_colorization_checkpoint(tmp_path)
    train = ColorizationDataset("train", image_size=32, hf_dataset=_fake_cub(), manifest=_fake_manifest(),
                                augment=False)
    test = ColorizationDataset("test", image_size=32, hf_dataset=_fake_cub(6, gray_rows=(2,)), augment=False)
    return ckpt, train, test, tmp_path


def test_colorization_evaluation_writes_metrics_baselines_and_figures(colorization_setup):
    from src.evaluate_colorization import evaluate_colorization, grayscale_colorizer

    ckpt, train, test, tmp_path = colorization_setup
    out = tmp_path / "colorization"
    result = evaluate_colorization({"data": {"image_size": 32, "batch_size": 4}}, ckpt, out, device="cpu",
                                   n_examples=2, test_dataset=test, train_dataset=train)
    assert set(result["methods"]) == {"model", "grayscale", "average_colour"}
    assert result["n_images"] == 5 and result["skipped_grayscale_images"] == [2]
    assert len(result["checkpoint"]["sha256"]) == 64
    assert set(result["paired_comparisons"]) == {"model_minus_grayscale", "model_minus_average_colour"}
    for name in ("metrics.json", "per_image.csv", "results_table.md", "best_psnr.png", "worst_psnr.png",
                 "psnr_gain_over_grayscale.png"):
        assert (out / name).is_file(), name
    # The grayscale baseline is exactly "no colour".
    L = torch.full((2, 1, 4, 4), 50.0)
    assert torch.count_nonzero(grayscale_colorizer(None, L)) == 0
    # The test set is used once.
    with pytest.raises(TestSetAlreadyUsed):
        evaluate_colorization({"data": {"image_size": 32}}, ckpt, out, device="cpu", test_dataset=test,
                              train_dataset=train)


def test_average_colour_uses_training_images_only(colorization_setup):
    from src.evaluate_colorization import mean_ab_of

    _, train, _, _ = colorization_setup
    ab = torch.stack([train[i][1] for i in range(len(train))])
    assert torch.allclose(mean_ab_of(train, batch_size=3), ab.mean(dim=(0, 2, 3)), atol=1e-6)


def test_colorization_val_smoke_does_not_claim_the_test_folder(colorization_setup):
    from src.evaluate_colorization import evaluate_colorization

    ckpt, train, _, tmp_path = colorization_setup
    val = ColorizationDataset("val", image_size=32, hf_dataset=_fake_cub(), manifest=_fake_manifest(),
                              augment=False)
    evaluate_colorization({"data": {"image_size": 32}}, ckpt, tmp_path / "c", device="cpu", n_examples=1,
                          split="val", test_dataset=val, train_dataset=train)
    assert (tmp_path / "c_val_smoke" / "metrics.json").is_file()
    assert not (tmp_path / "c").exists()


class _ZhangStandIn(torch.nn.Module):
    """Same contract as Zhang et al.'s ECCV16: raw L at 256x256 -> a, b in Lab units."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 2, 3, padding=1)

    def forward(self, L):
        assert L.shape[-2:] == (256, 256) and L.max() > 1.0  # raw L in [0, 100], not normalised
        return 40.0 * torch.tanh(self.conv((L - 50.0) / 100.0))


def test_zhang_benchmark_is_scored_like_our_model_and_paired_with_it(colorization_setup):
    from src.benchmarks.zhang_colorization import run_zhang_benchmark
    from src.evaluate_colorization import evaluate_colorization

    ckpt, train, test, tmp_path = colorization_setup
    out = tmp_path / "colorization"
    evaluate_colorization({"data": {"image_size": 32}}, ckpt, out, device="cpu", n_examples=1, test_dataset=test,
                          train_dataset=train)
    result = run_zhang_benchmark({"data": {"batch_size": 4}}, out, model=_ZhangStandIn(), test_dataset=test,
                                 device="cpu")
    assert set(result["methods"]) == {"zhang_eccv16"}
    assert result["paired_comparisons"]["model_minus_zhang_eccv16"]["psnr"]["n_images"] == len(test)
    table = (out / "results_table.md").read_text()
    assert "| model |" in table and "| zhang_eccv16 |" in table


def test_zhang_loader_explains_how_to_get_the_code(tmp_path):
    from src.benchmarks.zhang_colorization import load_zhang_model

    with pytest.raises(ImportError, match="git clone"):
        load_zhang_model("eccv16", repo_dir=tmp_path)


# --------------------------------------------------------------------------
# Captioning
# --------------------------------------------------------------------------
def _trained_caption_run(caption_setup):
    from src.training.train_caption import cache_features, train_caption

    config, hf, tmp_path = caption_setup
    config["training"]["epochs"] = 2
    train_caption(config, hf_datasets=hf)
    cache_features(config, ("test",), hf_datasets=hf)  # the --cache-only step
    return config, hf, tmp_path, tmp_path / "runs" / "smoke" / "best_model.pth"


def test_caption_evaluation_end_to_end(caption_setup):
    from src.evaluate_caption import evaluate_caption

    config, hf, tmp_path, ckpt = _trained_caption_run(caption_setup)
    out = tmp_path / "caption_eval"
    result = evaluate_caption(config, ckpt, out, device="cpu", beam_size=2, nn_k_values=(1, 2), n_examples=2,
                              hf_dataset=hf["test"])
    names = set(result["methods"])
    assert "model_beam2" in names and "prior_caption" in names
    assert any(name.startswith("nearest_neighbour_k") for name in names)
    assert set(result["nearest_neighbour_k_selection_on_validation_bleu4"]) == {"1", "2"}
    assert all("matches" in note for note in result["encoder_check"])
    assert result["raw_reference_check"] is not None
    assert 0.0 <= result["methods"]["model_beam2"]["bleu4"] <= 1.0
    for name in ("metrics.json", "captions.csv", "results_table.md", "caption_examples_good.png",
                 "caption_examples_bad.png", "attention_example.png"):
        assert (out / name).is_file(), name
    with pytest.raises(TestSetAlreadyUsed):
        evaluate_caption(config, ckpt, out, device="cpu", hf_dataset=hf["test"])


def test_caption_evaluation_refuses_features_from_another_encoder(caption_setup):
    from src.evaluate_caption import evaluate_caption

    config, hf, tmp_path, ckpt = _trained_caption_run(caption_setup)
    test_file = tmp_path / "features" / "test.pt"
    payload = torch.load(test_file, weights_only=False)
    payload["encoder_fingerprint"] += 1.0
    torch.save(payload, test_file)
    with pytest.raises(ValueError, match="different encoder"):
        evaluate_caption(config, ckpt, tmp_path / "e", device="cpu", hf_dataset=hf["test"])


def test_caption_evaluation_needs_cached_test_features(caption_setup):
    from src.evaluate_caption import evaluate_caption
    from src.training.train_caption import train_caption

    config, hf, tmp_path = caption_setup
    config["training"]["epochs"] = 1
    train_caption(config, hf_datasets=hf)
    with pytest.raises(FileNotFoundError, match="--cache-only"):
        evaluate_caption(config, tmp_path / "runs" / "smoke" / "best_model.pth", tmp_path / "e", device="cpu")


def test_nearest_neighbour_returns_the_consensus_caption_of_the_closest_image():
    from src.evaluate_caption import CaptionConsensus, NearestNeighbourCaptioner

    captions = [["a red bird with a black crown", "a red bird with a black crown and wings", "a tiny bird"],
                ["a blue bird with white wings", "this blue bird has white wings", "blue bird white wings"]]
    features = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=1)
    captioner = NearestNeighbourCaptioner(features, captions, CaptionConsensus(sum(captions, [])))
    query = torch.nn.functional.normalize(torch.tensor([[0.9, 0.1], [0.2, 0.8]]), dim=1)
    first, second = captioner.caption(query, k=1)
    assert first in captions[0][:2] and second in captions[1]
    assert captioner.neighbours(query, k=1).ravel().tolist() == [0, 1]


def test_diversity_counts_copies_from_training():
    from src.evaluate_caption import diversity

    stats = diversity(["a red bird", "a red bird", "a new bird"], [["a red bird"]])
    assert stats["distinct_caption_fraction"] == pytest.approx(2 / 3)
    assert stats["copied_from_training_fraction"] == pytest.approx(2 / 3)
    assert stats["most_common_caption"] == "a red bird"


def test_blip_benchmark_uses_the_same_references_and_metrics(caption_setup):
    from src.benchmarks.blip_caption import run_blip_benchmark

    config, hf, tmp_path = caption_setup
    calls = []

    def fake_blip(images):
        calls.append(len(images))
        return ["a bird sitting on a branch"] * len(images)

    result = run_blip_benchmark(config, tmp_path / "caption", captioner=fake_blip, hf_dataset=hf["test"],
                                batch_size=3)
    assert sum(calls) == result["n_images"] == 4
    assert {"bleu4", "rouge_l"} <= set(result["methods"]["blip_zero_shot"])
    assert (tmp_path / "caption" / "results_table.md").is_file()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def test_cli_evaluate_dispatches_with_task_folders_beam_size_and_force(monkeypatch, tmp_path):
    import src.evaluate_caption as caption_module
    import src.evaluate_colorization as colorization_module

    seen = {}

    def fake(name):
        def run(config, **kwargs):
            seen[name] = kwargs
            return {"output_dir": str(kwargs["output_dir"])}
        return run

    monkeypatch.setattr(colorization_module, "evaluate_colorization", fake("colorization"))
    monkeypatch.setattr(caption_module, "evaluate_caption", fake("caption"))
    ckpt = tmp_path / "best_model.pth"
    ckpt.write_bytes(b"x")
    cli.main(["evaluate", "--task", "colorization", "--checkpoint", str(ckpt), "--device", "cpu"])
    cli.main(["evaluate", "--task", "caption", "--checkpoint", str(ckpt), "--beam-size", "3", "--force",
              "--eval-split", "val", "--max-eval-samples", "8"])
    assert str(seen["colorization"]["output_dir"]).replace("\\", "/") == "outputs/evaluation/colorization"
    assert seen["colorization"]["split"] == "test" and seen["colorization"]["force"] is False
    assert str(seen["caption"]["output_dir"]).replace("\\", "/") == "outputs/evaluation/caption"
    assert seen["caption"]["beam_size"] == 3 and seen["caption"]["force"] is True
    assert seen["caption"]["split"] == "val" and seen["caption"]["max_samples"] == 8


def test_cli_evaluate_rejects_a_missing_checkpoint(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["evaluate", "--task", "caption", "--checkpoint", str(tmp_path / "none.pth")])


def test_per_image_scores_rank_a_perfect_caption_first():
    from src.evaluate_caption import per_image_scores

    refs = [["a red bird with a black crown"], ["a red bird with a black crown"]]
    scores = per_image_scores(["a red bird with a black crown", "green wings"], refs)
    assert scores["sentence_bleu4"][0] > 0.99 > scores["sentence_bleu4"][1]
    assert np.argmax(scores["rouge_l"]) == 0


def test_encoder_fingerprint_is_recomputed_when_the_checkpoint_lacks_it(caption_setup):
    from src.evaluate_caption import training_encoder_fingerprint
    from src.models.encoder_adapter import build_encoder
    from src.training.train_caption import encoder_fingerprint

    config, _, tmp_path = caption_setup
    meta = {"encoder_name": "p4_residual", "encoder_checkpoint": str(tmp_path / "encoder.pth")}
    expected = encoder_fingerprint(build_encoder("p4_residual", tmp_path / "encoder.pth", freeze=True))
    assert training_encoder_fingerprint(meta) == pytest.approx(expected)
    assert training_encoder_fingerprint({"encoder_checkpoint": str(tmp_path / "missing.pth")}) is None
