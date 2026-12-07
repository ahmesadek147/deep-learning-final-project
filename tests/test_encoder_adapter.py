"""Encoder adapter tests (CPU, random weights, no downloads)."""
import pytest
import torch

from src.models.encoder_adapter import EFFICIENTNET_CHANNELS, build_encoder
from src.models.p4_variants import P4ScratchCNN
from src.models.transfer_learning import build_transfer_model


def test_efficientnet_feature_pyramid_matches_the_plan():
    encoder = build_encoder("p5_efficientnet_b0").eval()
    with torch.no_grad():
        features = encoder(torch.randn(2, 3, 224, 224))
    assert encoder.channels == list(EFFICIENTNET_CHANNELS) == [16, 24, 40, 112, 1280]
    assert [tuple(f.shape[1:]) for f in features] == [(16, 112, 112), (24, 56, 56), (40, 28, 28),
                                                      (112, 14, 14), (1280, 7, 7)]
    assert [224 // f.shape[-1] for f in features] == encoder.reductions


def test_p4_residual_feature_pyramid():
    encoder = build_encoder("p4_residual").eval()
    with torch.no_grad():
        features = encoder(torch.randn(1, 3, 224, 224))
    assert encoder.channels == [32, 64, 128, 256, 384]
    assert [f.shape[-1] for f in features] == [224, 112, 56, 28, 14]
    assert [f.shape[1] for f in features] == encoder.channels


def test_loads_milestone1_efficientnet_checkpoint_without_the_head(tmp_path):
    classifier = build_transfer_model("efficientnet_b0", pretrained=False, freeze_backbone=False)
    path = tmp_path / "best_model.pth"
    torch.save({"model_state_dict": classifier.state_dict(),
                "metadata": {"model_config": {"name": "efficientnet_b0", "num_classes": 200}}}, path)
    encoder = build_encoder("p5_efficientnet_b0", path)
    assert torch.equal(encoder.stages[0][0].weight, classifier.features[0][0].weight)
    assert torch.equal(encoder.stages[8][0].weight, classifier.features[8][0].weight)
    assert not any("classifier" in name for name, _ in encoder.named_parameters())


def test_loads_p4_checkpoint_and_uses_its_saved_architecture(tmp_path):
    config = {"name": "residual_cnn", "num_classes": 200, "pretrained": False, "depth": 4, "width": 16,
              "max_channels": 64, "dropout": 0.3}
    cnn = P4ScratchCNN("residual", depth=4, width=16, max_channels=64)
    path = tmp_path / "p4.pth"
    torch.save({"model_state_dict": cnn.state_dict(), "metadata": {"model_config": config}}, path)
    encoder = build_encoder("p4_residual", path)
    assert encoder.channels == [16, 32, 64, 64]
    assert torch.equal(encoder.stages[0].conv1[0].weight, cnn.features[0].conv1[0].weight)


def test_wrong_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "resnet.pth"
    resnet = build_transfer_model("resnet18", pretrained=False)
    torch.save({"model_state_dict": resnet.state_dict(), "metadata": {"model_config": {"name": "resnet18"}}}, path)
    with pytest.raises(ValueError):
        build_encoder("p5_efficientnet_b0", path)
    with pytest.raises(FileNotFoundError):
        build_encoder("p5_efficientnet_b0", tmp_path / "missing.pth")
    with pytest.raises(ValueError):
        build_encoder("vgg16")


def test_frozen_encoder_has_no_gradients_and_keeps_batchnorm_fixed():
    encoder = build_encoder("p5_efficientnet_b0", freeze=True)
    encoder.train()  # a parent model calling .train() must not unfreeze BatchNorm
    assert not encoder.training
    assert not any(p.requires_grad for p in encoder.parameters())
    bn = next(m for m in encoder.modules() if isinstance(m, torch.nn.BatchNorm2d))
    before = bn.running_mean.clone()
    encoder(torch.randn(2, 3, 64, 64) * 5)
    assert torch.equal(bn.running_mean, before)

    encoder.freeze(False).train()
    assert encoder.training and all(p.requires_grad for p in encoder.parameters())
