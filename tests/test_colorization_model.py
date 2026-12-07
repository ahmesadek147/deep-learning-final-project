"""Colorization U-Net and training-loop tests (CPU, tiny synthetic data, no downloads)."""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset, Features, Image as HFImage, Value
from PIL import Image

from src.data.colorization import ColorizationDataset
from src.models.colorization import build_colorization_model
from src.training.train_colorization import (apply_schedule, build_optimizer, colorize_image, load_config,
                                             load_colorization_model, train_colorization)


@pytest.mark.parametrize("encoder_name", ["p5_efficientnet_b0", "p4_residual"])
def test_output_shape_and_range(encoder_name):
    model = build_colorization_model(encoder_name).eval()
    with torch.no_grad():
        ab = model(torch.randn(2, 3, 224, 224))
    assert ab.shape == (2, 2, 224, 224)
    assert ab.min() >= -1 and ab.max() <= 1


def test_non_square_and_small_inputs_keep_their_size():
    model = build_colorization_model().eval()
    with torch.no_grad():
        assert model(torch.randn(1, 3, 96, 160)).shape == (1, 2, 96, 160)


def test_frozen_encoder_does_not_change_while_decoder_learns():
    torch.manual_seed(0)
    model = build_colorization_model(freeze_encoder=True)
    optimizer = build_optimizer(model, {"learning_rate": 1e-3, "weight_decay": 1e-4})
    encoder_before = [p.clone() for p in model.encoder.parameters()]
    decoder_before = [p.clone() for p in model.decoder_parameters()]
    model.train()
    x, target = torch.randn(2, 3, 64, 64), torch.rand(2, 2, 64, 64) * 2 - 1
    F.l1_loss(model(x), target).backward()
    optimizer.step()
    assert all(torch.equal(a, b) for a, b in zip(encoder_before, model.encoder.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(decoder_before, model.decoder_parameters()))


def test_unfreeze_schedule_sets_encoder_learning_rate():
    model = build_colorization_model()
    training = {"learning_rate": 1e-3, "weight_decay": 0.0, "epochs": 10, "warmup_epochs": 0,
                "unfreeze_epoch": 3, "encoder_lr_factor": 0.1}
    optimizer = build_optimizer(model, training)
    assert apply_schedule(model, optimizer, 1, training) is False  # epoch 2 (0-based 1)
    assert optimizer.param_groups[1]["lr"] == 0.0 and model.encoder.frozen
    assert apply_schedule(model, optimizer, 2, training) is True   # epoch 3
    assert not model.encoder.frozen
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.1 * optimizer.param_groups[0]["lr"])


def test_model_can_overfit_one_batch():
    torch.manual_seed(0)
    model = build_colorization_model("p4_residual", encoder_model_config={"depth": 3, "width": 8,
                                                                         "max_channels": 32})
    optimizer = torch.optim.Adam(model.decoder_parameters(), lr=3e-3)
    x, target = torch.randn(2, 3, 32, 32), torch.rand(2, 2, 32, 32) * 0.6 - 0.3
    model.train()
    first = F.l1_loss(model(x), target).item()
    for _ in range(60):
        optimizer.zero_grad()
        loss = F.l1_loss(model(x), target)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.5 * first


# --------------------------------------------------------------------------
# End-to-end smoke run: train 2 epochs, unfreeze, resume, colorize
# --------------------------------------------------------------------------
def _tiny_datasets(n=6, size=40):
    rng = np.random.default_rng(0)
    images = [Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8)) for _ in range(n)]
    features = Features({"image": HFImage(), "label": Value("int64")})
    hf = Dataset.from_dict({"image": images, "label": [0] * n}, features=features)
    manifest = {"total_samples": n, "samples": [{"index": i, "split": "validation" if i < 2 else "train"}
                                                for i in range(n)]}
    make = lambda split: ColorizationDataset(split, image_size=32, hf_dataset=hf, manifest=manifest)
    return make("train"), make("val")


def _smoke_config(tmp_path, **training):
    return load_config(None, {
        "device": "cpu",
        "data": {"image_size": 32, "batch_size": 2, "num_workers": 0},
        "encoder": {"name": "p4_residual", "checkpoint": None,
                    "model_config": {"depth": 3, "width": 8, "max_channels": 32}},
        "model": {"decoder_channels": [32, 16], "head_channels": 8},
        "training": {"epochs": 2, "mixed_precision": False, "warmup_epochs": 0, "unfreeze_epoch": 2,
                     **training},
        "checkpoint": {"dir": str(tmp_path), "run_name": "smoke"},
        "mlflow": {"enabled": True, "experiment_name": "test_colorization",
                   "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"},
    })


def test_training_smoke_run_resume_and_colorize(tmp_path):
    train_ds, val_ds = _tiny_datasets()
    config = _smoke_config(tmp_path)
    summary = train_colorization(config, train_dataset=train_ds, val_dataset=val_ds)
    run_dir = tmp_path / "smoke"
    for name in ("best_model.pth", "last.pth", "history.csv", "curves.png", "summary.json"):
        assert (run_dir / name).is_file(), name
    last = torch.load(run_dir / "last.pth", weights_only=False)
    assert [row["encoder_trainable"] for row in last["history"]] == [0, 1]
    assert summary["epochs_run"] == 2 and summary["mlflow_run_id"]

    # Resume to epoch 3: continues the same history and MLflow run.
    config["training"]["epochs"] = 3
    resumed = train_colorization(config, resume=True, train_dataset=train_ds, val_dataset=val_ds)
    assert resumed["epochs_run"] == 3 and resumed["mlflow_run_id"] == summary["mlflow_run_id"]
    assert json.loads((run_dir / "summary.json").read_text())["epochs_run"] == 3

    # Inference from best_model.pth alone, at the photo's own resolution.
    model = load_colorization_model(run_dir / "best_model.pth")
    photo = tmp_path / "bird.png"
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (50, 70, 3), dtype=np.uint8)).save(photo)
    out = colorize_image(photo, run_dir / "best_model.pth", tmp_path / "out.png", device="cpu", model=model)
    assert out.shape == (50, 70, 3) and (tmp_path / "out.png").is_file()


def test_config_files_load():
    for path in ("configs/colorization.yaml", "configs/colorization_finetune.yaml"):
        config = load_config(path)
        assert config["encoder"]["name"] == "p5_efficientnet_b0"
        assert config["data"]["image_size"] == 224
    assert load_config("configs/colorization_finetune.yaml")["training"]["unfreeze_epoch"] == 6
    assert load_config("configs/colorization.yaml")["training"]["unfreeze_epoch"] is None
