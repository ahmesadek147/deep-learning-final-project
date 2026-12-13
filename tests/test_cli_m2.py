"""Milestone 2 unified CLI tests for colorization and captioning (CPU, offline)."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from src import cli
from src.models.colorization import build_colorization_model
from src.training.train_colorization import _metadata, load_config as load_colorization_config


def _save_tiny_colorization_checkpoint(tmp_path: Path) -> Path:
    cfg = load_colorization_config(
        None,
        {
            "device": "cpu",
            "data": {"image_size": 32},
            "encoder": {
                "name": "p4_residual",
                "checkpoint": None,
                "model_config": {"depth": 3, "width": 8, "max_channels": 32},
            },
            "model": {"decoder_channels": [32, 16], "head_channels": 8},
        },
    )
    model = build_colorization_model(
        "p4_residual",
        decoder_channels=[32, 16],
        head_channels=8,
        encoder_model_config={"depth": 3, "width": 8, "max_channels": 32},
    )
    ckpt = tmp_path / "colorization_best.pth"
    torch.save({"model_state_dict": model.state_dict(), "metadata": _metadata(cfg, model)}, ckpt)
    return ckpt


def _save_sample_image(tmp_path: Path, size=(60, 48)) -> Path:
    path = tmp_path / "bird.jpg"
    arr = np.random.default_rng(0).integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(path)
    return path


# --------------------------------------------------------------------------
# Colorization CLI: train & predict
# --------------------------------------------------------------------------
def test_cli_train_colorization_loads_config_applies_overrides_and_dispatches(
    monkeypatch, tmp_path, capsys
):
    captured = {}

    def fake_train(config, resume=False):
        captured["config"] = config
        captured["resume"] = resume
        return {"run_dir": str(tmp_path / "smoke"), "epochs_run": config["training"]["epochs"]}

    monkeypatch.setattr(cli, "run_colorization_training", fake_train)
    cli.main(
        [
            "train",
            "--task",
            "colorization",
            "--config",
            "configs/colorization.yaml",
            "--encoder-checkpoint",
            "dummy/p5.pth",
            "--checkpoint-dir",
            str(tmp_path),
            "--run-name",
            "cli_smoke",
            "--epochs",
            "2",
            "--max-train-samples",
            "16",
            "--max-val-samples",
            "8",
            "--unfreeze-epoch",
            "2",
            "--device",
            "cpu",
            "--resume",
        ]
    )
    assert captured["resume"] is True
    cfg = captured["config"]
    assert cfg["encoder"]["checkpoint"] == "dummy/p5.pth"
    assert cfg["checkpoint"]["dir"] == str(tmp_path)
    assert cfg["checkpoint"]["run_name"] == "cli_smoke"
    assert cfg["training"]["epochs"] == 2
    assert cfg["training"]["unfreeze_epoch"] == 2
    assert cfg["data"]["max_train_samples"] == 16
    assert cfg["data"]["max_val_samples"] == 8
    assert cfg["device"] == "cpu"
    out = json.loads(capsys.readouterr().out)
    assert out["epochs_run"] == 2


def test_cli_predict_colorization_saves_output_image_end_to_end(tmp_path, capsys):
    ckpt = _save_tiny_colorization_checkpoint(tmp_path)
    photo = _save_sample_image(tmp_path, size=(64, 48))
    output_png = tmp_path / "out" / "bird_colorized.png"

    cli.main(
        [
            "predict",
            "--task",
            "colorization",
            "--image",
            str(photo),
            "--checkpoint",
            str(ckpt),
            "--output",
            str(output_png),
            "--device",
            "cpu",
        ]
    )
    stdout = capsys.readouterr().out
    assert str(output_png) in stdout
    assert output_png.is_file()
    with Image.open(output_png) as img:
        assert img.size == (64, 48) and img.mode == "RGB"


# --------------------------------------------------------------------------
# Caption CLI: train & predict
# --------------------------------------------------------------------------
def test_cli_train_caption_dispatches_to_train_caption_module(monkeypatch, tmp_path, capsys):
    captured = {}
    fake_module = types.ModuleType("src.training.train_caption")

    def fake_train_caption(config, resume=False):
        captured["config"] = config
        captured["resume"] = resume
        return {"best_val_bleu4": 0.25, "epochs_run": config["training"]["epochs"]}

    fake_module.train_caption = fake_train_caption
    monkeypatch.setitem(sys.modules, "src.training.train_caption", fake_module)

    cli.main(
        [
            "train",
            "--task",
            "caption",
            "--config",
            "configs/caption.yaml",
            "--features-dir",
            str(tmp_path / "features"),
            "--epochs",
            "3",
            "--max-train-samples",
            "32",
            "--beam-size",
            "5",
            "--resume",
        ]
    )
    assert captured["resume"] is True
    assert captured["config"]["data"]["features_dir"] == str(tmp_path / "features")
    assert captured["config"]["training"]["epochs"] == 3
    assert captured["config"]["training"]["beam_size"] == 5
    assert captured["config"]["data"]["max_train_samples"] == 32
    out = json.loads(capsys.readouterr().out)
    assert out["best_val_bleu4"] == 0.25


@pytest.mark.parametrize(
    "fn_name,return_value",
    [
        ("predict_caption", "a small brown bird with a white belly"),
        ("generate_caption", {"caption": "this bird has bright yellow wings", "beam_size": 3}),
    ],
)
def test_cli_predict_caption_prints_generated_sentence(
    monkeypatch, tmp_path, capsys, fn_name, return_value
):
    photo = _save_sample_image(tmp_path)
    ckpt = tmp_path / "caption_best.pth"
    ckpt.write_bytes(b"placeholder")
    vocab_file = tmp_path / "vocab.json"
    vocab_file.write_text("{}", encoding="utf-8")

    captured = {}
    fake_module = types.ModuleType("src.caption_inference")

    def fake_predict(image_path, checkpoint_path, vocab_path=None, beam_size=3, device="auto"):
        captured.update(
            {
                "image_path": Path(image_path),
                "checkpoint_path": Path(checkpoint_path),
                "vocab_path": Path(vocab_path) if vocab_path else None,
                "beam_size": beam_size,
                "device": device,
            }
        )
        return return_value

    setattr(fake_module, fn_name, fake_predict)
    monkeypatch.setitem(sys.modules, "src.caption_inference", fake_module)

    cli.main(
        [
            "predict",
            "--task",
            "caption",
            "--image",
            str(photo),
            "--checkpoint",
            str(ckpt),
            "--vocab",
            str(vocab_file),
            "--beam-size",
            "3",
            "--device",
            "cpu",
        ]
    )
    printed = capsys.readouterr().out.strip()
    expected = return_value if isinstance(return_value, str) else return_value["caption"]
    assert printed == expected
    assert captured["image_path"] == photo
    assert captured["checkpoint_path"] == ckpt
    assert captured["vocab_path"] == vocab_file
    assert captured["beam_size"] == 3


def test_cli_configs_share_same_split_and_encoder():
    color_cfg = yaml.safe_load(Path("configs/colorization.yaml").read_text(encoding="utf-8"))
    caption_cfg = yaml.safe_load(Path("configs/caption.yaml").read_text(encoding="utf-8"))
    assert color_cfg["data"]["split_manifest"] == caption_cfg["data"]["split_manifest"]
    assert color_cfg["encoder"]["name"] == caption_cfg["encoder"]["name"] == "p5_efficientnet_b0"
    assert color_cfg["encoder"]["checkpoint"] == caption_cfg["encoder"]["checkpoint"]


def test_cli_predict_rejects_missing_image_or_checkpoint(tmp_path):
    photo = _save_sample_image(tmp_path)
    with pytest.raises(SystemExit) as exc_img:
        cli.main(["predict", "--task", "colorization", "--image", str(tmp_path / "missing.jpg"), "--checkpoint", str(photo)])
    assert exc_img.value.code != 0

    with pytest.raises(SystemExit) as exc_ckpt:
        cli.main(["predict", "--task", "caption", "--image", str(photo), "--checkpoint", str(tmp_path / "missing.pth")])
    assert exc_ckpt.value.code != 0
