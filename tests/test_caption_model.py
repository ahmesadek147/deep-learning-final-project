"""Caption decoder, decoding and training tests (CPU, synthetic data, no downloads)."""
import json

import numpy as np
import pytest
import torch
from datasets import Dataset, Features, Image as HFImage, Value
from PIL import Image

from src.caption_inference import beam_search, decode_batch, greedy_decode, predict_caption
from src.data.caption_dataset import Vocabulary, build_split_clean_tables, save_clean_caption_tables
from src.models.caption_decoder import build_caption_decoder, caption_loss
from src.models.p4_variants import P4ScratchCNN
from src.training.train_caption import load_config, train_caption

WORDS = ["<pad>", "<start>", "<end>", "<unk>", "a", "bird", "red", "blue", "with", "wings", "small", "yellow"]


def _vocab(max_length=8):
    return Vocabulary(WORDS, min_freq=1, max_length=max_length)


def _decoder(use_attention=True, encoder_dim=16):
    torch.manual_seed(0)
    return build_caption_decoder(len(WORDS), {"decoder_type": "lstm_attention" if use_attention else "lstm",
                                              "embed_dim": 16, "attention_dim": 16, "hidden_dim": 32,
                                              "dropout": 0.0}, encoder_dim=encoder_dim)


# --------------------------------------------------------------------------
# Decoder
# --------------------------------------------------------------------------
def test_teacher_forcing_shapes_and_attention_sums_to_one():
    decoder = _decoder()
    features = torch.randn(3, 16, 7, 7)
    captions = torch.tensor([[1, 4, 6, 5, 2, 0], [1, 4, 7, 5, 8, 2], [1, 5, 2, 0, 0, 0]])
    logits, alphas = decoder(features, captions)
    assert logits.shape == (3, 5, len(WORDS))
    assert alphas.shape == (3, 5, 49)
    assert torch.allclose(alphas.sum(dim=2), torch.ones(3, 5), atol=1e-5)


def test_loss_ignores_padding():
    decoder = _decoder()
    features, captions = torch.randn(2, 16, 7, 7), torch.tensor([[1, 4, 5, 2, 0, 0], [1, 6, 5, 8, 9, 2]])
    logits, _ = decoder(features, captions)
    changed = logits.clone()
    changed[0, 3:] += torch.randn_like(changed[0, 3:]) * 10  # positions whose target is <pad>
    assert torch.isclose(caption_loss(logits, captions, alpha_c=0), caption_loss(changed, captions, alpha_c=0))


def test_no_attention_variant_uses_uniform_weights():
    decoder = _decoder(use_attention=False)
    _, alphas = decoder(torch.randn(1, 16, 7, 7), torch.tensor([[1, 4, 5, 2]]))
    assert torch.allclose(alphas, torch.full_like(alphas, 1 / 49))


def test_accepts_region_sequences_too():
    decoder = _decoder()
    logits, _ = decoder(torch.randn(2, 49, 16), torch.tensor([[1, 4, 2], [1, 5, 2]]))
    assert logits.shape == (2, 2, len(WORDS))


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------
def _biased_decoder(token: int):
    decoder = _decoder()
    with torch.no_grad():
        decoder.output.weight.zero_()
        decoder.output.bias.fill_(-10.0)
        decoder.output.bias[token] = 10.0
    return decoder


def test_decoding_stops_at_end_token():
    features = torch.randn(2, 16, 7, 7)
    decoder = _biased_decoder(token=2)  # always predicts <end>
    assert greedy_decode(decoder, features, 1, 2, max_length=8) == [[], []]
    assert beam_search(decoder, features[:1], 1, 2, beam_size=3, max_length=8) == []


def test_decoding_respects_the_length_limit():
    decoder = _biased_decoder(token=5)  # never predicts <end>
    assert greedy_decode(decoder, torch.randn(1, 16, 7, 7), 1, 2, max_length=8) == [[5] * 7]
    assert beam_search(decoder, torch.randn(1, 16, 7, 7), 1, 2, beam_size=3, max_length=8) == [5] * 7


def test_beam_size_one_equals_greedy_and_beam_is_deterministic():
    decoder = _decoder().eval()
    features = torch.randn(1, 16, 7, 7)
    greedy = greedy_decode(decoder, features, 1, 2, max_length=10)[0]
    assert beam_search(decoder, features, 1, 2, beam_size=1, max_length=10) == greedy
    first = beam_search(decoder, features, 1, 2, beam_size=4, max_length=10)
    assert first == beam_search(decoder, features, 1, 2, beam_size=4, max_length=10)
    assert 2 not in first and len(first) <= 9 and all(0 <= t < len(WORDS) for t in first)


def test_model_can_memorise_four_captions():
    """Overfit check from the plan: if it cannot memorise a few images, there is a bug."""
    torch.manual_seed(0)
    vocab = _vocab(max_length=8)
    captions = ["a red bird", "a blue bird with wings", "small yellow bird", "a bird with red wings"]
    ids = [vocab.encode(c) for c in captions]
    batch = torch.nn.utils.rnn.pad_sequence([torch.tensor(i) for i in ids], batch_first=True)
    features = torch.randn(4, 16, 7, 7)
    decoder = _decoder()
    optimizer = torch.optim.Adam(decoder.parameters(), lr=0.01)
    for _ in range(200):
        logits, alphas = decoder(features, batch)
        loss = caption_loss(logits, batch, alphas)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert decode_batch(decoder, features, vocab, beam_size=1) == captions
    assert decode_batch(decoder, features, vocab, beam_size=3) == captions


# --------------------------------------------------------------------------
# End to end: cache features with a (tiny) frozen encoder, train, resume, predict
# --------------------------------------------------------------------------
CAPTIONS = ["a red bird with blue wings", "a small yellow bird", "this bird is red with small wings",
            "a blue bird", "the bird has yellow wings"]


def _synthetic_cub(n=8):
    rng = np.random.default_rng(0)
    images = [Image.fromarray(rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)) for _ in range(n)]
    features = Features({"image": HFImage(), "description": Value("string"), "label": Value("int64"),
                         "id": Value("string"), "file_name": Value("string")})
    return Dataset.from_dict({"image": images, "description": ["\n".join(CAPTIONS)] * n, "label": [0] * n,
                              "id": [str(i) for i in range(n)], "file_name": [f"b{i}.jpg" for i in range(n)]},
                             features=features)


@pytest.fixture
def caption_setup(tmp_path):
    train_hf, test_hf = _synthetic_cub(8), _synthetic_cub(4)
    manifest = {"total_samples": 8, "samples": [{"index": i, "split": "validation" if i in (1, 5) else "train"}
                                                for i in range(8)]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    tables, _ = build_split_clean_tables(train_hf, test_hf, manifest, fix_typos=False)
    save_clean_caption_tables(tables, tmp_path / "clean.json")
    Vocabulary.build([c for row in tables["train"] for c in row["captions"]], min_freq=1,
                     max_length=10).save(tmp_path / "vocab.json")
    encoder_config = {"name": "residual_cnn", "num_classes": 200, "pretrained": False, "depth": 3, "width": 8,
                      "max_channels": 32, "dropout": 0.3}
    torch.manual_seed(0)
    torch.save({"model_state_dict": P4ScratchCNN("residual", depth=3, width=8, max_channels=32).state_dict(),
                "metadata": {"model_config": encoder_config}}, tmp_path / "encoder.pth")
    config = load_config(None, {
        "device": "cpu",
        "data": {"batch_size": 4, "num_workers": 0, "features_dir": str(tmp_path / "features"),
                 "vocab_path": str(tmp_path / "vocab.json"), "captions_table": str(tmp_path / "clean.json"),
                 "split_manifest": str(tmp_path / "manifest.json"), "image_size": 32, "max_length": 10,
                 "eval_resize": "squash"},
        "encoder": {"name": "p4_residual", "checkpoint": str(tmp_path / "encoder.pth"), "freeze": True},
        "model": {"embed_dim": 16, "attention_dim": 16, "hidden_dim": 32, "dropout": 0.1},
        "training": {"epochs": 2, "beam_size": 2, "patience": 5},
        "checkpoint": {"dir": str(tmp_path / "runs"), "run_name": "smoke"},
        "mlflow": {"enabled": True, "experiment_name": "test_caption",
                   "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"},
    })
    return config, {"train": train_hf, "test": test_hf}, tmp_path


def test_end_to_end_cache_train_resume_predict(caption_setup):
    config, hf, tmp_path = caption_setup
    summary = train_caption(config, hf_datasets=hf)
    run_dir = tmp_path / "runs" / "smoke"
    cached = torch.load(tmp_path / "features" / "train.pt", weights_only=False)
    assert cached["features"].dtype == torch.float16 and cached["features"].shape == (6, 32, 8, 8)
    assert (tmp_path / "features" / "val.pt").is_file()
    for name in ("best_model.pth", "last.pth", "history.csv", "curves.png", "summary.json",
                 "decoding_comparison.json", "val_examples.json"):
        assert (run_dir / name).is_file(), name
    assert set(summary["decoding_comparison"]) == {"greedy", "beam2"}
    assert {"bleu1", "bleu4", "rouge_l"} <= set(summary["decoding_comparison"]["greedy"])

    config["training"]["epochs"] = 3
    resumed = train_caption(config, resume=True, hf_datasets=hf)
    assert resumed["epochs_run"] == 3 and resumed["mlflow_run_id"] == summary["mlflow_run_id"]

    photo = tmp_path / "bird.png"
    Image.fromarray(np.random.default_rng(3).integers(0, 256, (50, 60, 3), dtype=np.uint8)).save(photo)
    result = predict_caption(photo, run_dir / "best_model.pth", beam_size=2, device="cpu")
    assert isinstance(result["caption"], str)


def test_cli_predict_caption_runs_with_the_real_module(caption_setup, capsys):
    from src import cli

    config, hf, tmp_path = caption_setup
    config["training"]["epochs"] = 1
    train_caption(config, hf_datasets=hf)
    photo = tmp_path / "bird.png"
    Image.fromarray(np.zeros((40, 40, 3), dtype=np.uint8)).save(photo)
    cli.main(["predict", "--task", "caption", "--image", str(photo),
              "--checkpoint", str(tmp_path / "runs" / "smoke" / "best_model.pth"),
              "--vocab", str(tmp_path / "vocab.json"), "--beam-size", "2", "--device", "cpu"])
    assert capsys.readouterr().out.strip() != ""


def test_unfrozen_encoder_is_refused(caption_setup):
    config, hf, _ = caption_setup
    config["encoder"]["freeze"] = False
    with pytest.raises(ValueError):
        train_caption(config, hf_datasets=hf)


def test_caption_config_file_loads():
    config = load_config("configs/caption.yaml")
    assert config["encoder"]["freeze"] is True and config["model"]["decoder_type"] == "lstm_attention"
    assert config["data"]["max_length"] == 27
