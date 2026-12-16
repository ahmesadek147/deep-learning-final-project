"""CIDEr-D follow-up for captioning: reward metric, batched beam search, n-gram blocking,
self-critical training, CIDEr-D selection and validation-only decoding search (CPU, offline)."""
import json
import random

import numpy as np
import pytest
import torch

from src.caption_inference import (
    banned_tokens,
    beam_search,
    beam_search_batch,
    decode_batch,
    greedy_decode,
    load_decoding_choice,
)
from src.caption_decoding_search import grid_settings, search_decoding
from src.data.caption_dataset import Vocabulary
from src.metrics_caption import CiderD, cider
from src.models.caption_decoder import build_caption_decoder, caption_loss
from src.training.scst import (
    CiderReward,
    leave_one_out_baseline,
    sample_captions,
    self_critical_loss,
)
from src.training.train_caption import CachedSplit, load_config, train_caption
from tests.test_caption_model import _synthetic_cub, caption_setup  # noqa: F401  (pytest fixture)

WORDS = ["<pad>", "<start>", "<end>", "<unk>", "a", "bird", "red", "blue", "with", "wings", "small", "yellow",
         "black", "crown", "white", "belly", "this", "has"]


def _vocab(max_length=10):
    return Vocabulary(WORDS, min_freq=1, max_length=max_length)


def _decoder(seed=0, encoder_dim=16, sharpen=1.0):
    torch.manual_seed(seed)
    decoder = build_caption_decoder(len(WORDS), {"embed_dim": 16, "attention_dim": 16, "hidden_dim": 32,
                                                 "dropout": 0.0}, encoder_dim=encoder_dim)
    with torch.no_grad():
        decoder.output.weight.mul_(sharpen)
    return decoder.eval()


# --------------------------------------------------------------------------
# CIDEr-D reward
# --------------------------------------------------------------------------
def _random_refs(n_images=30, seed=0):
    rng = random.Random(seed)
    words = WORDS[4:]
    return [[" ".join(rng.choice(words) for _ in range(rng.randint(3, 9))) for _ in range(rng.randint(2, 5))]
            for _ in range(n_images)]


def test_cider_d_matches_pycocoevalcap_per_image():
    refs = _random_refs()
    rng = random.Random(1)
    hyps = [rng.choice(rng.choice(refs)) if i % 2 else " ".join(rng.choice(WORDS[4:]) for _ in range(6))
            for i in range(len(refs))]
    hyps[0] = refs[0][0]  # an exact reference
    expected = cider(hyps, refs, reduction="none")
    assert CiderD(refs).scores(hyps, range(len(refs))) == pytest.approx(expected, abs=1e-12)


def test_cider_d_uses_the_fixed_corpus_document_frequencies():
    refs = _random_refs()
    scorer = CiderD(refs)
    # scoring a single image must not change the document frequencies (unlike pycocoevalcap on one image)
    assert scorer.score(refs[3][0], 3) == pytest.approx(CiderD(refs).scores([refs[3][0]], [3])[0])
    assert scorer.score(refs[3][0], 3) > scorer.score("a a a a", 3)
    assert scorer.score("", 3) == 0.0


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------
def test_banned_tokens_blocks_only_repeated_ngrams():
    history = [16, 5, 17, 4, 6, 13, 8, 4, 6]  # "... a red crown with a red"
    assert banned_tokens(history, 3) == {13}  # "a red crown" would repeat
    assert banned_tokens(history, 2) == {13}  # "red crown" would repeat
    assert banned_tokens(history, 1) == set(history)
    assert banned_tokens(history, 0) == set()
    assert banned_tokens([4], 3) == set()


@pytest.mark.parametrize("beam_size,length_penalty,ngram", [(2, 0.7, 0), (3, 0.0, 0), (3, 1.0, 2), (5, 0.5, 3)])
def test_batched_beam_search_equals_image_by_image_beam_search(beam_size, length_penalty, ngram):
    decoder = _decoder(seed=beam_size, sharpen=20.0)
    features = torch.randn(9, 16, 7, 7)
    batched = beam_search_batch(decoder, features, 1, 2, beam_size, 12, length_penalty, ngram)
    single = [beam_search(decoder, features[i:i + 1], 1, 2, beam_size, 12, length_penalty, ngram) for i in range(9)]
    assert batched == single


def test_ngram_blocking_removes_repeats_in_greedy_and_beam():
    decoder = _decoder(seed=3, sharpen=20.0)
    features = torch.randn(6, 16, 7, 7)

    def has_repeat(seq, n):
        grams = [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]
        return len(grams) != len(set(grams))

    for seq in greedy_decode(decoder, features, 1, 2, 15, no_repeat_ngram_size=2):
        assert not has_repeat(seq, 2)
    for seq in beam_search_batch(decoder, features, 1, 2, 3, 15, 0.7, 2):
        assert not has_repeat(seq, 2)
    unblocked = greedy_decode(decoder, features, 1, 2, 15)
    assert any(has_repeat(seq, 2) for seq in unblocked)  # the test decoder does loop without blocking


def test_decode_batch_defaults_keep_the_original_beam_search():
    decoder = _decoder(seed=4, sharpen=20.0)
    vocab = _vocab(max_length=12)
    features = torch.randn(4, 16, 7, 7)
    old = [vocab.decode(beam_search(decoder, features[i:i + 1], 1, 2, 3, 12)) for i in range(4)]
    assert decode_batch(decoder, features, vocab, beam_size=3, max_length=12) == old


def test_grid_settings_try_greedy_once_per_blocking_size():
    settings = grid_settings({"beam_size": [1, 3], "length_penalty": [0.5, 1.0], "no_repeat_ngram_size": [0, 3]})
    assert {"beam_size": 1, "length_penalty": 0.0, "no_repeat_ngram_size": 0} in settings
    assert len(settings) == 2 + 2 * 2


def test_decoding_search_picks_the_best_validation_cider(tmp_path):
    decoder = _decoder(seed=5, sharpen=10.0)
    vocab = _vocab(max_length=10)
    features = torch.randn(12, 16, 7, 7)
    references = _random_refs(12, seed=2)
    result = search_decoding(decoder, features, references, vocab, tmp_path,
                             grid={"beam_size": [1, 2], "length_penalty": [0.0, 1.0], "no_repeat_ngram_size": [0, 2]},
                             max_length=10)
    best = max(row["cider"] for row in result["grid"])
    assert result["chosen_scores"]["cider"] == best
    assert load_decoding_choice(tmp_path / "best_model.pth") == result["chosen"]
    assert (tmp_path / "decoding_search.csv").is_file()


# --------------------------------------------------------------------------
# Training pieces
# --------------------------------------------------------------------------
def test_label_smoothing_changes_the_loss_only_when_asked():
    decoder = _decoder()
    features, captions = torch.randn(2, 16, 7, 7), torch.tensor([[1, 4, 5, 2, 0], [1, 6, 5, 8, 2]])
    logits, alphas = decoder(features, captions)
    plain = caption_loss(logits, captions, alphas)
    assert torch.equal(plain, caption_loss(logits, captions, alphas, label_smoothing=0.0))
    assert not torch.isclose(plain, caption_loss(logits, captions, alphas, label_smoothing=0.1))


def test_sampled_captions_mask_stops_after_end_and_carries_gradients():
    decoder = _decoder(seed=6).train()
    torch.manual_seed(0)
    tokens, log_probs, mask = sample_captions(decoder, torch.randn(3, 16, 7, 7), 1, 2, max_length=8,
                                              samples_per_image=4)
    assert tokens.shape == log_probs.shape == mask.shape and tokens.shape[0] == 12
    for row, row_mask in zip(tokens.tolist(), mask.tolist()):
        end = row.index(2) if 2 in row else len(row) - 1
        assert row_mask[:end + 1] == [1.0] * (end + 1) and all(m == 0.0 for m in row_mask[end + 1:])
    assert log_probs.requires_grad and (log_probs <= 0).all()


def test_leave_one_out_baseline_and_loss_sign():
    rewards = torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 6.0])
    baseline = leave_one_out_baseline(rewards, 3)
    assert torch.allclose(baseline, torch.tensor([2.5, 2.0, 1.5, 3.0, 3.0, 0.0]))
    log_probs = torch.tensor([[-1.0, -1.0], [-1.0, -1.0]], requires_grad=True)
    loss = self_critical_loss(log_probs, torch.ones(2, 2), torch.tensor([1.0, -1.0]))
    loss.backward()
    assert log_probs.grad[0].lt(0).all() and log_probs.grad[1].gt(0).all()  # raise the good caption, lower the bad


def test_self_critical_training_raises_the_cider_reward():
    """A few hundred REINFORCE steps on 4 images must make sampled captions score higher."""
    torch.manual_seed(0)
    vocab = _vocab(max_length=8)
    references = [["a red bird with black crown", "a red bird"], ["a small blue bird", "small blue bird with wings"],
                  ["this bird has a white belly", "a bird with white belly"], ["a yellow bird", "small yellow bird"]]
    features = torch.randn(4, 16, 7, 7)
    decoder = _decoder(seed=7).train()
    reward_fn = CiderReward(references, vocab)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=0.01)
    images = list(range(4))

    def mean_reward():
        with torch.no_grad():
            tokens, _, _ = sample_captions(decoder, features, 1, 2, 8, 16)
        return float(reward_fn(tokens, np.repeat(images, 16))[0].mean())

    before = mean_reward()
    for _ in range(150):
        tokens, log_probs, mask = sample_captions(decoder, features, 1, 2, 8, 5)
        reward, _ = reward_fn(tokens, np.repeat(images, 5))
        loss = self_critical_loss(log_probs, mask, reward - leave_one_out_baseline(reward, 5))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    after = mean_reward()
    assert after > before + 1.0, (before, after)


def test_cached_split_batches_cover_every_caption_once(caption_setup):
    from src.training.train_caption import cache_features
    from src.data.caption_dataset import caption_dataset_from_config

    config, hf, tmp_path = caption_setup
    vocab = Vocabulary.load(config["data"]["vocab_path"])
    cache_features(config, ("train",), vocab=vocab, hf_datasets=hf)
    dataset = caption_dataset_from_config(config, "train", vocab=vocab)
    split = CachedSplit(dataset, vocab, torch.device("cpu"), max_length=10)
    assert split.features.dtype == torch.float16 and len(split) == len(dataset)
    total = sum(len(r) for r in split.references)
    seen = [c for _, captions, _ in split.batches(4, "all") for c in captions]
    assert len(seen) == total
    random_batches = [captions for _, captions, _ in split.batches(100, "random")]
    assert sum(len(captions) for captions in random_batches) == len(dataset)
    features, captions, _ = next(split.batches(3, "first", shuffle=False))
    assert features.dtype == torch.float32 and torch.equal(captions[0, :len(vocab.encode(split.references[0][0]))],
                                                           torch.tensor(vocab.encode(split.references[0][0])))
    assert (captions[:, -1] != vocab.pad_id).any()  # trimmed to the longest caption of the batch


# --------------------------------------------------------------------------
# End to end: CIDEr-D selection, all captions, SCST, decoding search, resume, test evaluation
# --------------------------------------------------------------------------
def test_cider_config_file_loads():
    config = load_config("configs/caption_cider.yaml")
    assert config["training"]["selection_metric"] == "cider" and config["scst"]["enabled"] is True
    assert config["checkpoint"]["run_name"] != load_config("configs/caption.yaml")["checkpoint"]["run_name"]
    assert config["encoder"]["freeze"] is True and config["data"]["caption_sampling"] == "all"


def test_cider_training_end_to_end_with_scst_search_resume_and_test(caption_setup):
    from src.evaluate_caption import evaluate_caption
    from src.training.train_caption import cache_features

    config, hf, tmp_path = caption_setup
    config["training"].update({"epochs": 3, "selection_metric": "cider", "selection_beam_size": 2,
                               "label_smoothing": 0.1, "patience": 5})
    config["data"]["caption_sampling"] = "all"
    config["scst"] = {"enabled": True, "epochs": 2, "batch_size": 2, "samples_per_image": 3,
                      "learning_rate": 0.001, "patience": 5}
    config["decoding_search"] = {"enabled": True, "beam_size": [1, 2], "length_penalty": [0.5],
                                 "no_repeat_ngram_size": [0, 3]}
    summary = train_caption(config, hf_datasets=hf)
    run_dir = tmp_path / "runs" / "smoke"
    for name in ("best_model.pth", "best_xe.pth", "last.pth", "scst_last.pth", "scst_history.csv",
                 "scst_curves.png", "history.csv", "decoding_comparison.json", "decoding_choice.json",
                 "decoding_search.csv", "summary.json"):
        assert (run_dir / name).is_file(), name
    history = (run_dir / "history.csv").read_text()
    assert "val_cider" in history.splitlines()[0]
    assert summary["epochs_run"] == 3 and summary["scst"]["epochs_run"] == 2
    assert summary["best"]["stage"] in {"cross_entropy", "self_critical"}
    assert summary["best"]["val_cider"] >= summary["cross_entropy_best"]["val_cider"]
    chosen = summary["decoding_choice"]["chosen"]
    assert chosen["beam_size"] in {1, 2}

    config["scst"]["epochs"] = 3  # resume: cross-entropy is finished, SCST continues from its last epoch
    resumed = train_caption(config, resume=True, hf_datasets=hf)
    assert resumed["epochs_run"] == 3 and resumed["scst"]["epochs_run"] == 3
    assert resumed["mlflow_run_id"] == summary["mlflow_run_id"]

    cache_features(config, ("test",), hf_datasets=hf)
    out = tmp_path / "caption_cider_eval"
    result = evaluate_caption(config, run_dir / "best_model.pth", out, device="cpu", nn_k_values=(1,),
                              n_examples=1, hf_dataset=hf["test"], **{**load_decoding_choice(run_dir / "best_model.pth"),
                                                                      "decoding_source": "decoding_choice.json"})
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["beam_size"] == chosen["beam_size"]
    assert metrics["no_repeat_ngram_size"] == chosen["no_repeat_ngram_size"]
    assert metrics["training_stage"] == summary["best"]["stage"]
    assert "cider" in result["methods"][next(iter(result["methods"]))]


def test_cli_evaluate_caption_uses_the_validation_decoding_choice(monkeypatch, tmp_path):
    import src.evaluate_caption as caption_module
    from src import cli

    seen = {}
    monkeypatch.setattr(caption_module, "evaluate_caption",
                        lambda config, **kwargs: seen.update(kwargs) or {"output_dir": str(kwargs["output_dir"])})
    ckpt = tmp_path / "best_model.pth"
    ckpt.write_bytes(b"x")
    (tmp_path / "decoding_choice.json").write_text(json.dumps(
        {"chosen": {"beam_size": 5, "length_penalty": 1.0, "no_repeat_ngram_size": 3}}))
    cli.main(["evaluate", "--task", "caption", "--checkpoint", str(ckpt), "--use-decoding-choice",
              "--output-dir", str(tmp_path / "caption_cider")])
    assert (seen["beam_size"], seen["length_penalty"], seen["no_repeat_ngram_size"]) == (5, 1.0, 3)
    assert "validation" in seen["decoding_source"]
    (tmp_path / "decoding_choice.json").unlink()
    with pytest.raises(SystemExit):
        cli.main(["evaluate", "--task", "caption", "--checkpoint", str(ckpt), "--use-decoding-choice"])


# --------------------------------------------------------------------------
# Consensus reranking (optional decoding step, chosen on validation)
# --------------------------------------------------------------------------
def test_n_best_candidates_start_with_the_one_best_caption():
    decoder = _decoder(seed=8, sharpen=20.0)
    features = torch.randn(5, 16, 7, 7)
    best = beam_search_batch(decoder, features, 1, 2, 3, 12, 0.7, 0)
    candidates = beam_search_batch(decoder, features, 1, 2, 3, 12, 0.7, 0, n_best=6)
    for one, many in zip(best, candidates):
        assert many[0][1] == one and 1 <= len(many) <= 6
        assert [s for s, _ in many] == sorted((s for s, _ in many), reverse=True)


def test_consensus_reranker_prefers_the_caption_its_neighbours_agree_with():
    from src.caption_rerank import ConsensusReranker, choose

    refs = [["a red bird with a black crown", "red bird black crown"], ["a red bird with a black crown"],
            ["a small blue bird with white belly", "blue bird white belly"], ["a yellow bird"]]
    train = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]), dim=1)
    reranker = ConsensusReranker(train, refs)
    query = torch.nn.functional.normalize(torch.tensor([[1.0, 0.05]]), dim=1)
    neighbours = reranker.neighbours(query, 2)
    assert set(neighbours[0].tolist()) == {0, 1}
    candidates = [[(-0.1, "a small blue bird with white belly"), (-0.5, "a red bird with a black crown")]]
    agreement = [reranker.agreement([c for _, c in candidates[0]], neighbours[0])]
    assert choose(candidates, agreement, 2, weight=0.0) == ["a red bird with a black crown"]
    assert choose(candidates, agreement, 2, weight=1000.0) == ["a small blue bird with white belly"]


def test_rerank_search_is_kept_only_if_it_beats_plain_decoding(tmp_path):
    from src.caption_rerank import load_rerank_choice, search_rerank

    decoder = _decoder(seed=9, sharpen=10.0)
    vocab = _vocab(max_length=10)
    train_refs, val_refs = _random_refs(20, seed=3), _random_refs(8, seed=4)
    train_features, val_features = torch.randn(20, 16, 7, 7), torch.randn(8, 16, 7, 7)
    grid = {"beam_size": [2], "length_penalty": [1.0], "k": [2, 4], "weight": [0.0, 1.0]}
    lost = search_rerank(decoder, val_features, val_refs, train_features, train_refs, vocab, tmp_path, 10, grid,
                         plain_val_cider=99.0)
    assert lost["use_rerank"] is False and load_rerank_choice(tmp_path / "best_model.pth") == {}
    won = search_rerank(decoder, val_features, val_refs, train_features, train_refs, vocab, tmp_path, 10, grid,
                        plain_val_cider=-1.0)
    assert won["use_rerank"] is True and len(won["grid"]) == 4
    assert load_rerank_choice(tmp_path / "best_model.pth") == won["chosen"]


def test_cli_evaluate_caption_follows_a_winning_rerank_choice(monkeypatch, tmp_path):
    import src.evaluate_caption as caption_module
    from src import cli

    seen = {}
    monkeypatch.setattr(caption_module, "evaluate_caption",
                        lambda config, **kwargs: seen.update(kwargs) or {"output_dir": str(kwargs["output_dir"])})
    ckpt = tmp_path / "best_model.pth"
    ckpt.write_bytes(b"x")
    (tmp_path / "decoding_choice.json").write_text(json.dumps(
        {"chosen": {"beam_size": 3, "length_penalty": 1.0, "no_repeat_ngram_size": 0}}))
    rerank = {"beam_size": 8, "length_penalty": 2.0, "no_repeat_ngram_size": 0, "k": 30, "weight": 0.5}
    (tmp_path / "rerank_choice.json").write_text(json.dumps({"use_rerank": True, "chosen": rerank}))
    cli.main(["evaluate", "--task", "caption", "--checkpoint", str(ckpt), "--use-decoding-choice",
              "--output-dir", str(tmp_path / "out")])
    assert seen["rerank"] == rerank and "rerank_choice" in seen["decoding_source"]


def test_caption_evaluation_with_consensus_reranking(caption_setup):
    from src.caption_rerank import search_rerank
    from src.evaluate_caption import evaluate_caption
    from src.training.train_caption import cache_features

    config, hf, tmp_path = caption_setup
    config["training"].update({"epochs": 2, "selection_metric": "cider"})
    train_caption(config, hf_datasets=hf)
    cache_features(config, ("test",), hf_datasets=hf)
    run_dir = tmp_path / "runs" / "smoke"
    vocab = Vocabulary.load(config["data"]["vocab_path"])
    from src.caption_inference import load_caption_decoder
    from src.data.caption_dataset import caption_dataset_from_config

    decoder, vocab, _ = load_caption_decoder(run_dir / "best_model.pth", None, "cpu")
    train = CachedSplit(caption_dataset_from_config(config, "train", vocab=vocab), vocab, torch.device("cpu"), 10)
    val = CachedSplit(caption_dataset_from_config(config, "validation", vocab=vocab), vocab, torch.device("cpu"), 10)
    choice = search_rerank(decoder, val.features, val.references, train.features, train.references, vocab, run_dir,
                           10, {"beam_size": [2], "length_penalty": [1.0], "k": [1, 2], "weight": [0.0]},
                           plain_val_cider=-1.0)
    result = evaluate_caption(config, run_dir / "best_model.pth", tmp_path / "rerank_eval", device="cpu",
                              nn_k_values=(1,), n_examples=1, hf_dataset=hf["test"], rerank=choice["chosen"])
    assert "model_rerank" in result["methods"] and result["consensus_rerank"] == choice["chosen"]
    assert "consensus reranking" in result["methods"]["model_rerank"]["kind"]
