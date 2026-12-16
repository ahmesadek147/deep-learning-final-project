"""Caption generation for Milestone 2 (Task 2.2): greedy decoding and beam search.

    caption = predict_caption("bird.jpg", "best_model.pth", beam_size=3)

Generation is autoregressive: start from <start>, predict a word, feed it
back in, and repeat until <end> or the length limit.

- Greedy: take the most likely word every time. Fast, batched.
- Beam search: keep the ``beam_size`` best partial sentences by total
  log-probability. Finished sentences are compared by log-probability
  divided by length ** ``length_penalty`` (0.7), so the search does not
  simply prefer the shortest caption. ``beam_search_batch`` runs the same
  search for a whole batch of images at once (same result as calling
  ``beam_search`` image by image, tested), which makes searching decoding
  settings on validation take seconds instead of minutes.
- ``no_repeat_ngram_size`` (n-gram blocking, e.g. 3): a word that would repeat
  an n-word phrase already in the caption is not allowed, which removes loops
  such as "has a white belly and a white belly". 0 turns it off.

Decoding settings chosen on validation (``src.caption_decoding_search``) are
saved as ``decoding_choice.json`` next to the checkpoint and used by
``predict_caption`` when present.
"""
from __future__ import annotations

from pathlib import Path

import torch

from src.models.caption_decoder import CaptionDecoder

NEG_INF = float("-inf")
DECODING_CHOICE_FILE = "decoding_choice.json"


def banned_tokens(history: list[int], n: int) -> set[int]:
    """Tokens that would repeat an n-gram already in ``history`` (n-gram blocking)."""
    if n <= 0 or len(history) < n - 1:
        return set()
    prefix = tuple(history[len(history) - n + 1:]) if n > 1 else ()
    return {history[i + n - 1] for i in range(len(history) - n + 1) if tuple(history[i:i + n - 1]) == prefix}


def block_repeated_ngrams(scores: torch.Tensor, histories: list[list[int]], n: int) -> torch.Tensor:
    """Set to -inf, in place, the score of every token that would repeat an n-gram of its row's history."""
    if n <= 0:
        return scores
    for row, history in enumerate(histories):
        banned = banned_tokens(history, n)
        if banned:
            scores[row, list(banned)] = NEG_INF
    return scores


@torch.no_grad()
def greedy_decode(decoder: CaptionDecoder, features: torch.Tensor, start_id: int, end_id: int,
                  max_length: int = 27, return_attention: bool = False, no_repeat_ngram_size: int = 0):
    """Batched greedy decoding. Returns token-id lists without <start>/<end>."""
    decoder.eval()
    state = decoder.init_state(decoder.flatten_regions(features))
    batch = state["h"].shape[0]
    tokens = torch.full((batch,), start_id, dtype=torch.long, device=state["h"].device)
    finished = torch.zeros(batch, dtype=torch.bool, device=tokens.device)
    histories: list[list[int]] = [[] for _ in range(batch)]
    outputs, alphas = [], []
    for _ in range(max_length - 1):
        logits, state, alpha = decoder.step(tokens, state)
        tokens = block_repeated_ngrams(logits, histories, no_repeat_ngram_size).argmax(dim=1)
        if no_repeat_ngram_size > 0:
            for history, token in zip(histories, tokens.tolist()):
                history.append(token)
        outputs.append(tokens)
        alphas.append(alpha)
        finished |= tokens == end_id
        if finished.all():
            break
    sequences = []
    for row in torch.stack(outputs, dim=1).tolist():
        sequences.append(row[:row.index(end_id)] if end_id in row else row)
    if return_attention:
        return sequences, torch.stack(alphas, dim=1)
    return sequences


@torch.no_grad()
def beam_search(decoder: CaptionDecoder, features: torch.Tensor, start_id: int, end_id: int,
                beam_size: int = 3, max_length: int = 27, length_penalty: float = 0.7,
                no_repeat_ngram_size: int = 0) -> list[int]:
    """Beam search for ONE image (features (1, C, H, W) or (C, H, W)). Returns token ids."""
    if features.ndim == 3 and features.shape[0] != 1:  # (C, H, W) -> (1, C, H, W)
        features = features.unsqueeze(0)
    if beam_size <= 1:
        return greedy_decode(decoder, features, start_id, end_id, max_length,
                             no_repeat_ngram_size=no_repeat_ngram_size)[0]
    decoder.eval()
    regions = decoder.flatten_regions(features)
    if regions.shape[0] != 1:
        raise ValueError("beam_search decodes one image at a time")
    state = decoder.init_state(regions.expand(beam_size, -1, -1).contiguous())
    device = regions.device
    tokens = torch.full((beam_size,), start_id, dtype=torch.long, device=device)
    scores = torch.zeros(beam_size, device=device)
    scores[1:] = float("-inf")  # all beams start identical; keep only one at step 0
    histories: list[list[int]] = [[] for _ in range(beam_size)]
    finished: list[tuple[float, list[int]]] = []

    for step in range(max_length - 1):
        logits, state, _ = decoder.step(tokens, state)
        log_probs = torch.log_softmax(logits, dim=1) + scores.unsqueeze(1)  # (K, V)
        log_probs = block_repeated_ngrams(log_probs, histories, no_repeat_ngram_size)
        top_scores, flat = log_probs.view(-1).topk(2 * beam_size)
        vocab = logits.shape[1]
        next_beams, next_tokens, next_scores, next_histories = [], [], [], []
        for score, index in zip(top_scores.tolist(), flat.tolist()):
            beam, token = divmod(index, vocab)
            if score == float("-inf"):
                continue
            if token == end_id:
                length = len(histories[beam]) + 1
                finished.append((score / length ** length_penalty, histories[beam]))
            else:
                next_beams.append(beam)
                next_tokens.append(token)
                next_scores.append(score)
                next_histories.append(histories[beam] + [token])
            if len(next_beams) == beam_size:
                break
        best_finished = max((s for s, _ in finished), default=float("-inf"))
        if not next_beams:
            break
        # Stop when no live beam can still beat the best finished caption.
        best_live = max(s / (len(h) + 1) ** length_penalty for s, h in zip(next_scores, next_histories))
        if len(finished) >= beam_size and best_live < best_finished:
            break
        index = torch.tensor(next_beams, device=device)
        state = {key: value[index] for key, value in state.items()}
        tokens = torch.tensor(next_tokens, device=device)
        scores = torch.tensor(next_scores, device=device)
        histories = next_histories
        while len(histories) < beam_size:  # fewer live beams than K: pad with dead copies
            histories.append(list(histories[0]))
            tokens = torch.cat([tokens, tokens[:1]])
            scores = torch.cat([scores, torch.tensor([float("-inf")], device=device)])
            state = {key: torch.cat([value, value[:1]]) for key, value in state.items()}

    if not finished:  # length limit reached: take the best live beam
        return histories[int(scores.argmax())]
    return max(finished, key=lambda item: item[0])[1]


@torch.no_grad()
def beam_search_batch(decoder: CaptionDecoder, features: torch.Tensor, start_id: int, end_id: int,
                      beam_size: int = 3, max_length: int = 27, length_penalty: float = 0.7,
                      no_repeat_ngram_size: int = 0, n_best: int = 1):
    """``beam_search`` for a batch of images at once (features (B, C, H, W)). Returns one id list per image.

    Every image keeps its own ``beam_size`` beams, finished list and stopping
    rule, exactly as in ``beam_search``; the decoder simply runs on all live
    beams of all images in one call per word, and finished images leave the batch.

    ``n_best > 1`` returns, per image, up to ``n_best`` candidates as
    ``(length-normalised log-probability, ids)`` pairs, best first (used by
    consensus reranking); the first candidate is the ``n_best=1`` caption.
    """
    if beam_size <= 1 and n_best <= 1:
        return greedy_decode(decoder, features, start_id, end_id, max_length,
                             no_repeat_ngram_size=no_repeat_ngram_size)
    beam_size = max(beam_size, 2)
    decoder.eval()
    regions = decoder.flatten_regions(features)
    batch, k = regions.shape[0], beam_size
    device = regions.device
    state = decoder.init_state(regions.repeat_interleave(k, dim=0))
    tokens = torch.full((batch * k,), start_id, dtype=torch.long, device=device)
    scores = torch.zeros(batch, k, device=device)
    scores[:, 1:] = NEG_INF  # all beams of an image start identical; keep one at step 0
    scores = scores.view(-1)
    histories: list[list[list[int]]] = [[[] for _ in range(k)] for _ in range(batch)]
    finished: list[list[tuple[float, list[int]]]] = [[] for _ in range(batch)]
    results: list = [None] * batch
    active = list(range(batch))  # rows a*k .. a*k+k-1 of the decoder state belong to image active[a]

    def ranked(candidates: list[tuple[float, list[int]]]):
        ordered = sorted(candidates, key=lambda item: item[0], reverse=True)  # stable: ties keep their order
        return ordered[0][1] if n_best <= 1 else ordered[:n_best]

    def best_finished(image: int):
        return ranked(finished[image])

    for _ in range(max_length - 1):
        logits, state, _ = decoder.step(tokens, state)
        log_probs = torch.log_softmax(logits, dim=1) + scores.unsqueeze(1)  # (A*K, V)
        log_probs = block_repeated_ngrams(log_probs, [h for image in active for h in histories[image]],
                                          no_repeat_ngram_size)
        vocab = log_probs.shape[1]
        top_scores, flat = log_probs.view(len(active), k * vocab).topk(2 * k, dim=1)
        rows, next_tokens, next_scores, still_active = [], [], [], []
        for a, (image, image_scores, image_flat) in enumerate(zip(active, top_scores.tolist(), flat.tolist())):
            history = histories[image]
            beams, toks, scs, hists = [], [], [], []
            for score, index in zip(image_scores, image_flat):
                beam, token = divmod(index, vocab)
                if score == NEG_INF:
                    continue
                if token == end_id:
                    finished[image].append((score / (len(history[beam]) + 1) ** length_penalty, history[beam]))
                else:
                    beams.append(beam)
                    toks.append(token)
                    scs.append(score)
                    hists.append(history[beam] + [token])
                if len(beams) == k:
                    break
            if not beams:
                results[image] = best_finished(image)
                continue
            top_finished = max((s for s, _ in finished[image]), default=NEG_INF)
            best_live = max(s / (len(h) + 1) ** length_penalty for s, h in zip(scs, hists))
            if len(finished[image]) >= k and best_live < top_finished:
                results[image] = best_finished(image)
                continue
            while len(beams) < k:  # fewer live beams than K: pad with dead copies of the first
                beams.append(beams[0])
                toks.append(toks[0])
                scs.append(NEG_INF)
                hists.append(list(hists[0]))
            histories[image] = hists
            still_active.append(image)
            rows.extend(a * k + beam for beam in beams)
            next_tokens.extend(toks)
            next_scores.extend(scs)
        active = still_active
        if not active:
            break
        index = torch.tensor(rows, device=device)
        state = {key: value[index] for key, value in state.items()}
        tokens = torch.tensor(next_tokens, device=device)
        scores = torch.tensor(next_scores, device=device)

    for a, image in enumerate(active):  # length limit reached
        if finished[image]:
            results[image] = best_finished(image)
        else:
            live = scores[a * k:(a + 1) * k].tolist()
            results[image] = ranked([(score / max(len(h), 1) ** length_penalty, h)
                                     for score, h in zip(live, histories[image]) if score != NEG_INF])
    return results


def decode_batch(decoder: CaptionDecoder, features: torch.Tensor, vocab, beam_size: int = 1,
                 max_length: int | None = None, length_penalty: float = 0.7,
                 no_repeat_ngram_size: int = 0) -> list[str]:
    """Features (B, ...) -> one caption string per image."""
    max_length = max_length or getattr(vocab, "max_length", None) or 27
    ids = beam_search_batch(decoder, features, vocab.start_id, vocab.end_id, beam_size, max_length,
                            length_penalty=length_penalty, no_repeat_ngram_size=no_repeat_ngram_size)
    return [vocab.decode(seq) for seq in ids]


def load_decoding_choice(checkpoint_path: str | Path) -> dict:
    """Decoding settings chosen on validation (``decoding_choice.json`` next to the
    checkpoint, written by ``src.caption_decoding_search``), or {} if there is none."""
    import json

    path = Path(checkpoint_path).parent / DECODING_CHOICE_FILE
    if not path.is_file():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")).get("chosen", {}))


# --------------------------------------------------------------------------
# Single image, from a trained checkpoint (used by `python -m src.cli predict --task caption`)
# --------------------------------------------------------------------------
_CACHE: dict = {}


def load_caption_decoder(checkpoint_path: str | Path, vocab_path: str | Path | None = None,
                         device: str | torch.device = "cpu"):
    """(decoder, vocab, metadata) from a caption ``best_model.pth``, without the encoder.

    Enough for anything that works on cached encoder features (e.g. the final
    test evaluation). The vocabulary saved inside the checkpoint is used unless
    ``vocab_path`` is given, in which case it must have the same size.
    """
    from src.data.caption_dataset import Vocabulary
    from src.models.caption_decoder import build_caption_decoder

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    meta = payload["metadata"]
    if vocab_path is not None:
        vocab = Vocabulary.load(vocab_path)
        if len(vocab) != meta["vocab_size"]:
            raise ValueError(f"Vocabulary has {len(vocab)} tokens but the model was trained with {meta['vocab_size']}.")
    else:
        saved = meta["vocab"]
        vocab = Vocabulary(saved["id_to_word"], min_freq=saved.get("min_freq", 5),
                           max_length=saved.get("max_length"), max_caption_words=saved.get("max_caption_words"))
    decoder = build_caption_decoder(meta["vocab_size"], meta["model"], encoder_dim=meta["encoder_dim"],
                                    pad_id=vocab.pad_id)
    decoder.load_state_dict(payload["decoder_state_dict"])
    return decoder.to(device).eval(), vocab, {**meta, "epoch": payload.get("epoch"), "scores": payload.get("scores")}


def load_caption_model(checkpoint_path: str | Path, vocab_path: str | Path | None = None,
                       encoder_checkpoint: str | Path | None = None, device: str | torch.device = "cpu"):
    """(encoder, decoder, vocab, metadata) from a caption ``best_model.pth``.

    The checkpoint stores the decoder, its settings and the vocabulary. The
    encoder weights come from ``encoder_checkpoint`` or the path saved at
    training time (the P5 best_model.pth), because the frozen encoder is not
    duplicated inside every caption checkpoint.
    """
    from src.models.encoder_adapter import build_encoder

    key = (str(checkpoint_path), str(vocab_path), str(encoder_checkpoint), str(device))
    if key in _CACHE:
        return _CACHE[key]
    decoder, vocab, meta = load_caption_decoder(checkpoint_path, vocab_path, device)
    encoder_path = encoder_checkpoint or meta.get("encoder_checkpoint")
    if not encoder_path or not Path(encoder_path).is_file():
        raise FileNotFoundError(
            f"Encoder checkpoint not found ({encoder_path}). Pass --encoder-checkpoint with the P5 best_model.pth.")
    encoder = build_encoder(meta["encoder_name"], encoder_path, freeze=True).to(device).eval()
    _CACHE[key] = (encoder, decoder, vocab, meta)
    return _CACHE[key]


@torch.no_grad()
def predict_caption(image_path: str | Path, checkpoint_path: str | Path, vocab_path: str | Path | None = None,
                    encoder_checkpoint: str | Path | None = None, beam_size: int = 3,
                    max_length: int | None = None, device: str = "auto", length_penalty: float | None = None,
                    no_repeat_ngram_size: int | None = None) -> dict:
    """Caption one photo. Returns {"caption": str, "beam_size": int, ...}.

    The photo is resized exactly like the images whose features the decoder
    was trained on (``data.image_size`` and ``data.eval_resize`` saved in the
    checkpoint), so training and inference see the same geometry. The length
    penalty and n-gram blocking default to the ones chosen on validation
    (``decoding_choice.json`` next to the checkpoint), else 0.7 and off.
    """
    from PIL import Image

    from src.data.augmentation import build_eval_transform

    target = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                          else ("cpu" if device == "auto" else device))
    encoder, decoder, vocab, meta = load_caption_model(checkpoint_path, vocab_path, encoder_checkpoint, target)
    data = (meta.get("config") or {}).get("data", {})
    transform = build_eval_transform(int(data.get("image_size", 224)),
                                     resize_mode=data.get("eval_resize", "squash"))
    with Image.open(image_path) as image:
        x = transform(image.convert("RGB")).unsqueeze(0).to(target)
    features = encoder(x)[-1]
    choice = load_decoding_choice(checkpoint_path)
    length_penalty = choice.get("length_penalty", 0.7) if length_penalty is None else length_penalty
    no_repeat_ngram_size = (choice.get("no_repeat_ngram_size", 0) if no_repeat_ngram_size is None
                            else no_repeat_ngram_size)
    caption = decode_batch(decoder, features, vocab, beam_size=beam_size,
                           max_length=max_length or meta.get("max_length"), length_penalty=length_penalty,
                           no_repeat_ngram_size=int(no_repeat_ngram_size))[0]
    return {"caption": caption, "beam_size": beam_size, "image": str(image_path)}


generate_caption = predict_caption
