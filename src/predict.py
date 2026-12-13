"""Unified single-image inference for classification, colorization, and captioning."""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import torch
from PIL import Image

from src.data.augmentation import build_eval_transform
from src.training.run_training import build_model, select_device


def _load_caption_predictor():
    """Locate the caption inference callable exported by ``src.caption_inference``."""
    try:
        module = importlib.import_module("src.caption_inference")
    except ModuleNotFoundError as exc:
        if exc.name == "src.caption_inference":
            raise NotImplementedError(
                "Caption prediction requires src/caption_inference.py exporting "
                "predict_caption(...) or generate_caption(...)."
            ) from exc
        raise
    for attr in ("predict_caption", "generate_caption"):
        fn = getattr(module, attr, None)
        if callable(fn):
            return fn
    raise NotImplementedError(
        "src/caption_inference.py must expose a callable predict_caption(...) or generate_caption(...)."
    )


def _call_caption_predictor(
    predictor,
    *,
    image_path: Path,
    checkpoint_path: Path,
    vocab_path: Path | None,
    encoder_checkpoint: str | Path | None,
    beam_size: int,
    max_length: int | None,
    device: str,
):
    """Call the caption predictor using only the keyword arguments it accepts."""
    sig = inspect.signature(predictor)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    candidate_kwargs = {
        "image_path": image_path,
        "checkpoint_path": checkpoint_path,
        "checkpoint": checkpoint_path,
        "vocab_path": vocab_path,
        "vocab": vocab_path,
        "encoder_checkpoint": encoder_checkpoint,
        "beam_size": beam_size,
        "max_length": max_length,
        "device": device,
    }
    if accepts_var_kw:
        return predictor(
            image_path=image_path,
            checkpoint_path=checkpoint_path,
            vocab_path=vocab_path,
            encoder_checkpoint=encoder_checkpoint,
            beam_size=beam_size,
            max_length=max_length,
            device=device,
        )

    kwargs = {}
    for name in params:
        if name in candidate_kwargs and candidate_kwargs[name] is not None:
            kwargs[name] = candidate_kwargs[name]
    return predictor(**kwargs)


def predict_image(
    image_path,
    task: str = "classification",
    checkpoint_path=None,
    device: str = "auto",
    model_config=None,
    *,
    output_path: str | Path | None = None,
    vocab_path: str | Path | None = None,
    encoder_checkpoint: str | Path | None = None,
    beam_size: int = 3,
    max_length: int | None = None,
):
    """Run single-image prediction for classification, colorization, or captioning."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if checkpoint_path is None:
        raise ValueError("checkpoint_path is required; choose a trial checkpoint explicitly.")
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if task == "classification":
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        metadata = checkpoint.get("metadata", {})
        resolved_model_config = metadata.get("model_config") or model_config
        if not resolved_model_config:
            raise ValueError("Checkpoint has no model metadata; provide model_config explicitly.")
        model = build_model(resolved_model_config)
        model.load_state_dict(checkpoint["model_state_dict"])
        target_device = select_device(device)
        model.to(target_device).eval()
        transform = build_eval_transform(image_size=metadata.get("image_size", 224))
        with Image.open(image_path) as image:
            image_tensor = transform(image.convert("RGB")).unsqueeze(0).to(target_device)
        with torch.inference_mode():
            probabilities = torch.softmax(model(image_tensor), dim=1)
            confidence, predicted_class = probabilities.max(dim=1)
        return {
            "class_id": predicted_class.item(),
            "confidence": confidence.item(),
            "checkpoint": str(checkpoint_path),
            "device": str(target_device),
        }

    if task == "colorization":
        from src.training.train_colorization import colorize_image

        resolved_output = Path(output_path) if output_path is not None else Path("outputs/colorization/colorized.png")
        array = colorize_image(
            image_path=image_path,
            checkpoint=checkpoint_path,
            output_path=resolved_output,
            device=device,
        )
        return {
            "task": "colorization",
            "output_path": str(resolved_output),
            "shape": list(array.shape),
            "checkpoint": str(checkpoint_path),
            "device": str(select_device(device)),
        }

    if task == "caption":
        resolved_vocab = Path(vocab_path) if vocab_path is not None else Path("outputs/captions/vocab.json")
        if vocab_path is not None and not resolved_vocab.is_file():
            raise FileNotFoundError(f"Vocabulary file not found: {resolved_vocab}")
        predictor = _load_caption_predictor()
        raw = _call_caption_predictor(
            predictor,
            image_path=image_path,
            checkpoint_path=checkpoint_path,
            vocab_path=resolved_vocab if resolved_vocab.is_file() else None,
            encoder_checkpoint=encoder_checkpoint,
            beam_size=beam_size,
            max_length=max_length,
            device=device,
        )
        if isinstance(raw, str):
            return {
                "task": "caption",
                "caption": raw,
                "checkpoint": str(checkpoint_path),
                "device": str(select_device(device)),
            }
        if isinstance(raw, dict):
            result = dict(raw)
            result.setdefault("task", "caption")
            result.setdefault("checkpoint", str(checkpoint_path))
            result.setdefault("device", str(select_device(device)))
            return result
        raise TypeError(f"Caption predictor returned unsupported type: {type(raw)!r}")

    raise ValueError(f"Unsupported task {task!r}; expected classification, colorization, or caption.")
