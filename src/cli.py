"""Unified command-line entry point for classification, colorization, and captioning.

Examples::

    # Classification (Milestone 1)
    python -m src.cli train --task classification --config configs/experiment.yaml
    python -m src.cli predict --task classification --image bird.jpg --checkpoint best_model.pth

    # Image Colorization (Milestone 2, Task 2.1)
    python -m src.cli train --task colorization --config configs/colorization.yaml
    python -m src.cli predict --task colorization --image bird.jpg --checkpoint best_model.pth --output out.png

    # Image Captioning (Milestone 2, Task 2.2)
    python -m src.cli train --task caption --config configs/caption.yaml
    python -m src.cli predict --task caption --image bird.jpg --checkpoint best_model.pth

    # Final test evaluation of a validation-selected checkpoint (once per model)
    python -m src.cli evaluate --task colorization --config configs/colorization_finetune.yaml --checkpoint best_model.pth
    python -m src.cli evaluate --task caption --config configs/caption.yaml --checkpoint best_model.pth --beam-size 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.evaluation import run_final_evaluation
from src.predict import predict_image
from src.training.experiment_config import EXPERIMENTS, load_experiment_config
from src.training.run_training import run_training
from src.training.search import run_search

DEFAULT_CONFIGS = {
    "classification": Path("configs/experiment.yaml"),
    "colorization": Path("configs/colorization.yaml"),
    "caption": Path("configs/caption.yaml"),
}
# Each task writes its final test results to its own folder, so no task can overwrite another's.
DEFAULT_EVALUATION_DIRS = {
    "classification": Path("outputs/evaluation"),
    "colorization": Path("outputs/evaluation/colorization"),
    "caption": Path("outputs/evaluation/caption"),
}


def load_part_configs(path: Path, part: str) -> list[tuple[str, dict]]:
    """Load one or both parts from the single shared experiment YAML."""
    parts = EXPERIMENTS if part == "both" else (part,)
    return [(name, load_experiment_config(path, name)) for name in parts]


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merged[key] = _deep_merge(base[key], value)
        else:
            merged[key] = value
    return merged


def load_caption_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load ``configs/caption.yaml`` and merge CLI overrides."""
    config: dict = {}
    if path is not None:
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return _deep_merge(config, overrides or {})


def _build_m2_overrides(args: argparse.Namespace) -> dict:
    """Translate shared Milestone 2 CLI flags into a nested config override dict."""
    overrides: dict = {}
    if args.device is not None:
        overrides["device"] = args.device
    if args.encoder_checkpoint is not None:
        overrides.setdefault("encoder", {})["checkpoint"] = args.encoder_checkpoint
    if args.checkpoint_dir is not None:
        overrides.setdefault("checkpoint", {})["dir"] = args.checkpoint_dir
    if args.run_name is not None:
        overrides.setdefault("checkpoint", {})["run_name"] = args.run_name
    if args.tracking_uri is not None:
        overrides.setdefault("mlflow", {})["tracking_uri"] = args.tracking_uri
    if args.epochs is not None:
        overrides.setdefault("training", {})["epochs"] = args.epochs
    if args.unfreeze_epoch is not None:
        overrides.setdefault("training", {})["unfreeze_epoch"] = args.unfreeze_epoch
    if args.max_train_samples is not None:
        overrides.setdefault("data", {})["max_train_samples"] = args.max_train_samples
    if args.max_val_samples is not None:
        overrides.setdefault("data", {})["max_val_samples"] = args.max_val_samples
    if args.split_manifest is not None:
        overrides.setdefault("data", {})["split_manifest"] = str(args.split_manifest)
    if args.eval_resize is not None:
        overrides.setdefault("data", {})["eval_resize"] = args.eval_resize
    if args.features_dir is not None:
        overrides.setdefault("data", {})["features_dir"] = args.features_dir
    if args.vocab_override is not None:
        overrides.setdefault("data", {})["vocab_path"] = str(args.vocab_override)
    if args.max_length is not None:
        overrides.setdefault("data", {})["max_length"] = args.max_length
    if args.beam_size_override is not None:
        overrides.setdefault("training", {})["beam_size"] = args.beam_size_override
    return overrides


def run_colorization_training(config: dict, resume: bool = False) -> dict:
    """Thin hook delegating colorization training to ``src.training.train_colorization``."""
    from src.training.train_colorization import train_colorization

    return train_colorization(config, resume=resume)


def run_caption_training(config: dict, resume: bool = False):
    """Thin hook delegating caption training to ``src.training.train_caption``."""
    from src.training.train_caption import train_caption

    return train_caption(config, resume=resume)


def run_m2_evaluation(task: str, args: argparse.Namespace) -> dict:
    """Evaluate a Milestone 2 checkpoint on the official test split (or on 'val' to test the pipeline)."""
    config_path = args.config or DEFAULT_CONFIGS[task]
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    output_dir = args.output_dir or DEFAULT_EVALUATION_DIRS[task]
    common = {"checkpoint": args.checkpoint, "output_dir": output_dir, "device": args.device or "auto",
              "force": args.force, "max_samples": args.max_eval_samples, "split": args.eval_split}
    if task == "colorization":
        from src.evaluate_colorization import evaluate_colorization

        return evaluate_colorization(config, **common)
    from src.evaluate_caption import evaluate_caption

    if args.features_dir is not None:
        config.setdefault("data", {})["features_dir"] = args.features_dir
    from src.evaluate_caption import decoding_arguments

    def refuse(message: str):
        raise ValueError(message)

    args.beam_size = args.beam_size_override
    return evaluate_caption(config, vocab_path=args.vocab_override, **decoding_arguments(args, refuse), **common)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deep Learning Final Project CLI")
    parser.add_argument("command", choices=["train", "search", "predict", "evaluate"])
    parser.add_argument(
        "--task",
        choices=["classification", "colorization", "caption"],
        default="classification",
    )
    parser.add_argument(
        "--part",
        choices=["p4", "p5", "both"],
        default=None,
        help="Classification experiment selection. Defaults to 'both' for train/search "
        "so 'train --task classification' runs as written.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML configuration file (defaults to configs/experiment.yaml, "
        "configs/colorization.yaml, or configs/caption.yaml based on --task).",
    )
    parser.add_argument("--image", type=str, help="Input image for prediction.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Trained checkpoint (best_model.pth) for predict or Milestone 2 evaluate.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/colorization/colorized.png"),
        help="Output image path for 'predict --task colorization'.",
    )
    parser.add_argument(
        "--vocab",
        dest="vocab_override",
        type=Path,
        default=None,
        help="Vocabulary JSON for captioning (defaults to outputs/captions/vocab.json).",
    )
    parser.add_argument(
        "--beam-size",
        dest="beam_size_override",
        type=int,
        default=None,
        help="Beam width for caption decoding (1 = greedy; default 3 for predict).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Maximum caption token length (including <start> and <end>).",
    )
    parser.add_argument("--length-penalty", type=float, default=None,
                        help="Caption beam-search length penalty for evaluate (default 0.7).")
    parser.add_argument("--no-repeat-ngram", type=int, default=None,
                        help="Caption n-gram blocking size for evaluate (default 0 = off).")
    parser.add_argument("--use-decoding-choice", action="store_true",
                        help="Caption evaluate: beam size, length penalty and n-gram blocking from "
                             "decoding_choice.json next to the checkpoint (chosen on validation).")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume Milestone 2 training from last.pth in the run directory.",
    )
    parser.add_argument(
        "--encoder-checkpoint",
        type=str,
        default=None,
        help="Override encoder.checkpoint (Milestone 1 best_model.pth).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Override checkpoint.dir (e.g. a Google Drive folder).",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Override checkpoint.run_name.")
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="Override mlflow.tracking_uri (e.g. a sqlite database on Drive).",
    )
    parser.add_argument(
        "--unfreeze-epoch",
        type=int,
        default=None,
        help="Override training.unfreeze_epoch for colorization fine-tuning.",
    )
    parser.add_argument(
        "--features-dir",
        type=str,
        default=None,
        help="Override data.features_dir for cached captioning encoder features.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device override ('auto', 'cpu', or 'cuda').",
    )
    parser.add_argument("--checkpoint-p4", type=Path, help="Best P4 checkpoint for final evaluation.")
    parser.add_argument("--checkpoint-p5", type=Path, help="Best P5 checkpoint for final evaluation.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Final evaluation output directory (default: outputs/evaluation for classification, "
        "outputs/evaluation/<task> for colorization and caption).",
    )
    parser.add_argument(
        "--eval-split",
        choices=["test", "val"],
        default="test",
        help="Milestone 2 evaluate: 'test' is the single final run; 'val' checks the pipeline "
        "on validation without touching the test set.",
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=None,
        help="Milestone 2 evaluate: only the first N images (pipeline checks with --eval-split val).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Milestone 2 evaluate: overwrite an existing test result. Only for re-running a crashed "
        "or buggy evaluation, never for trying another checkpoint on test.",
    )
    parser.add_argument(
        "--gradcam-dir",
        type=Path,
        default=Path("outputs/gradcam"),
        help="Grad-CAM output directory for P5 evaluation.",
    )
    parser.add_argument("--epochs", type=int, help="Override epochs for a direct smoke/train run.")
    parser.add_argument("--max-train-samples", type=int, help="Limit train samples for a smoke run.")
    parser.add_argument("--max-val-samples", type=int, help="Limit validation samples for a smoke run.")
    parser.add_argument(
        "--split-strategy",
        choices=["legacy_random", "stratified_group"],
        help="Explicit train/validation split strategy for classification training.",
    )
    parser.add_argument("--split-version", help="Version label for an explicit split manifest.")
    parser.add_argument("--split-manifest", type=Path, help="Validated train/validation split manifest.")
    parser.add_argument("--checkpoint-namespace", help="Separate checkpoint namespace for a training run.")
    parser.add_argument(
        "--eval-resize",
        choices=["squash", "center_crop"],
        help="Validation/test geometry. 'squash' reproduces the committed metrics; "
        "'center_crop' preserves aspect ratio and matches the training crop.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path = args.config if args.config is not None else DEFAULT_CONFIGS[args.task]

    # ------------------------------------------------------------------
    # PREDICT (classification, colorization, caption)
    # ------------------------------------------------------------------
    if args.command == "predict":
        if not args.image:
            parser.error("Prediction requires --image")
        if not Path(args.image).is_file():
            parser.error(f"Image not found: {args.image}")
        if args.checkpoint is None:
            parser.error("Prediction requires --checkpoint")
        if not Path(args.checkpoint).is_file():
            parser.error(f"Checkpoint not found: {args.checkpoint}")
        try:
            if args.task == "classification":
                result = predict_image(
                    image_path=args.image,
                    task="classification",
                    checkpoint_path=args.checkpoint,
                    device=args.device or "auto",
                )
                print(f"Predicted class: {result['class_id']} ({result['confidence'] * 100:.2f}%)")
            elif args.task == "colorization":
                result = predict_image(
                    image_path=args.image,
                    task="colorization",
                    checkpoint_path=args.checkpoint,
                    output_path=args.output,
                    device=args.device or "auto",
                )
                print(f"Saved colorized image to: {result['output_path']}")
            elif args.task == "caption":
                result = predict_image(
                    image_path=args.image,
                    task="caption",
                    checkpoint_path=args.checkpoint,
                    vocab_path=args.vocab_override,
                    encoder_checkpoint=args.encoder_checkpoint,
                    beam_size=args.beam_size_override if args.beam_size_override is not None else 3,
                    max_length=args.max_length,
                    device=args.device or "auto",
                )
                print(result["caption"])
        except (OSError, ValueError, RuntimeError, NotImplementedError) as error:
            parser.error(str(error))
        return

    # ------------------------------------------------------------------
    # EVALUATE (classification + hooks for Milestone 2 tasks)
    # ------------------------------------------------------------------
    if args.command == "evaluate":
        if args.task != "classification":
            if args.checkpoint is None:
                parser.error(f"Evaluation for --task {args.task} requires --checkpoint")
            if not Path(args.checkpoint).is_file():
                parser.error(f"Checkpoint not found: {args.checkpoint}")
            try:
                result = run_m2_evaluation(args.task, args)
                print(f"Results written to {result['output_dir']}")
            except (OSError, ValueError, RuntimeError) as error:
                parser.error(str(error))
            return
        if args.part not in {"p4", "p5", "both"}:
            parser.error("Evaluation requires --part p4, p5, or both")
        try:
            document_configs = load_part_configs(config_path, args.part)
            checkpoints = {}
            if args.part in {"p4", "both"}:
                if args.checkpoint_p4 is None:
                    parser.error("--checkpoint-p4 is required for p4 evaluation")
                checkpoints["p4"] = str(args.checkpoint_p4)
            if args.part in {"p5", "both"}:
                if args.checkpoint_p5 is None:
                    parser.error("--checkpoint-p5 is required for p5 evaluation")
                checkpoints["p5"] = str(args.checkpoint_p5)
            # Common settings are identical by construction; evaluate uses the
            # selected part's shared sections and does not tune on test data.
            config = document_configs[0][1]
            config["_mlflow_by_part"] = {name: value["mlflow"] for name, value in document_configs}
            if args.eval_resize is not None:
                config.setdefault("data", {})["eval_resize"] = args.eval_resize
            output_dir = args.output_dir or DEFAULT_EVALUATION_DIRS["classification"]
            print(run_final_evaluation(config, checkpoints, output_dir, args.gradcam_dir))
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        return

    # ------------------------------------------------------------------
    # TRAIN (colorization and caption — Milestone 2)
    # ------------------------------------------------------------------
    if args.task == "colorization":
        if args.command != "train":
            parser.error("Hyperparameter search is only configured for --task classification.")
        if args.epochs is not None and args.epochs < 1:
            parser.error("--epochs must be positive")
        try:
            from src.training.train_colorization import load_config as load_colorization_config

            config = load_colorization_config(config_path, _build_m2_overrides(args))
            if not config["encoder"].get("checkpoint") and not config["encoder"].get("imagenet"):
                parser.error(
                    "Set encoder.checkpoint (or --encoder-checkpoint) to the P5 best_model.pth; "
                    "training on a random encoder is not what Milestone 2 asks for."
                )
            summary = run_colorization_training(config, resume=args.resume)
            print(json.dumps(summary, indent=2))
        except (OSError, ValueError, RuntimeError, NotImplementedError) as error:
            parser.error(str(error))
        return

    if args.task == "caption":
        if args.command != "train":
            parser.error("Hyperparameter search is only configured for --task classification.")
        if args.epochs is not None and args.epochs < 1:
            parser.error("--epochs must be positive")
        try:
            config = load_caption_config(config_path, _build_m2_overrides(args))
            summary = run_caption_training(config, resume=args.resume)
            print(json.dumps(summary, indent=2) if isinstance(summary, dict) else summary)
        except (OSError, ValueError, RuntimeError, NotImplementedError) as error:
            parser.error(str(error))
        return

    # ------------------------------------------------------------------
    # TRAIN / SEARCH (classification — Milestone 1)
    # ------------------------------------------------------------------
    if args.part is None:
        # Both experiments share one YAML, so running every classification
        # experiment is the sensible default and keeps the command documented
        # in the project brief ("train --task classification") working.
        args.part = "both"
        print("No --part given; running both classification experiments (p4 and p5).")
    try:
        part_configs = load_part_configs(config_path, args.part)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for part, config in part_configs:
        if args.command == "search" and any(
            value is not None for value in (args.epochs, args.max_train_samples, args.max_val_samples)
        ):
            parser.error("--epochs and sample limits apply only to direct train smoke runs, not searches")
        if args.command == "train":
            if args.epochs is not None:
                if args.epochs < 1:
                    parser.error("--epochs must be positive")
                config["training"]["epochs"] = args.epochs
            if args.max_train_samples is not None:
                config.setdefault("data", {})["max_train_samples"] = args.max_train_samples
            if args.max_val_samples is not None:
                config.setdefault("data", {})["max_val_samples"] = args.max_val_samples
            if args.split_strategy is not None:
                config.setdefault("data", {})["split_strategy"] = args.split_strategy
            if args.split_version is not None:
                config.setdefault("data", {})["split_version"] = args.split_version
            if args.split_manifest is not None:
                config.setdefault("data", {})["split_manifest"] = str(args.split_manifest)
            if args.checkpoint_namespace is not None:
                config.setdefault("checkpoint", {})["namespace"] = args.checkpoint_namespace
        if args.eval_resize is not None:
            config.setdefault("data", {})["eval_resize"] = args.eval_resize
        if args.command == "train":
            print({part: run_training(config)})
        else:
            print({part: run_search(config, strategy="grid" if part == "p4" else "random")})


if __name__ == "__main__":
    main()
