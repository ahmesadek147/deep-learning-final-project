"""Rules shared by every Milestone 2 final test-set evaluation.

Course rule (CSE 485/488, "Setting Hyperparameters", Idea #3): split the data
into train, validation and test; choose everything on validation and touch the
test set only once, at the very end. This module turns that rule into code:

- ``claim_test_run`` refuses to evaluate into a folder that already holds a
  result, so a second test run (and choosing between runs on test) needs an
  explicit ``force=True``.
- ``describe_checkpoint`` records exactly which weights were evaluated
  (SHA-256 and the validation score that selected them), so every number in
  the report can be traced back to one file.
- ``paired_bootstrap`` compares two methods on the *same* test images and
  gives a 95% confidence interval, so "our model beats the baseline" is a
  measured claim and not a guess from two averages.
- ``write_results_table`` collects every ``*.json`` result in a folder into one
  Markdown table for the report.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

RESULT_FILE = "metrics.json"


class TestSetAlreadyUsed(RuntimeError):
    """Raised when a final result already exists and ``force`` was not given."""

    __test__ = False  # not a pytest test class, despite the name


def claim_test_run(output_dir: str | Path, result_file: str = RESULT_FILE, force: bool = False) -> Path:
    """Create ``output_dir`` and make sure no final result is overwritten by accident.

    ``force=True`` is meant only for re-running after a crash or a bug fix in
    the evaluation code itself, never for trying another checkpoint on test.
    """
    output_dir = Path(output_dir)
    existing = output_dir / result_file
    if existing.is_file() and not force:
        raise TestSetAlreadyUsed(
            f"{existing} already exists: the test set has been used for this result. "
            "Models are chosen on validation, and the test set is evaluated once. "
            "Pass --force only to repeat a run that crashed or had an evaluation bug."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def sha256_of(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_checkpoint(path: str | Path, payload: dict) -> dict:
    """Identity of the evaluated weights: file, hash, epoch and validation scores."""
    return {
        "path": str(path),
        "sha256": sha256_of(path),
        "epoch": payload.get("epoch"),
        "validation_scores_at_selection": payload.get("scores"),
    }


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def paired_bootstrap(values_a: Sequence[float], values_b: Sequence[float], higher_is_better: bool = True,
                     n_resamples: int = 2000, seed: int = 0) -> dict:
    """Mean of (a - b) over the same images, with a 95% bootstrap confidence interval.

    Resampling whole images keeps the pairing: an easy image is easy for both
    methods, so the interval reflects the difference, not the image difficulty.
    ``a_better_fraction`` is the share of images on which ``a`` scores better
    (higher, or lower for error metrics such as MAE).
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("Paired scores must be two 1-D arrays of the same, non-zero length.")
    diff = a - b
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, size=(n_resamples, diff.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mean_difference": float(diff.mean()),
        "ci95": [float(low), float(high)],
        "a_better_fraction": float((diff > 0).mean() if higher_is_better else (diff < 0).mean()),
        "n_images": int(diff.size),
    }


def save_json(payload: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return path


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot write {type(value).__name__} to JSON")


def write_results_table(output_dir: str | Path, metric_names: Sequence[str],
                        title: str, higher_is_better: dict[str, bool]) -> Path:
    """Merge the ``methods`` of every result JSON in ``output_dir`` into ``results_table.md``."""
    output_dir = Path(output_dir)
    rows: list[tuple[str, str, dict]] = []
    for path in sorted(output_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for name, scores in (payload.get("methods") or {}).items():
            rows.append((name, scores.get("kind", ""), scores))
    arrows = {m: ("↑" if higher_is_better.get(m, True) else "↓") for m in metric_names}
    lines = [f"# {title}", "",
             "| Method | Kind | " + " | ".join(f"{m} {arrows[m]}" for m in metric_names) + " |",
             "|---|---|" + "---|" * len(metric_names)]
    for name, kind, scores in rows:
        cells = [_format(scores.get(m)) for m in metric_names]
        lines.append(f"| {name} | {kind} | " + " | ".join(cells) + " |")
    table = output_dir / "results_table.md"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def _format(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return f"{value:.4f}" if isinstance(value, float) else str(value)
