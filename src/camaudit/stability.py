"""Explanation stability under input perturbations.

The key design choices:

1. The explained class is **fixed** from the original image, so a map is
   never compared against an explanation of a different class.
2. Geometric transforms are evaluated for **equivariance** (map is warped
   back before comparison); photometric ones for **invariance**.
3. Prediction flips are reported alongside, because an explanation that
   "changes" when the prediction itself changed is a different finding.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence
import warnings

import numpy as np

from .similarity import METRICS
from .transforms import Transform

ExplainFn = Callable[[np.ndarray, Optional[np.ndarray]], np.ndarray]
PredictFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class StabilityResult:
    """``scores[transform_name][metric]`` -> per-image array of length N."""

    scores: dict = field(default_factory=dict)
    flips: dict = field(default_factory=dict)
    geometric: dict = field(default_factory=dict)
    targets: Optional[np.ndarray] = None

    def summary(self, groups=None, n_boot: int = 2000, seed: int = 0) -> list[dict]:
        """One row per (transform, metric) with mean and bootstrap 95% CI.
        Pass ``groups`` (e.g. lesion IDs) for a cluster bootstrap."""
        from .stats import bootstrap_ci

        rows = []
        for t, metrics in self.scores.items():
            for m, vals in metrics.items():
                point, lo, hi = bootstrap_ci(vals, groups=groups, n_boot=n_boot, seed=seed)
                rows.append({
                    "transform": t,
                    "family": "geometric" if self.geometric[t] else "photometric",
                    "metric": m, "mean": point, "ci_low": lo, "ci_high": hi,
                    "flip_rate": float(np.mean(self.flips[t])) if t in self.flips else float("nan"),
                })
        return rows


def evaluate_stability(
    explain_fn: ExplainFn,
    images: np.ndarray,
    transforms: Sequence[Transform],
    targets: Optional[np.ndarray] = None,
    predict_fn: Optional[PredictFn] = None,
    metrics: Sequence[str] = ("ssim", "spearman", "cosine"),
    batch_size: int = 32,
) -> StabilityResult:
    """Compare saliency on each image with saliency on its perturbed versions.

    Parameters
    ----------
    explain_fn : ``f(images[N,H,W,C], targets[N] | None) -> maps[N,H,W]``.
        Maps must be at input resolution.
    predict_fn : ``f(images) -> probabilities[N,K]``. Used to pick targets
        (if not given) and to measure prediction flip rate.
    """
    images = np.asarray(images, dtype=np.float32)
    n, h, w = images.shape[:3]
    unknown = set(metrics) - set(METRICS)
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}")

    base_pred = None
    if predict_fn is not None:
        base_pred = _batched(predict_fn, images, batch_size).argmax(axis=1)
    if targets is None:
        if base_pred is None:
            warnings.warn("No targets and no predict_fn: explain_fn chooses the class "
                          "per image, which may differ between original and perturbed inputs.")
        targets = base_pred
    targets = None if targets is None else np.asarray(targets)

    base_maps = _explain_batched(explain_fn, images, targets, batch_size)
    _check_maps(base_maps, n, h, w)

    result = StabilityResult(targets=targets)
    for t in transforms:
        transformed = np.stack([t.apply(img) for img in images]).astype(np.float32)
        maps = _explain_batched(explain_fn, transformed, targets, batch_size)
        _check_maps(maps, n, h, w)
        valid = t.valid_region((h, w))
        per_metric = {m: np.empty(n) for m in metrics}
        for i in range(n):
            back = t.invert_map(maps[i])
            for m in metrics:
                per_metric[m][i] = METRICS[m](base_maps[i], back, mask=valid)
        result.scores[t.name] = per_metric
        result.geometric[t.name] = t.geometric
        if predict_fn is not None:
            new_pred = _batched(predict_fn, transformed, batch_size).argmax(axis=1)
            result.flips[t.name] = new_pred != base_pred
    return result


# --------------------------------------------------------------------------- #
def _batched(fn, x, bs):
    return np.concatenate([np.asarray(fn(x[i:i + bs])) for i in range(0, len(x), bs)])


def _explain_batched(fn, x, targets, bs):
    out = []
    for i in range(0, len(x), bs):
        tg = None if targets is None else targets[i:i + bs]
        out.append(np.asarray(fn(x[i:i + bs], tg), dtype=np.float32))
    return np.concatenate(out)


def _check_maps(maps, n, h, w):
    if maps.shape != (n, h, w):
        raise ValueError(f"explain_fn must return maps of shape {(n, h, w)}, got {maps.shape}. "
                         "Upsample CAMs to input resolution.")
