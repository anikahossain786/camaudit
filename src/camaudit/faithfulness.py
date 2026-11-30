"""Deletion / insertion faithfulness (Petsiuk et al., RISE, BMVC 2018).

* **Deletion**: remove the most salient pixels first; a faithful map makes
  the target probability drop quickly -> *lower* AUC is better.
* **Insertion**: start from a baseline and restore the most salient pixels
  first -> *higher* AUC is better.

Always compare against the random / centre baselines in
:mod:`camaudit.baselines`; absolute AUCs are hard to interpret alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Union

import numpy as np
from scipy import ndimage

Baseline = Union[str, float, Callable[[np.ndarray], np.ndarray]]


@dataclass
class FaithfulnessResult:
    deletion_auc: np.ndarray
    insertion_auc: np.ndarray
    fractions: np.ndarray
    deletion_curves: np.ndarray
    insertion_curves: np.ndarray


def make_baseline(image: np.ndarray, baseline: Baseline = "blur", sigma: float = 10.0) -> np.ndarray:
    if callable(baseline):
        return np.asarray(baseline(image), np.float32)
    if baseline == "blur":
        return ndimage.gaussian_filter(image, sigma=(sigma, sigma, 0)).astype(np.float32)
    if baseline == "mean":
        return np.broadcast_to(image.mean(axis=(0, 1), keepdims=True), image.shape).astype(np.float32)
    if isinstance(baseline, (int, float)):
        return np.full_like(image, float(baseline), dtype=np.float32)
    raise ValueError(f"Unknown baseline: {baseline!r}")


def evaluate_faithfulness(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    images: np.ndarray,
    maps: np.ndarray,
    targets: np.ndarray,
    n_steps: int = 20,
    baseline: Baseline = "blur",
) -> FaithfulnessResult:
    """Deletion and insertion AUCs for each image (N)."""
    images = np.asarray(images, np.float32)
    maps = np.asarray(maps, np.float32)
    targets = np.asarray(targets, int)
    n, h, w = images.shape[:3]
    fractions = np.linspace(0.0, 1.0, n_steps + 1)
    del_curves = np.empty((n, n_steps + 1))
    ins_curves = np.empty((n, n_steps + 1))

    for i in range(n):
        img, base = images[i], make_baseline(images[i], baseline)
        order = np.argsort(-maps[i].ravel(), kind="stable")
        del_batch, ins_batch = [], []
        for f in fractions:
            k = int(round(f * h * w))
            sel = np.zeros(h * w, bool)
            sel[order[:k]] = True
            sel = sel.reshape(h, w)[..., None]
            del_batch.append(np.where(sel, base, img))
            ins_batch.append(np.where(sel, img, base))
        probs = np.asarray(predict_fn(np.stack(del_batch + ins_batch)))
        p = probs[:, targets[i]]
        del_curves[i], ins_curves[i] = p[: n_steps + 1], p[n_steps + 1:]

    return FaithfulnessResult(
        deletion_auc=np.trapezoid(del_curves, fractions, axis=1),
        insertion_auc=np.trapezoid(ins_curves, fractions, axis=1),
        fractions=fractions, deletion_curves=del_curves, insertion_curves=ins_curves,
    )
