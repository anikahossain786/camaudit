"""Similarity measures between two saliency maps (``H x W``), optionally
restricted to a boolean ``mask`` of valid pixels."""
from __future__ import annotations

import numpy as np
from scipy import stats
from skimage.metrics import structural_similarity


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _flat(a, b, mask):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if mask is None:
        return a.ravel(), b.ravel()
    return a[mask], b[mask]


def spearman(a, b, mask=None) -> float:
    """Rank correlation of pixel importances. NaN if either map is constant."""
    x, y = _flat(a, b, mask)
    if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def cosine(a, b, mask=None) -> float:
    x, y = _flat(a, b, mask)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / denom) if denom > 1e-12 else float("nan")


def ssim(a, b, mask=None) -> float:
    """SSIM between min-max normalised maps, averaged over ``mask``."""
    a, b = _normalise(a), _normalise(b)
    _, smap = structural_similarity(a, b, data_range=1.0, full=True)
    return float(smap[mask].mean() if mask is not None else smap.mean())


def topk_iou(a, b, k: float = 0.1, mask=None) -> float:
    """IoU of the top-``k`` fraction of pixels in each map."""
    x, y = _flat(a, b, mask)
    n = max(1, int(round(k * x.size)))
    top_x = np.zeros(x.size, bool)
    top_y = np.zeros(y.size, bool)
    top_x[np.argsort(-x, kind="stable")[:n]] = True
    top_y[np.argsort(-y, kind="stable")[:n]] = True
    return float((top_x & top_y).sum() / (top_x | top_y).sum())


METRICS = {"ssim": ssim, "spearman": spearman, "cosine": cosine, "topk_iou": topk_iou}
