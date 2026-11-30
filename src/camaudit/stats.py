"""Statistics for honest reporting: (cluster) bootstrap CIs, paired
comparisons and Holm correction.

Use ``groups`` (e.g. lesion IDs in HAM10000, patient IDs elsewhere) when
several images share a source, otherwise CIs will be too narrow.
"""
from __future__ import annotations

import numpy as np


def _group_index(n, groups):
    if groups is None:
        return [np.array([i]) for i in range(n)]
    groups = np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    return [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]


def _resample(index, rng):
    picks = rng.integers(0, len(index), len(index))
    return np.concatenate([index[p] for p in picks])


def bootstrap_ci(values, groups=None, n_boot: int = 2000, ci: float = 0.95,
                 stat=np.nanmean, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and percentile CI, resampling whole groups if given."""
    values = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    index = _group_index(len(values), groups)
    boots = np.array([stat(values[_resample(index, rng)]) for _ in range(n_boot)])
    a = (1 - ci) / 2
    return float(stat(values)), float(np.nanquantile(boots, a)), float(np.nanquantile(boots, 1 - a))


def paired_bootstrap_diff(a, b, groups=None, n_boot: int = 5000, ci: float = 0.95,
                          seed: int = 0) -> dict:
    """Mean of (a - b) for paired per-image scores, with CI and an
    approximate two-sided bootstrap p-value."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise ValueError("a and b must be paired (same shape)")
    d = a - b
    rng = np.random.default_rng(seed)
    index = _group_index(len(d), groups)
    boots = np.array([np.nanmean(d[_resample(index, rng)]) for _ in range(n_boot)])
    alpha = (1 - ci) / 2
    p = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))
    return {"diff": float(np.nanmean(d)),
            "ci_low": float(np.nanquantile(boots, alpha)),
            "ci_high": float(np.nanquantile(boots, 1 - alpha)),
            "p_value": float(min(1.0, max(p, 1 / n_boot)))}


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvalues, np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj
