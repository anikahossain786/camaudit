"""Model-independent reference explainers.

These answer "is my explainer better than something that ignores the model?"
Note that a centred Gaussian is perfectly invariant to photometric changes
and nearly so to rotation about the centre: high stability alone is
therefore *not* evidence of a good explanation.
"""
from __future__ import annotations

import numpy as np


def random_explainer(seed: int = 0):
    rng = np.random.default_rng(seed)

    def explain(images, targets=None):
        n, h, w = np.asarray(images).shape[:3]
        return rng.random((n, h, w)).astype(np.float32)

    return explain


def centre_gaussian_explainer(sigma_frac: float = 0.25):
    def explain(images, targets=None):
        n, h, w = np.asarray(images).shape[:3]
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = (h - 1) / 2, (w - 1) / 2
        g = np.exp(-(((yy - cy) / (sigma_frac * h)) ** 2 + ((xx - cx) / (sigma_frac * w)) ** 2) / 2)
        return np.broadcast_to(g, (n, h, w)).astype(np.float32)

    return explain
