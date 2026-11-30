"""Agreement between saliency maps and ground-truth masks (e.g. lesion
segmentations). Use as a *separate* analysis: plausibility (does the map
overlap the lesion?) is not the same as faithfulness (does the model use it?).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score


def energy_ratio(saliency, mask) -> float:
    """Share of positive saliency mass inside the mask."""
    s = np.clip(np.asarray(saliency, np.float64), 0, None)
    total = s.sum()
    return float(s[mask.astype(bool)].sum() / total) if total > 0 else float("nan")


def pointing_game(saliency, mask, tolerance: int = 0) -> bool:
    """Is the saliency maximum inside the (optionally dilated) mask?"""
    m = mask.astype(bool)
    if tolerance > 0:
        m = ndimage.binary_dilation(m, iterations=tolerance)
    idx = np.unravel_index(np.argmax(saliency), saliency.shape)
    return bool(m[idx])


def pixel_auroc(saliency, mask) -> float:
    y = mask.astype(bool).ravel()
    if y.all() or not y.any():
        return float("nan")
    return float(roc_auc_score(y, np.asarray(saliency).ravel()))


def pixel_auprc(saliency, mask) -> float:
    y = mask.astype(bool).ravel()
    if not y.any():
        return float("nan")
    return float(average_precision_score(y, np.asarray(saliency).ravel()))


def iou_at_topk(saliency, mask, k: float | None = None) -> float:
    """IoU between the mask and the top-``k`` fraction of salient pixels.
    By default ``k`` equals the mask's own area fraction."""
    m = mask.astype(bool)
    k = m.mean() if k is None else k
    n = max(1, int(round(k * m.size)))
    top = np.zeros(m.size, bool)
    top[np.argsort(-np.asarray(saliency).ravel(), kind="stable")[:n]] = True
    top = top.reshape(m.shape)
    union = (top | m).sum()
    return float((top & m).sum() / union) if union else float("nan")


def evaluate_localization(maps, masks, tolerance: int = 0) -> dict[str, np.ndarray]:
    maps, masks = np.asarray(maps), np.asarray(masks)
    out = {k: np.empty(len(maps)) for k in
           ("energy_ratio", "pointing_game", "auroc", "auprc", "iou")}
    for i, (s, m) in enumerate(zip(maps, masks)):
        out["energy_ratio"][i] = energy_ratio(s, m)
        out["pointing_game"][i] = pointing_game(s, m, tolerance)
        out["auroc"][i] = pixel_auroc(s, m)
        out["auprc"][i] = pixel_auprc(s, m)
        out["iou"][i] = iou_at_topk(s, m)
    return out
