import numpy as np
import pytest

import camaudit as ca


def blob_images(n=6, h=48, w=48, seed=0):
    """Images with one bright blob each; the 'true' evidence is the blob."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    imgs, masks = [], []
    for _ in range(n):
        cy, cx = rng.integers(14, h - 14), rng.integers(14, w - 14)
        g = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 4.0 ** 2)))
        imgs.append(np.repeat(g[..., None], 3, axis=2))
        masks.append(g > 0.3)
    return np.stack(imgs).astype(np.float32), np.stack(masks)


def intensity_explainer(images, targets=None):
    return np.asarray(images).mean(axis=-1)


def toy_predict(images):
    """P(class 1) rises with total bright mass."""
    s = np.asarray(images).mean(axis=-1).sum(axis=(1, 2))
    p1 = 1 / (1 + np.exp(-(s - 10) / 5))
    return np.stack([1 - p1, p1], axis=1)


def test_geometric_roundtrip_is_equivariant():
    x, _ = blob_images()
    res = ca.evaluate_stability(intensity_explainer, x,
                                [ca.Rotate(15), ca.Translate(5, -3), ca.HorizontalFlip()],
                                targets=np.ones(len(x), int))
    for t, m in res.scores.items():
        assert np.nanmean(m["spearman"]) > 0.95, t
        assert res.geometric[t]


def test_random_explainer_is_unstable():
    x, _ = blob_images()
    res = ca.evaluate_stability(ca.random_explainer(1), x, [ca.Rotate(10)],
                                targets=np.ones(len(x), int))
    assert abs(np.nanmean(res.scores["rotate_10"]["spearman"])) < 0.1


def test_centre_gaussian_is_trivially_stable():
    x, _ = blob_images()
    res = ca.evaluate_stability(ca.centre_gaussian_explainer(), x, [ca.Brightness(0.1)],
                                targets=np.ones(len(x), int))
    assert np.nanmean(res.scores["brightness_+0.1"]["ssim"]) > 0.99


def test_flip_rate_and_summary():
    x, _ = blob_images()
    res = ca.evaluate_stability(intensity_explainer, x, [ca.Brightness(0.5)],
                                predict_fn=toy_predict)
    rows = res.summary(n_boot=200)
    assert rows and {"mean", "ci_low", "ci_high", "flip_rate"} <= rows[0].keys()
    assert rows[0]["ci_low"] <= rows[0]["mean"] <= rows[0]["ci_high"]


def test_bad_map_shape_raises():
    x, _ = blob_images()
    with pytest.raises(ValueError):
        ca.evaluate_stability(lambda im, t: np.zeros((len(im), 7, 7)), x, [ca.Rotate(5)],
                              targets=np.zeros(len(x), int))


def test_faithful_map_beats_random():
    x, _ = blob_images()
    tg = np.ones(len(x), int)
    good = ca.evaluate_faithfulness(toy_predict, x, intensity_explainer(x), tg, baseline=0.0)
    rand = ca.evaluate_faithfulness(toy_predict, x, ca.random_explainer(0)(x), tg, baseline=0.0)
    assert good.deletion_auc.mean() < rand.deletion_auc.mean()
    assert good.insertion_auc.mean() > rand.insertion_auc.mean()


def test_localization_perfect_vs_random():
    x, masks = blob_images()
    good = ca.evaluate_localization(intensity_explainer(x), masks)
    rand = ca.evaluate_localization(ca.random_explainer(0)(x), masks)
    assert good["pointing_game"].mean() == 1.0
    assert good["auroc"].mean() > 0.99 > rand["auroc"].mean() + 0.3


def test_stats():
    rng = np.random.default_rng(0)
    a = rng.normal(0.5, 0.1, 200)
    b = a - 0.05 + rng.normal(0, 0.01, 200)
    out = ca.paired_bootstrap_diff(a, b, n_boot=1000)
    assert out["ci_low"] > 0 and out["p_value"] < 0.01
    groups = np.repeat(np.arange(50), 4)
    p, lo, hi = ca.bootstrap_ci(a, groups=groups, n_boot=500)
    assert lo < p < hi
    np.testing.assert_allclose(ca.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
