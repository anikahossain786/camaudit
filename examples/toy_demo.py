"""Runs in seconds with no deep-learning framework: compares an
'intensity' explainer with random and centre-Gaussian baselines."""
import numpy as np
import camaudit as ca

rng = np.random.default_rng(0)
h = w = 64
yy, xx = np.mgrid[0:h, 0:w]
images, masks = [], []
for _ in range(40):
    cy, cx = rng.integers(16, h - 16, size=2)
    g = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 5.0 ** 2)))
    images.append(np.repeat(g[..., None], 3, 2) + rng.normal(0, 0.02, (h, w, 3)))
    masks.append(g > 0.3)
images, masks = np.clip(np.stack(images), 0, 1).astype(np.float32), np.stack(masks)
targets = np.ones(len(images), int)

explainers = {
    "intensity": lambda x, t=None: np.asarray(x).mean(-1),
    "random": ca.random_explainer(0),
    "centre_gaussian": ca.centre_gaussian_explainer(),
}
suite = [ca.Rotate(15), ca.Translate(6, 6), ca.Brightness(0.1), ca.GaussianNoise(0.03)]

for name, fn in explainers.items():
    res = ca.evaluate_stability(fn, images, suite, targets=targets, metrics=("spearman",))
    loc = ca.evaluate_localization(fn(images), masks)
    print(f"\n== {name} ==  pointing game {loc['pointing_game'].mean():.2f} | "
          f"pixel AUROC {np.nanmean(loc['auroc']):.2f}")
    for row in res.summary(n_boot=500):
        print(f"  {row['transform']:<18} {row['family']:<11} spearman "
              f"{row['mean']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]")
