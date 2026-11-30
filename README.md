# camaudit

**Is your Grad-CAM telling the truth?** A lightweight toolkit to audit saliency
explanations along three separate axes, with honest statistics.

| Axis             | Question                                                   | What camaudit measures                                                                                                                 |
| ---------------- | ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| **Stability**    | Does the explanation survive harmless input changes?       | SSIM, Spearman, cosine, top-k IoU under geometric (equivariance) and photometric (invariance) perturbations, plus prediction flip rate |
| **Faithfulness** | Does the highlighted region actually drive the prediction? | Deletion / insertion AUC (Petsiuk et al., 2018)                                                                                        |
| **Localisation** | Does it overlap the expert-annotated region?               | Energy ratio, pointing game, pixel AUROC / AUPRC, IoU                                                                                  |

Every number comes with a bootstrap confidence interval. Bootstrapping can be
**clustered** (for example by lesion or patient ID), and paired comparisons
with Holm correction are included.

## Why it exists

I built this while studying how class-imbalance strategies affect Grad-CAM
reliability in skin-lesion classification (HAM10000). Three pitfalls kept
coming up:

1. **Comparing rotated maps naively.** When an image is rotated, a good map
   _should_ rotate too. camaudit warps the map back before comparing and
   ignores pixels that leave the frame.
2. **"Stable" ≠ "good".** A fixed Gaussian blob in the image centre ignores
   the model completely, yet it is perfectly stable (see the demo below).
   Always report model-independent baselines.
3. **Overconfident CIs.** Several images of the same lesion are not
   independent samples. Use `groups=lesion_ids`.

## Install

```bash
git clone https://github.com/anikahossain786/camaudit && cd camaudit
pip install -e ".[dev]"          # core: numpy, scipy, scikit-image, scikit-learn
pip install -e ".[keras]"        # optional Grad-CAM adapter for tf.keras
```

## Quick start

```python
import camaudit as ca
from camaudit.adapters.keras import make_keras_gradcam

explain_fn, predict_fn = make_keras_gradcam(model, layer_name="top_conv")  # EfficientNetB0

stab = ca.evaluate_stability(explain_fn, x_test, ca.default_suite(value_range=(0, 255)),
                             predict_fn=predict_fn)
for row in stab.summary(groups=lesion_ids):
    print(row)          # transform, family, metric, mean, ci_low, ci_high, flip_rate

maps  = explain_fn(x_test, stab.targets)
faith = ca.evaluate_faithfulness(predict_fn, x_test, maps, stab.targets)
loc   = ca.evaluate_localization(maps, lesion_masks)
```

Any explainer works if you wrap it as
`explain_fn(images[N,H,W,C], targets[N]) -> maps[N,H,W]`.
The core library has no dependency on a deep-learning framework.

## Demo (no GPU, runs in seconds)

![A map that ignores the model looks stable but points at the wrong place](assets/stability_vs_localisation.png)

```bash
python examples/toy_demo.py
```

Excerpt from the output:

```
== centre_gaussian ==  pointing game 0.15 | pixel AUROC 0.86
  rotate_15          geometric   spearman 1.000 [1.000, 1.000]
  brightness_+0.1    photometric spearman 1.000 [1.000, 1.000]
```

A map that never looks at the model scores **perfect** rotation and brightness
stability. That is why stability must be reported alongside faithfulness and
baselines.

## Design notes

- The explained class is fixed from the original image, so perturbed inputs
  are never explained for a different class. Prediction flips are reported
  separately.
- Localisation measures _plausibility_, not faithfulness. Keep them separate
  in your analysis.
- Deletion AUC: lower is better. Insertion AUC: higher is better. Both depend
  on the baseline (`"blur"`, `"mean"` or a constant), so state your choice.

## Related work

[Quantus](https://github.com/understandable-machine-intelligence-lab/Quantus)
is a far broader XAI evaluation library. camaudit is intentionally small and
focused on CAM-style maps. Its main additions are equivariance-correct
geometric stability and cluster-bootstrapped reporting.

## Status and roadmap

v0.1: tested (`pytest`), including the Grad-CAM adapter on EfficientNetB0.
Planned: PyTorch adapter, Grad-CAM++ / Score-CAM, plotting helpers.
Contributions and issues are welcome.

## License

MIT © 2026 Anika Hossain
