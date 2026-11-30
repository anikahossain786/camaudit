import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

import camaudit as ca
from camaudit.adapters.keras import make_keras_gradcam


def test_gradcam_on_efficientnetb0():
    model = tf.keras.applications.EfficientNetB0(weights=None, input_shape=(96, 96, 3), classes=7)
    explain_fn, predict_fn = make_keras_gradcam(model, "top_conv")
    x = np.random.default_rng(0).uniform(0, 255, (4, 96, 96, 3)).astype(np.float32)

    maps = explain_fn(x, np.array([0, 1, 2, 3]))
    assert maps.shape == (4, 96, 96) and np.all(maps >= 0)

    res = ca.evaluate_stability(explain_fn, x, [ca.Rotate(10), ca.Brightness(0.1, (0, 255))],
                                predict_fn=predict_fn, batch_size=2)
    assert set(res.scores) == {"rotate_10", "brightness_+0.1"}

    faith = ca.evaluate_faithfulness(predict_fn, x[:2], maps[:2], res.targets[:2], n_steps=5)
    assert faith.deletion_auc.shape == (2,)
