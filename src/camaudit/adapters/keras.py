"""Grad-CAM for tf.keras models, wrapped in camaudit's function interface.

Example
-------
>>> explain_fn, predict_fn = make_keras_gradcam(model, "top_conv")  # EfficientNetB0
>>> res = evaluate_stability(explain_fn, x, default_suite((0, 255)), predict_fn=predict_fn)

Note: Grad-CAM is usually computed from the pre-softmax score. If your model
ends in a softmax, pass ``logits_model`` (same network without the final
activation) so gradients are taken from logits; probabilities still come
from ``model``.
"""
from __future__ import annotations

import numpy as np


def make_keras_gradcam(model, layer_name: str, logits_model=None):
    import tensorflow as tf

    source = logits_model if logits_model is not None else model
    grad_model = tf.keras.Model(source.inputs, [source.get_layer(layer_name).output, source.output])

    def explain_fn(images, targets=None):
        x = tf.convert_to_tensor(np.asarray(images, np.float32))
        with tf.GradientTape() as tape:
            conv, scores = grad_model(x, training=False)
            if targets is None:
                tg = tf.argmax(scores, axis=-1, output_type=tf.int32)
            else:
                tg = tf.convert_to_tensor(np.asarray(targets, np.int32))
            idx = tf.stack([tf.range(tf.shape(scores)[0], dtype=tf.int32), tg], axis=1)
            score = tf.gather_nd(scores, idx)
        grads = tape.gradient(score, conv)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * conv, axis=-1))
        cam = tf.image.resize(cam[..., None], x.shape[1:3], method="bilinear")[..., 0]
        return cam.numpy()

    def predict_fn(images):
        return model(np.asarray(images, np.float32), training=False).numpy()

    return explain_fn, predict_fn
