"""Template: audit Grad-CAM for an EfficientNetB0 skin-lesion classifier.

Fill in the data loading for your own split. Group bootstrap CIs by
lesion_id so images of the same lesion are not treated as independent.
"""
import numpy as np
import tensorflow as tf
import camaudit as ca
from camaudit.adapters.keras import make_keras_gradcam

model = tf.keras.models.load_model("effnetb0_ham10000.keras")       # your trained model
x_test = np.load("x_test.npy")          # N x 224 x 224 x 3, range 0-255 for Keras EfficientNet
lesion_ids = np.load("lesion_ids.npy")  # N, for the cluster bootstrap

explain_fn, predict_fn = make_keras_gradcam(model, layer_name="top_conv")

stab = ca.evaluate_stability(explain_fn, x_test, ca.default_suite(value_range=(0, 255)),
                             predict_fn=predict_fn, batch_size=16)
for row in stab.summary(groups=lesion_ids):
    print(row)

maps = explain_fn(x_test, stab.targets)
faith = ca.evaluate_faithfulness(predict_fn, x_test, maps, stab.targets, n_steps=20)
rand = ca.evaluate_faithfulness(predict_fn, x_test, ca.random_explainer(0)(x_test), stab.targets)
print("Deletion AUC Grad-CAM vs random:",
      ca.paired_bootstrap_diff(faith.deletion_auc, rand.deletion_auc, groups=lesion_ids))
