"""camaudit — audit whether saliency explanations (e.g. Grad-CAM) are
stable, faithful and well-localised, with honest statistics."""
from .transforms import (Transform, Rotate, Translate, HorizontalFlip,
                         Brightness, Contrast, GaussianNoise, default_suite)
from .stability import evaluate_stability, StabilityResult
from .faithfulness import evaluate_faithfulness, FaithfulnessResult
from .localization import evaluate_localization
from .baselines import random_explainer, centre_gaussian_explainer
from .stats import bootstrap_ci, paired_bootstrap_diff, holm

__version__ = "0.1.0"
__all__ = [
    "Transform", "Rotate", "Translate", "HorizontalFlip", "Brightness", "Contrast",
    "GaussianNoise", "default_suite", "evaluate_stability", "StabilityResult",
    "evaluate_faithfulness", "FaithfulnessResult", "evaluate_localization",
    "random_explainer", "centre_gaussian_explainer", "bootstrap_ci",
    "paired_bootstrap_diff", "holm",
]
