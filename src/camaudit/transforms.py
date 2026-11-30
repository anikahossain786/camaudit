"""Input perturbations used to probe explanation stability.

Two families are kept deliberately separate:

* **Geometric** transforms (rotation, translation, flip) move image content.
  A trustworthy saliency map should move *with* the content (equivariance),
  so the map computed on the transformed image is mapped back with
  :meth:`Transform.invert_map` before it is compared to the original map.
  Pixels that fall outside the image after the round trip are excluded via
  :meth:`Transform.valid_region`.
* **Photometric** transforms (brightness, contrast, noise) leave geometry
  untouched, so the map should stay the same (invariance).

All images are ``H x W x C`` float arrays; all saliency maps are ``H x W``.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


class Transform:
    """Base class. Subclasses override :meth:`apply` (and, if geometric,
    :meth:`invert_map`)."""

    name: str = "identity"
    geometric: bool = False

    def apply(self, image: np.ndarray) -> np.ndarray:
        return image

    def invert_map(self, saliency: np.ndarray) -> np.ndarray:
        return saliency

    def valid_region(self, shape: tuple[int, int]) -> np.ndarray:
        return np.ones(shape, dtype=bool)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name})"


# --------------------------------------------------------------------------- #
# Geometric
# --------------------------------------------------------------------------- #
class _Geometric(Transform):
    geometric = True

    def __init__(self, fill_mode: str = "reflect"):
        self.fill_mode = fill_mode

    def _forward_2d(self, arr: np.ndarray, mode: str) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _inverse_2d(self, arr: np.ndarray, mode: str) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def apply(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image, dtype=np.float32)
        if image.ndim == 2:
            return self._forward_2d(image, self.fill_mode)
        channels = [self._forward_2d(image[..., c], self.fill_mode) for c in range(image.shape[-1])]
        return np.stack(channels, axis=-1)

    def invert_map(self, saliency: np.ndarray) -> np.ndarray:
        return self._inverse_2d(np.asarray(saliency, dtype=np.float32), "constant")

    def valid_region(self, shape: tuple[int, int]) -> np.ndarray:
        ones = np.ones(shape, dtype=np.float32)
        round_trip = self._inverse_2d(self._forward_2d(ones, "constant"), "constant")
        return round_trip > 0.999


class Rotate(_Geometric):
    """Rotate about the image centre by ``degrees`` (counter-clockwise)."""

    def __init__(self, degrees: float, fill_mode: str = "reflect"):
        super().__init__(fill_mode)
        self.degrees = float(degrees)
        self.name = f"rotate_{self.degrees:g}"

    def _forward_2d(self, arr, mode):
        return ndimage.rotate(arr, self.degrees, reshape=False, order=1, mode=mode, cval=0.0)

    def _inverse_2d(self, arr, mode):
        return ndimage.rotate(arr, -self.degrees, reshape=False, order=1, mode=mode, cval=0.0)


class Translate(_Geometric):
    """Shift by ``(dx, dy)`` pixels (positive = right / down)."""

    def __init__(self, dx: float, dy: float, fill_mode: str = "reflect"):
        super().__init__(fill_mode)
        self.dx, self.dy = float(dx), float(dy)
        self.name = f"translate_{self.dx:g}_{self.dy:g}"

    def _forward_2d(self, arr, mode):
        return ndimage.shift(arr, (self.dy, self.dx), order=1, mode=mode, cval=0.0)

    def _inverse_2d(self, arr, mode):
        return ndimage.shift(arr, (-self.dy, -self.dx), order=1, mode=mode, cval=0.0)


class HorizontalFlip(_Geometric):
    name = "hflip"

    def __init__(self):
        super().__init__("reflect")

    def _forward_2d(self, arr, mode):
        return arr[:, ::-1].copy()

    def _inverse_2d(self, arr, mode):
        return arr[:, ::-1].copy()


# --------------------------------------------------------------------------- #
# Photometric
# --------------------------------------------------------------------------- #
class _Photometric(Transform):
    geometric = False

    def __init__(self, value_range: tuple[float, float] = (0.0, 1.0)):
        self.lo, self.hi = map(float, value_range)

    @property
    def span(self) -> float:
        return self.hi - self.lo

    def _clip(self, x):
        return np.clip(x, self.lo, self.hi).astype(np.float32)


class Brightness(_Photometric):
    """Add ``delta`` (a fraction of the value range, e.g. 0.1 = +10%)."""

    def __init__(self, delta: float, value_range=(0.0, 1.0)):
        super().__init__(value_range)
        self.delta = float(delta)
        self.name = f"brightness_{self.delta:+g}"

    def apply(self, image):
        return self._clip(np.asarray(image, np.float32) + self.delta * self.span)


class Contrast(_Photometric):
    """Scale deviations from the per-image mean by ``factor``."""

    def __init__(self, factor: float, value_range=(0.0, 1.0)):
        super().__init__(value_range)
        self.factor = float(factor)
        self.name = f"contrast_x{self.factor:g}"

    def apply(self, image):
        image = np.asarray(image, np.float32)
        mean = image.mean(axis=(0, 1), keepdims=True)
        return self._clip(mean + self.factor * (image - mean))


class GaussianNoise(_Photometric):
    """Additive Gaussian noise; ``sigma`` is a fraction of the value range."""

    def __init__(self, sigma: float, value_range=(0.0, 1.0), seed: int = 0):
        super().__init__(value_range)
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)
        self.name = f"noise_{self.sigma:g}"

    def apply(self, image):
        image = np.asarray(image, np.float32)
        noise = self.rng.normal(0.0, self.sigma * self.span, size=image.shape)
        return self._clip(image + noise)


def default_suite(value_range=(0.0, 1.0)) -> list[Transform]:
    """A small, reasonable default set of perturbations."""
    return [
        Rotate(10), Rotate(-10), Translate(8, 8), HorizontalFlip(),
        Brightness(0.1, value_range), Brightness(-0.1, value_range),
        Contrast(1.2, value_range), Contrast(0.8, value_range),
        GaussianNoise(0.02, value_range),
    ]
