"""Simulate blurred and noisy observations."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import convolve2d

NoiseKind = Literal["laplace", "poisson", "impulse"]
NOISE_KINDS = ("laplace", "poisson", "impulse")


def blur(
    image: NDArray[np.float64], kernel: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Convolve an image with a kernel using reflective boundary conditions."""

    return convolve2d(image, kernel, mode="same", boundary="symm")


def add_noise(
    image: NDArray[np.float64],
    kind: str,
    rng: np.random.Generator | None = None,
    laplace_scale: float = 2.0,
    impulse_prob: float = 0.1,
) -> NDArray[np.float64]:
    """Corrupt an image (values in [0, 255]) with noise and clip to [0, 255].

    Parameters
    ----------
    image : ndarray
        Clean image.
    kind : {"laplace", "poisson", "impulse"}
        ``"laplace"`` adds zero-mean Laplace noise with scale ``laplace_scale``.
        ``"poisson"`` draws each pixel from a Poisson distribution whose mean is the pixel value.
        ``"impulse"`` replaces a fraction ``impulse_prob`` of the pixels by values drawn uniformly from [0, 255].
    rng : numpy.random.Generator, optional
        Random generator, for reproducibility.
    laplace_scale : float, default=2.0
        Scale parameter of the Laplace noise.
    impulse_prob : float, default=0.1
        Probability that a pixel is replaced in impulse noise.

    Returns
    -------
    noisy : ndarray
        Noisy image clipped to [0, 255].
    """
    kind = kind.lower()
    if kind not in NOISE_KINDS:
        raise ValueError(f"kind must be one of {NOISE_KINDS}, got {kind!r}.")
    rng = np.random.default_rng() if rng is None else rng

    if kind == "laplace":
        noisy = image + rng.laplace(0.0, laplace_scale, image.shape)

    elif kind == "poisson":
        noisy = rng.poisson(np.clip(image, 0.0, None)).astype(np.float64)

    else:
        replacement = rng.uniform(0.0, 255.0, image.shape)
        replaced = rng.uniform(0.0, 1.0, image.shape) < impulse_prob
        noisy = np.where(replaced, replacement, image)

    return np.clip(noisy, 0.0, 255.0)


def degrade(
    image: NDArray[np.float64],
    kernel: NDArray[np.float64],
    noise: str,
    seed: int | None = None,
    **noise_kwargs: float,
) -> NDArray[np.float64]:
    """Blur an image with ``kernel`` and add noise (see :func:`add_noise`)."""
    rng = np.random.default_rng(seed)

    return add_noise(blur(image, kernel), noise, rng=rng, **noise_kwargs)
