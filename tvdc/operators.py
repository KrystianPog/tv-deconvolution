"""Discrete operators needed by the Split Bregman solver."""

import numpy as np
from numpy.typing import NDArray


def symmetric_padding(image: NDArray[np.float64]) -> NDArray[np.float64]:
    """Symmetrically extend an image to twice its size.

    The image is reflected across its top and left borders, so the original
    ends up in the bottom-right quadrant of the output. The result is
    symmetric and periodic, which makes FFT-based solvers equivalent to
    using reflective boundary conditions.

    Parameters
    ----------
    image : ndarray
        Image we want to padd.

    Returns
    -------
    padded_image : ndarray
        The image reflected over each axis.
    """
    height, width = image.shape

    return np.pad(image, ((height, 0), (width, 0)), mode="symmetric")


def gradient(u: NDArray[np.float64]) -> NDArray[np.float64]:
    """Discrete forward gradient with zero (Neumann) boundary.

    Parameters
    ----------
    u : ndarray
        Image we want to calculate gradient of.

    Returns
    -------
    grad : ndarray
        The gradient of image.
    """
    grad = np.zeros((2, *u.shape), dtype=np.float64)
    grad[0, :, :-1] = u[:, 1:] - u[:, :-1]
    grad[1, :-1, :] = u[1:, :] - u[:-1, :]

    return grad


def divergence(p: NDArray[np.float64]) -> NDArray[np.float64]:
    """Calculate discrete backward divergence.

    Parameters
    ----------
    p : ndarray
        Gradient of an image.

    Returns
    -------
    div : ndarray
        The divergence of a gradient of an image.
    """
    p_x = p[0].copy()
    p_x[:, -1] = 0.0
    div = p_x.copy()
    div[:, 1:] -= p_x[:, :-1]

    p_y = p[1].copy()
    p_y[-1, :] = 0.0
    div += p_y
    div[1:, :] -= p_y[:-1, :]

    return div


def laplacian_fft(
    shape: tuple[int, int], real_fft: bool = False
) -> NDArray[np.float64]:
    """Eigenvalues of the periodic 5-point Laplacian in the Fourier domain.

    Parameters
    ----------
    shape : tuple of int
        Tuple representing the desired output shape.
    real_fft : bool, default=False
        If True, return the layout of scipy.fft.rfft2 instead of the full fft2 layout.

    Returns
    -------
    lap_fft : ndarray
        Array of non-positive eigenvalues.
    """
    m, n = shape
    freq_y = np.arange(m, dtype=np.float64)
    freq_x = np.arange(n // 2 + 1 if real_fft else n, dtype=np.float64)

    cos_y = np.cos(2 * np.pi * freq_y / m)
    cos_x = np.cos(2 * np.pi * freq_x / n)

    return 2 * cos_y[:, None] + 2 * cos_x[None, :] - 4
