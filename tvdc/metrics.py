"""Image quality metrics."""

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter


def psnr(
    reference: NDArray[np.float64],
    image: NDArray[np.float64],
    data_range: float = 255.0,
) -> float:
    """Peak signal-to-noise ratio in dB (higher is better)."""
    mse = np.mean((reference - image) ** 2)

    if mse == 0:
        return float("inf")

    return float(10 * np.log10(data_range**2 / mse))


def ssim(
    reference: NDArray[np.float64],
    image: NDArray[np.float64],
    data_range: float = 255.0,
    window: int = 7,
) -> float:
    """Mean structural similarity index with a uniform window (higher is better)."""
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(image, dtype=np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    cov_norm = window**2 / (window**2 - 1)

    mu_x = uniform_filter(x, window)
    mu_y = uniform_filter(y, window)
    var_x = cov_norm * (uniform_filter(x * x, window) - mu_x**2)
    var_y = cov_norm * (uniform_filter(y * y, window) - mu_y**2)
    cov_xy = cov_norm * (uniform_filter(x * y, window) - mu_x * mu_y)

    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    )

    pad = (window - 1) // 2

    return float(ssim_map[pad:-pad, pad:-pad].mean())
