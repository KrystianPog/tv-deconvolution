"""Blur kernels used to simulate and model image degradation."""

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import rotate


def disk_kernel(radius: int = 7) -> NDArray[np.float64]:
    """Create a normalized disk-shaped blur kernel.

    Parameters
    ----------
    radius : int, default=7
        Radius of the disk in pixels.

    Returns
    -------
    kernel : ndarray
        Array representing our kernel.
    """
    if radius < 1:
        raise ValueError(f"radius must be >= 1, got {radius}.")

    size = 2 * radius + 1
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    mask = x**2 + y**2 <= radius**2

    kernel = np.zeros((size, size), dtype=np.float64)
    kernel[mask] = 1.0

    return kernel / kernel.sum()


def motion_blur_kernel(length: int = 15, angle: float = 0.0) -> NDArray[np.float64]:
    """Create a normalized linear motion blur kernel.

    Parameters
    ----------
    length : int, default=15
        Number of pixels in the blur. Must be odd so the kernel has a well defined center.
    angle : float, default=0.0
        Rotation angle in degrees (0 = horizontal).

    Returns
    -------
    kernel : ndarray
        Array representing our kernel.
    """
    if length < 1 or length % 2 == 0:
        raise ValueError(f"length must be a positive odd integer, got {length}.")

    kernel = np.zeros((length, length), dtype=np.float64)
    kernel[length // 2, :] = 1.0

    if angle % 180 != 0:
        kernel = rotate(kernel, angle, reshape=False, order=1, mode="constant")
        kernel = np.clip(kernel, 0.0, None)

    return kernel / kernel.sum()
