"""Plotting helpers."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from .metrics import psnr


def plot_comparison(
    original: NDArray[np.float64],
    observed: NDArray[np.float64],
    restored: dict[str, NDArray[np.float64]],
    observed_title: str = "Blurred + noisy",
) -> Figure:
    """Show the original, the observation and one or more restorations.

    Parameters
    ----------
    original : ndarray
        Ground-truth image.
    observed : ndarray
        Blurred and noisy image.
    restored : dict
        Maps a title (e.g. ``"Laplace model"``) to a restored image.
    observed_title : str
        Title of the observation panel.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Each panel is annotated with its PSNR against the original.
    """
    panels = [("Original", original), (observed_title, observed), *restored.items()]
    n_cols = 2
    n_rows = -(-len(panels) // n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.5 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (title, image) in zip(axes, panels, strict=False):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        if title == "Original":
            ax.set_title(title)
        else:
            ax.set_title(f"{title} (PSNR {psnr(original, image):.2f} dB)")
        ax.axis("off")

    for ax in axes[len(panels) :]:
        ax.axis("off")

    fig.tight_layout()

    return fig
