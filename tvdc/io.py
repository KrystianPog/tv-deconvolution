"""Image loading helpers."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load_grayscale(path: str | Path) -> NDArray[np.float64]:
    """Load an image as a float64 grayscale array with values in [0, 255]."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.float64)


def list_images(folder: str | Path) -> list[Path]:
    """Sorted list of the image files directly inside ``folder``."""
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
