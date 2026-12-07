"""Native CTX raster windows with explicit affine and validity handling."""

import numpy as np
from rasterio.crs import CRS
from rasterio.windows import Window

from .geometry import CTX_CRS, Grid


def native_crop(dataset, *, col, row, width, height, band=1):
    """Read a contained integer pixel window and retain its native grid and mask."""
    if any(not isinstance(x, (int, np.integer)) for x in (col, row, width, height)):
        raise ValueError("Native crop offsets and sizes must be integers")
    if min(col, row) < 0 or min(width, height) < 1:
        raise ValueError("Crop offsets and sizes must be in image bounds")
    if col + width > dataset.width or row + height > dataset.height:
        raise ValueError("Crop extends beyond source image")
    if dataset.crs != CRS.from_string(CTX_CRS):
        raise ValueError("Source CRS must use the declared legacy spherical CTX grid")
    transform = dataset.transform
    if not (transform.b == transform.d == 0 and transform.a > 0
            and np.isclose(transform.a, -transform.e, rtol=1e-6, atol=0)):
        raise ValueError("Expected north-up source with square pixels")
    window = Window(col, row, width, height)
    pixels = dataset.read(band, window=window)
    valid = (dataset.read_masks(band, window=window) > 0) & np.isfinite(pixels)
    native = dataset.window_transform(window)
    return pixels, valid, Grid(native.c, native.f, native.a)
