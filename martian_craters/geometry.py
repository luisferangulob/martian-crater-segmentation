"""Mars grid transformations, native windows, and validity masks."""

from dataclasses import dataclass
from math import atan2, cos, radians, sin, sqrt, pi

import numpy as np

CTX_RADIUS_M = 3_396_190.0
MARS_POLAR_RADIUS_M = 3_376_200.0
CTX_CRS = f"+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +R={CTX_RADIUS_M} +units=m +type=crs"


def mars_eqc(lon_deg, lat_deg, *, latitude_type):
    """Convert east-positive longitude and explicit latitude type to legacy CTX EQC."""
    latitude = radians(lat_deg)
    if latitude_type == "planetographic":
        latitude = atan2((MARS_POLAR_RADIUS_M / CTX_RADIUS_M) ** 2 * sin(latitude), cos(latitude))
    elif latitude_type != "planetocentric":
        raise ValueError("Latitude must be planetocentric or planetographic")
    return CTX_RADIUS_M * radians(lon_deg), CTX_RADIUS_M * latitude


@dataclass(frozen=True)
class Grid:
    """North-up grid whose origin is the upper-left pixel edge, in projected metres."""

    east: float
    north: float
    pixel_m: float

    def __post_init__(self):
        if not np.isfinite([self.east, self.north, self.pixel_m]).all() or self.pixel_m <= 0:
            raise ValueError("Grid origin and positive pixel size must be finite")

    def xy(self, col, row, *, center):
        offset = 0.5 if center else 0.0
        return self.east + (col + offset) * self.pixel_m, self.north - (row + offset) * self.pixel_m

    def pixel(self, east, north, *, center):
        offset = 0.5 if center else 0.0
        return (east - self.east) / self.pixel_m - offset, (self.north - north) / self.pixel_m - offset

    def affine(self):
        from rasterio.transform import from_origin

        return from_origin(self.east, self.north, self.pixel_m, self.pixel_m)


def window_starts(length, side, stride):
    """Yield fixed-size, unresampled windows including an edge-anchored final view."""
    if not 0 < stride <= side <= length:
        raise ValueError("Require 0 < stride <= side <= length")
    end = length - side
    starts = range(0, end + 1, stride)
    return list(starts) if starts[-1] == end else [*starts, end]


def rasterize_footprint(geometry, shape, grid):
    """Burn a polygon by pixel-center inclusion, preserving holes."""
    from rasterio.features import rasterize

    return rasterize([(geometry, 1)], out_shape=shape, transform=grid.affine(),
                     all_touched=False, dtype="uint8").astype(bool)


def validity_mask(imagery, science, owned, excluded):
    """Combine imagery coverage, science domain and ownership before exclusion."""
    masks = [np.asarray(mask, dtype=bool) for mask in (imagery, science, owned, excluded)]
    if masks[0].ndim != 2 or any(mask.shape != masks[0].shape for mask in masks):
        raise ValueError("Validity inputs must share one two-dimensional grid")
    return masks[0] & masks[1] & masks[2] & ~masks[3]


def equivalent_diameter(area):
    """Return the equal-area circle diameter in the linear unit of the input area."""
    if not np.isfinite(area) or area < 0:
        raise ValueError("Area must be finite and nonnegative")
    return 2 * sqrt(area / pi)


def november_surface_area(mask, grid, *, semimajor_m=3_396_000.0, inverse_flattening=169.8):
    """Approximate the November surface area using the ellipsoid Jacobian at pixel centers.

    This diagnostic follows the archived convention of using the CTX northing
    angle as the ellipsoid latitude. The result is distinct from projected area.
    """
    rows, cols = np.nonzero(mask)
    _, northing = grid.xy(cols, rows, center=True)
    latitude = northing / CTX_RADIUS_M
    flattening = 1 / inverse_flattening
    e2 = flattening * (2 - flattening)
    jacobian = (semimajor_m / CTX_RADIUS_M) ** 2 * (1 - e2) * np.cos(latitude)
    jacobian /= (1 - e2 * np.sin(latitude) ** 2) ** 2
    return float(jacobian.sum() * grid.pixel_m**2)
