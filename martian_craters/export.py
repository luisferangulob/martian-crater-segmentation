"""GeoPackage export for masks on a declared Mars CRS."""

from pathlib import Path

from .geometry import CTX_CRS


def write_mask_geopackage(path, mask, grid):
    """Polygonize foreground cell edges and write one explicit projected layer."""
    import numpy as np
    from rasterio.features import shapes
    from pyogrio.raw import write
    from pyproj import CRS
    from shapely import MultiPolygon, to_wkb
    from shapely.geometry import shape

    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError("Export requires a nonempty 2D binary mask")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    polygons = [shape(geometry) for geometry, _ in
                shapes(mask.astype("uint8"), mask=mask, transform=grid.affine())]
    footprint = MultiPolygon(polygons)
    area = int(mask.sum()) * grid.pixel_m**2
    write(path, np.array([to_wkb(footprint)], dtype=object), [np.array([area])],
          ["area_projected_m2"], layer="footprint", driver="GPKG",
          geometry_type="MultiPolygon", crs=CRS.from_user_input(CTX_CRS).to_wkt())
