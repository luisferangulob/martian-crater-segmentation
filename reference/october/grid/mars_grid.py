"""Numerical Mars grid conversion for the legacy CTX mosaic conventions."""
import math
import geopandas as gpd
import numpy as np
import rasterio
from pyproj import CRS
from shapely import make_valid, transform
RADIUS=3396190.0
POLAR_RADIUS=3376200.0
GRID_CRS=CRS.from_proj4(f"+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +R={RADIUS} +units=m +type=crs")

def to_numeric_grid(frame, geographic_latitude_type="planetocentric"):
    """Use the visually validated legacy spherical EQC convention.

    Do not feed these coordinates through the ellipsoidal EQC conversion that
    may be selected by modern PROJ for the legacy .prj definitions.
    """
    if geographic_latitude_type not in ('planetocentric','planetographic'):
        raise ValueError('Choose planetocentric or planetographic explicitly; do not guess an unknown convention.')
    if frame.crs is None or frame.empty:
        raise ValueError("An input vector is empty or missing its CRS.")
    crs = CRS.from_user_input(frame.crs)
    if not math.isclose(crs.ellipsoid.semi_major_metre, RADIUS, abs_tol=1):
        raise ValueError("Unexpected reference body/radius; inspect the input CRS.")
    out = frame.copy()
    k = RADIUS * math.pi / 180
    if crs.is_geographic:
        def project(coordinates):
            lon, lat = coordinates[:,0], coordinates[:,1]
            if geographic_latitude_type == "planetographic":
                phi = np.deg2rad(lat)
                lat = np.rad2deg(np.arctan2(
                    (POLAR_RADIUS / RADIUS)**2 * np.sin(phi), np.cos(phi)
                ))
            return np.column_stack((lon*k,lat*k))
        out.geometry = out.geometry.map(lambda geom: transform(geom,project))
    else:
        op = crs.coordinate_operation
        if op is None or "equidistant cylindrical" not in op.method_name.lower():
            raise ValueError("Only the supplied legacy spherical EQC vectors are supported.")
        params = {p.name.lower(): p.value for p in op.params}
        lat_ts = params.get("latitude of 1st standard parallel", 0)
        lon_0 = params.get("longitude of natural origin", 0)
        lat_0 = params.get("latitude of natural origin", 0)
        fe = params.get("false easting", 0)
        fn = params.get("false northing", 0)
        factor = 1 / math.cos(math.radians(lat_ts))
        out.geometry = out.geometry.affine_transform(
            [factor, 0, 0, 1, k * lon_0 - fe * factor, k * lat_0 - fn]
        )
    # Numerical projection already performed. Assign the truthful spherical CRS.
    out = out.set_crs(GRID_CRS, allow_override=True)
    out.geometry = out.geometry.map(make_valid)
    if out.geometry.is_empty.any() or out.geometry.isna().any():
        raise ValueError("Empty vector geometry; repair the source before exporting.")
    if any(t not in ("Polygon", "MultiPolygon") for t in out.geom_type):
        raise ValueError("Expected polygon features after geometry repair.")
    return out

def inspect_rasters(paths):
    records = []
    for path in paths:
        with rasterio.open(path) as src:
            crs = CRS.from_user_input(src.crs)
            op = crs.coordinate_operation
            params = {p.name.lower(): p.value for p in op.params} if op else {}
            if (op is None or "equidistant cylindrical" not in op.method_name.lower()
                    or not math.isclose(crs.ellipsoid.semi_major_metre, RADIUS, abs_tol=1)
                    or any(abs(params.get(key, 0)) > 1e-8 for key in (
                        "latitude of 1st standard parallel", "longitude of natural origin",
                        "latitude of natural origin", "false easting", "false northing"))):
                raise ValueError(f"{path}: expected the supplied zero-origin Mars EQC grid.")
            t = src.transform
            if abs(t.b) > 1e-9 or abs(t.d) > 1e-9 or t.a <= 0 or t.e >= 0:
                raise ValueError("Rotated/flipped raster grids require a separate reprojection.")
            if not math.isclose(t.a, -t.e, rel_tol=1e-6):
                raise ValueError("Expected square source pixels.")
            records.append(dict(path=str(path), bounds=list(src.bounds),
                                resolution=t.a, width=src.width, height=src.height,
                                crs_wkt=src.crs.to_wkt()))
    first = records[0]
    for record in records[1:]:
        if not CRS.from_wkt(record["crs_wkt"]).equals(CRS.from_wkt(first["crs_wkt"])):
            raise ValueError("Source rasters must share their numerical grid CRS.")
        if not math.isclose(record["resolution"], first["resolution"], rel_tol=1e-6):
            raise ValueError("Source raster pixel resolutions differ.")
        for index in (0, 3):
            delta = (record["bounds"][index] - first["bounds"][index]) / first["resolution"]
            if not math.isclose(delta, round(delta), abs_tol=1e-3):
                raise ValueError("Source raster pixel origins are not aligned.")
    return records
