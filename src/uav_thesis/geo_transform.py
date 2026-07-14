from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from pyproj import Transformer

from .grid_creation import GridSpec, cell_center_xy


def latlon_to_xy(
    lat: float,
    lon: float,
    crs_projected: object,
) -> Tuple[float, float]:
    """
    Convert WGS84 (EPSG:4326) lat/lon to projected CRS coordinates in meters.
    """
    transformer = Transformer.from_crs("EPSG:4326", crs_projected, always_xy=True)
    x, y = transformer.transform(lon, lat)
    return float(x), float(y)


def xy_to_latlon(
    xs: Sequence[float],
    ys: Sequence[float],
    crs_projected: object,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert projected CRS (meters) to WGS84 lat/lon.
    Returns: (lats, lons)
    """
    transformer = Transformer.from_crs(crs_projected, "EPSG:4326", always_xy=True)
    xs_arr = np.asarray(xs, dtype=float)
    ys_arr = np.asarray(ys, dtype=float)
    lons, lats = transformer.transform(xs_arr, ys_arr)
    return np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)


def cells_to_xy_waypoints(cells: List[Tuple[int, int]], grid: GridSpec) -> List[Tuple[float, float]]:
    """
    Convert a list of (row,col) cells into a list of (x,y) metric waypoints at cell centers.
    """
    out: List[Tuple[float, float]] = []
    for r, c in cells:
        x, y = cell_center_xy(r, c, grid)
        out.append((x, y))
    return out


def xy_points_to_latlon_waypoints(
    points_xy: List[Tuple[float, float]],
    crs_projected: object,
    altitude_m: float,
) -> List[Tuple[float, float, float]]:
    """
    Convert (x,y) points to (lat,lon,alt) tuples.
    """
    if len(points_xy) == 0:
        return []
    xs = [p[0] for p in points_xy]
    ys = [p[1] for p in points_xy]
    lats, lons = xy_to_latlon(xs, ys, crs_projected=crs_projected)
    out: List[Tuple[float, float, float]] = []
    for lat, lon in zip(lats, lons):
        out.append((float(lat), float(lon), float(altitude_m)))
    return out

