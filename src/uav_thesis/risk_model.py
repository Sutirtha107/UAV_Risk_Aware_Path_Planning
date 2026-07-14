from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import geopandas as gpd
import numpy as np
from shapely.geometry import Point
from shapely.strtree import STRtree

from .grid_creation import GridSpec, cell_center_xy


@dataclass(frozen=True)
class RiskComponents:
    obstacle_mask: np.ndarray  # bool [n_rows, n_cols]
    obstacle_density: np.ndarray  # float [n_rows, n_cols]
    population_density: np.ndarray  # float [n_rows, n_cols]
    obstacle_norm: np.ndarray
    population_norm: np.ndarray
    risk_map: np.ndarray  # normalized 0..1


def normalize_to_unit_interval(arr: np.ndarray, floor: float = 0.0) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    arr = np.maximum(arr, floor)
    vmin = float(np.nanmin(arr))
    vmax = float(np.nanmax(arr))
    if vmax <= vmin:
        return np.zeros_like(arr, dtype=float)
    out = (arr - vmin) / (vmax - vmin)
    return out


def _occupied_mask_via_sjoin(
    grid: GridSpec,
    buildings_proj: gpd.GeoDataFrame,
) -> np.ndarray:
    """
    Determine if each cell center point lies within any building polygon using geopandas spatial join.
    """
    n_rows, n_cols = grid.n_rows, grid.n_cols
    cols = np.arange(n_cols)
    rows = np.arange(n_rows)
    x_centers = grid.min_x + (cols + 0.5) * grid.cell_size_m
    y_centers = grid.max_y - (rows + 0.5) * grid.cell_size_m
    xx, yy = np.meshgrid(x_centers, y_centers)
    flat_x = xx.ravel()
    flat_y = yy.ravel()

    points = gpd.GeoDataFrame(
        {
            "row": np.repeat(rows, n_cols),
            "col": np.tile(cols, n_rows),
        },
        geometry=gpd.points_from_xy(flat_x, flat_y),
        crs=buildings_proj.crs,
    )

    joined = gpd.sjoin(points, buildings_proj[["geometry"]], predicate="within", how="left")
    occupied_flat = joined["index_right"].notna().to_numpy(dtype=bool)
    return occupied_flat.reshape(n_rows, n_cols)


def _occupied_mask_via_strtree(
    grid: GridSpec,
    buildings_proj: gpd.GeoDataFrame,
) -> np.ndarray:
    """
    Fallback occupancy computation using shapely STRtree.
    """
    n_rows, n_cols = grid.n_rows, grid.n_cols
    cols = np.arange(n_cols)
    rows = np.arange(n_rows)
    x_centers = grid.min_x + (cols + 0.5) * grid.cell_size_m
    y_centers = grid.max_y - (rows + 0.5) * grid.cell_size_m
    xx, yy = np.meshgrid(x_centers, y_centers)
    flat_x = xx.ravel()
    flat_y = yy.ravel()

    polygons = buildings_proj.geometry.to_list()
    tree = STRtree(polygons)

    points = [Point(xy) for xy in zip(flat_x, flat_y)]
    occupied_flat = np.zeros(len(points), dtype=bool)
    for i, pt in enumerate(points):
        candidates = tree.query(pt)
        # tree.query returns geometries themselves in shapely 2.x
        for poly in candidates:
            if poly.contains(pt) or poly.touches(pt):
                occupied_flat[i] = True
                break
    return occupied_flat.reshape(n_rows, n_cols)


def create_obstacle_mask(
    grid: GridSpec,
    buildings_proj: gpd.GeoDataFrame,
) -> np.ndarray:
    """
    Create a boolean grid mask where a cell is True if its center falls inside a building polygon.
    """
    if len(buildings_proj) == 0:
        return np.zeros((grid.n_rows, grid.n_cols), dtype=bool)

    try:
        return _occupied_mask_via_sjoin(grid, buildings_proj)
    except Exception:
        # If spatial join isn't available/working, fall back to STRtree.
        return _occupied_mask_via_strtree(grid, buildings_proj)


def dilate_obstacles_obstacle_density(
    obstacle_mask: np.ndarray,
    kernel_radius_cells: int,
) -> np.ndarray:
    """
    Compute obstacle_density as the count of obstacle cells in a square window of side (2k+1).
    Implemented with an integral image for speed.
    """
    if kernel_radius_cells <= 0:
        return obstacle_mask.astype(float)

    occ = obstacle_mask.astype(np.int32)
    k = int(kernel_radius_cells)
    padded = np.pad(occ, ((k, k), (k, k)), mode="constant", constant_values=0)

    # Integral image with 1-cell zero border to simplify indexing.
    ps = padded.cumsum(axis=0).cumsum(axis=1)
    ps = np.pad(ps, ((1, 0), (1, 0)), mode="constant", constant_values=0)

    n_rows, n_cols = obstacle_mask.shape
    # For a cell (r, c) in the original mask, its corresponding window in padded coords is:
    # top=r, left=c, bottom=r+2k, right=c+2k
    top = np.arange(n_rows)[:, None]
    left = np.arange(n_cols)[None, :]
    bottom = top + 2 * k
    right = left + 2 * k

    # Convert to integral image indexing (+1)
    sum_window = (
        ps[bottom + 1, right + 1]
        - ps[top, right + 1]
        - ps[bottom + 1, left]
        + ps[top, left]
    )
    return sum_window.astype(float)


def simulate_population_density(
    grid: GridSpec,
    num_centers: int,
    sigma_cells: float,
    rng_seed: int = 42,
    road_cell_centers: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Simulate population density as a mixture of Gaussians in grid space.
    This is a thesis-friendly approximation when real population rasters are not available.
    """
    rng = np.random.default_rng(rng_seed)
    n_rows, n_cols = grid.n_rows, grid.n_cols

    # Generate gaussian centers in grid coordinates (either road-biased or uniform).
    if road_cell_centers is not None and len(road_cell_centers) > 0:
        road_cells = np.asarray(road_cell_centers, dtype=int)
        # Sample (with replacement) from road candidate cells.
        idx = rng.choice(len(road_cells), size=num_centers, replace=True)
        centers_r = road_cells[idx, 0].astype(float)
        centers_c = road_cells[idx, 1].astype(float)
    else:
        centers_r = rng.uniform(0, n_rows, size=num_centers)
        centers_c = rng.uniform(0, n_cols, size=num_centers)

    weights = rng.uniform(0.5, 1.5, size=num_centers)

    rr, cc = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    pop = np.zeros((n_rows, n_cols), dtype=float)
    s2 = float(sigma_cells) ** 2
    for r0, c0, w in zip(centers_r, centers_c, weights):
        dist2 = (rr - r0) ** 2 + (cc - c0) ** 2
        pop += w * np.exp(-dist2 / (2.0 * s2))
    return pop


def create_risk_map(
    grid: GridSpec,
    buildings_proj: gpd.GeoDataFrame,
    alpha1: float,
    alpha2: float,
    obstacle_radius_cells: int,
    pop_num_centers: int,
    pop_sigma_cells: float,
    risk_floor: float = 0.0,
    rng_seed: int = 42,
    road_cell_centers: Optional[np.ndarray] = None,
) -> RiskComponents:
    """
    Compute a normalized risk heatmap:
      Risk = alpha1 * obstacle + alpha2 * population
    where both components are normalized to [0, 1].
    """
    obstacle_mask = create_obstacle_mask(grid, buildings_proj)
    obstacle_density = dilate_obstacles_obstacle_density(obstacle_mask, obstacle_radius_cells)
    obstacle_norm = normalize_to_unit_interval(obstacle_density, floor=risk_floor)

    population_density = simulate_population_density(
        grid=grid,
        num_centers=pop_num_centers,
        sigma_cells=pop_sigma_cells,
        rng_seed=rng_seed,
        road_cell_centers=road_cell_centers,
    )
    population_norm = normalize_to_unit_interval(population_density, floor=risk_floor)

    raw_risk = alpha1 * obstacle_norm + alpha2 * population_norm
    risk_map = normalize_to_unit_interval(raw_risk, floor=risk_floor)

    return RiskComponents(
        obstacle_mask=obstacle_mask,
        obstacle_density=obstacle_density,
        population_density=population_density,
        obstacle_norm=obstacle_norm,
        population_norm=population_norm,
        risk_map=risk_map,
    )


def find_nearest_free_cell(
    start_cell: Tuple[int, int],
    blocked_mask: np.ndarray,
    max_radius: int = 200,
) -> Tuple[int, int]:
    """
    If a start/goal lies inside a blocked cell, search outward to find the nearest free one.
    """
    n_rows, n_cols = blocked_mask.shape
    r0, c0 = start_cell
    if 0 <= r0 < n_rows and 0 <= c0 < n_cols and (not blocked_mask[r0, c0]):
        return start_cell

    for rad in range(1, max_radius + 1):
        rmin = max(0, r0 - rad)
        rmax = min(n_rows - 1, r0 + rad)
        cmin = max(0, c0 - rad)
        cmax = min(n_cols - 1, c0 + rad)
        # Scan border of the expanding square.
        for r in range(rmin, rmax + 1):
            for c in [cmin, cmax]:
                if 0 <= r < n_rows and 0 <= c < n_cols and (not blocked_mask[r, c]):
                    return (r, c)
        for c in range(cmin, cmax + 1):
            for r in [rmin, rmax]:
                if 0 <= r < n_rows and 0 <= c < n_cols and (not blocked_mask[r, c]):
                    return (r, c)
    # Give up; return original clamped within grid.
    return (int(np.clip(r0, 0, n_rows - 1)), int(np.clip(c0, 0, n_cols - 1)))

