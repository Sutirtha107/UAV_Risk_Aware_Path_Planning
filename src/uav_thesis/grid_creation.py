from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class GridSpec:
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    cell_size_m: float
    n_rows: int
    n_cols: int

    def clamp_cell(self, row: int, col: int) -> Tuple[int, int]:
        r = int(np.clip(row, 0, self.n_rows - 1))
        c = int(np.clip(col, 0, self.n_cols - 1))
        return r, c


def create_grid(
    centroid_xy: Tuple[float, float],
    bbox_size_m: float,
    cell_size_m: float,
) -> GridSpec:
    cx, cy = centroid_xy
    half = bbox_size_m / 2.0
    min_x = cx - half
    max_x = cx + half
    min_y = cy - half
    max_y = cy + half

    n_cols = int(np.ceil((max_x - min_x) / cell_size_m))
    n_rows = int(np.ceil((max_y - min_y) / cell_size_m))

    # For a clean mapping: adjust max bounds so they align with integer grid steps.
    max_x = min_x + n_cols * cell_size_m
    max_y = min_y + n_rows * cell_size_m

    return GridSpec(
        min_x=float(min_x),
        max_x=float(max_x),
        min_y=float(min_y),
        max_y=float(max_y),
        cell_size_m=float(cell_size_m),
        n_rows=int(n_rows),
        n_cols=int(n_cols),
    )


def cell_center_xy(row: int, col: int, grid: GridSpec) -> Tuple[float, float]:
    """
    Grid convention:
    - row=0 is the northern/top side (largest y)
    - col=0 is the western/left side (smallest x)
    """
    x = grid.min_x + (col + 0.5) * grid.cell_size_m
    y = grid.max_y - (row + 0.5) * grid.cell_size_m
    return float(x), float(y)


def xy_to_cell(x: float, y: float, grid: GridSpec) -> Tuple[int, int]:
    col = int((x - grid.min_x) / grid.cell_size_m)
    row = int((grid.max_y - y) / grid.cell_size_m)
    return grid.clamp_cell(row, col)


def grid_extent_xy(grid: GridSpec) -> Tuple[float, float, float, float]:
    return grid.min_x, grid.max_x, grid.min_y, grid.max_y

