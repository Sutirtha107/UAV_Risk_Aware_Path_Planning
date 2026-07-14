from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .grid_creation import GridSpec, cell_center_xy


def bresenham_line_cells(
    r0: int,
    c0: int,
    r1: int,
    c1: int,
) -> List[Tuple[int, int]]:
    """
    Bresenham's line algorithm on a grid.

    Returns all grid cells intersected by the line segment connecting centers of (r0,c0)->(r1,c1),
    including both endpoints.
    """
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1

    r, c = r0, c0
    cells = [(r, c)]

    if dc > dr:
        # Swap roles: iterate over columns.
        err = (2 * dr) - dc
        while c != c1:
            c += sc
            if err >= 0:
                r += sr
                err -= 2 * dc
            err += 2 * dr
            cells.append((r, c))
    else:
        err = (2 * dc) - dr
        while r != r1:
            r += sr
            if err >= 0:
                c += sc
                err -= 2 * dr
            err += 2 * dc
            cells.append((r, c))
    return cells


def line_of_sight_smooth(
    path_cells: List[Tuple[int, int]],
    blocked_mask: np.ndarray,
) -> List[Tuple[int, int]]:
    """
    Greedy line-of-sight smoothing.
    Keep a subsequence of path nodes so consecutive nodes are visible without crossing blocked cells.
    """
    if len(path_cells) <= 2:
        return path_cells

    smoothed: List[Tuple[int, int]] = [path_cells[0]]
    i = 0

    while i < len(path_cells) - 1:
        r_i, c_i = path_cells[i]
        best_j = i + 1

        # Try to connect to the farthest reachable node.
        for j in range(len(path_cells) - 1, i, -1):
            r_j, c_j = path_cells[j]
            line_cells = bresenham_line_cells(r_i, c_i, r_j, c_j)
            blocked = False
            for rr, cc in line_cells:
                if blocked_mask[rr, cc]:
                    blocked = True
                    break
            if not blocked:
                best_j = j
                break

        smoothed.append(path_cells[best_j])
        i = best_j

    # Remove potential duplicates (can happen if consecutive equal cells occur).
    out: List[Tuple[int, int]] = []
    for cell in smoothed:
        if not out or out[-1] != cell:
            out.append(cell)
    return out


def interpolate_path_xy(
    path_cells: List[Tuple[int, int]],
    grid: GridSpec,
    interp_step_m: float,
) -> List[Tuple[float, float]]:
    """
    Interpolate between cell-center waypoints to generate dense (x,y) points in meters.
    """
    if len(path_cells) == 0:
        return []
    if len(path_cells) == 1:
        x, y = cell_center_xy(path_cells[0][0], path_cells[0][1], grid)
        return [(x, y)]

    points_xy: List[Tuple[float, float]] = []
    for i in range(len(path_cells) - 1):
        r0, c0 = path_cells[i]
        r1, c1 = path_cells[i + 1]
        x0, y0 = cell_center_xy(r0, c0, grid)
        x1, y1 = cell_center_xy(r1, c1, grid)

        seg_len = float(np.hypot(x1 - x0, y1 - y0))
        if seg_len <= 1e-9:
            continue
        n_steps = int(np.ceil(seg_len / float(interp_step_m)))
        n_steps = max(n_steps, 1)

        # Include start, exclude end to avoid duplicates (except final segment adds its end).
        t_vals = np.linspace(0.0, 1.0, n_steps, endpoint=False)
        for t in t_vals:
            points_xy.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    # Append final endpoint.
    rf, cf = path_cells[-1]
    xf, yf = cell_center_xy(rf, cf, grid)
    points_xy.append((xf, yf))
    return points_xy

