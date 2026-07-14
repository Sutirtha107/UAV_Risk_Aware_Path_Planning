from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .grid_creation import GridSpec


@dataclass(frozen=True)
class AStarResult:
    path_cells: Optional[List[Tuple[int, int]]]
    expansions: int
    total_cost: float


def _heuristic_euclidean_m(
    r: int,
    c: int,
    gr: int,
    gc: int,
    grid: GridSpec,
) -> float:
    dr_cells = gr - r
    dc_cells = gc - c
    return float(grid.cell_size_m) * float(np.hypot(dr_cells, dc_cells))


def a_star_search(
    risk_map: np.ndarray,
    start_cell: Tuple[int, int],
    goal_cell: Tuple[int, int],
    blocked_mask: np.ndarray,
    grid: GridSpec,
    base_cost_per_step: float = 0.0,
    risk_cost_per_step: float = 1.0,
    use_8_neighbors: bool = True,
    max_expansions: int = 2_000_000,
) -> AStarResult:
    """
    Risk-aware A* on a grid.

    Cost model:
      step_cost = step_length * (base_cost_per_step + risk_cost_per_step * risk[next_cell])
    where `risk[next_cell]` is assumed normalized to [0, 1].
    """
    n_rows, n_cols = grid.n_rows, grid.n_cols
    sr, sc = start_cell
    gr, gc = goal_cell

    if blocked_mask[sr, sc] or blocked_mask[gr, gc]:
        return AStarResult(path_cells=None, expansions=0, total_cost=float("inf"))

    # Precompute neighbor offsets.
    if use_8_neighbors:
        neighbor_offsets = [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ]
    else:
        neighbor_offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)]

    # Distances in meters for each offset.
    step_lengths = {}
    for dr, dc in neighbor_offsets:
        step_lengths[(dr, dc)] = grid.cell_size_m * float(np.hypot(dr, dc))

    # A* arrays.
    inf = float("inf")
    g_score = np.full((n_rows, n_cols), inf, dtype=float)
    g_score[sr, sc] = 0.0
    came_from: dict[int, Tuple[int, int]] = {}

    def idx(rr: int, cc: int) -> int:
        return rr * n_cols + cc

    open_heap: list[tuple[float, float, int]] = []
    h0 = _heuristic_euclidean_m(sr, sc, gr, gc, grid)
    heapq.heappush(open_heap, (h0, 0.0, idx(sr, sc)))

    expansions = 0

    while open_heap:
        f_curr, g_curr, curr_i = heapq.heappop(open_heap)
        r = curr_i // n_cols
        c = curr_i % n_cols

        expansions += 1
        if expansions > max_expansions:
            break

        if (r, c) == (gr, gc):
            # Reconstruct path
            total_cost = float(g_curr)
            path_rev = [(gr, gc)]
            ci = idx(gr, gc)
            while ci in came_from:
                pr, pc = came_from[ci]
                path_rev.append((pr, pc))
                ci = idx(pr, pc)
            path_rev.reverse()
            return AStarResult(path_cells=path_rev, expansions=expansions, total_cost=total_cost)

        # If we popped an out-of-date entry, skip.
        if g_curr > g_score[r, c] + 1e-12:
            continue

        for dr, dc in neighbor_offsets:
            nr = r + dr
            nc = c + dc
            if nr < 0 or nr >= n_rows or nc < 0 or nc >= n_cols:
                continue
            if blocked_mask[nr, nc]:
                continue

            step_len = step_lengths[(dr, dc)]
            risk_next = float(risk_map[nr, nc])
            step_cost = step_len * (base_cost_per_step + risk_cost_per_step * risk_next)
            tentative_g = g_curr + step_cost

            if tentative_g + 1e-12 < g_score[nr, nc]:
                g_score[nr, nc] = tentative_g
                came_from[idx(nr, nc)] = (r, c)
                h = _heuristic_euclidean_m(nr, nc, gr, gc, grid)
                f = tentative_g + h
                heapq.heappush(open_heap, (f, tentative_g, idx(nr, nc)))

    return AStarResult(path_cells=None, expansions=expansions, total_cost=float("inf"))

