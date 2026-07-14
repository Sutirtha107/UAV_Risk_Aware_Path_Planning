from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .a_star import a_star_search
from .config import DynamicZone, PlannerConfig
from .grid_creation import GridSpec
from .risk_model import normalize_to_unit_interval


@dataclass(frozen=True)
class ReplanningStep:
    t: int
    current_cell: Tuple[int, int]
    moved: bool


def _dynamic_risk_map_and_block(
    grid: GridSpec,
    base_risk_map: np.ndarray,
    center_rs: np.ndarray,
    center_cs: np.ndarray,
    radius_cells: np.ndarray,
    risk_add: np.ndarray,
    risk_floor: float,
    block_risk_threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return:
      risk_map_t: normalized combined risk in [0, 1]
      dynamic_block_mask_t: True if risk_map_t exceeds threshold
    """
    n_rows, n_cols = grid.n_rows, grid.n_cols
    rr, cc = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")

    dynamic_risk_add = np.zeros((n_rows, n_cols), dtype=float)
    for zc_r, zc_c, rad, add in zip(center_rs, center_cs, radius_cells, risk_add):
        dist2 = (rr - zc_r) ** 2 + (cc - zc_c) ** 2
        dynamic_risk_add += add * (dist2 <= (rad * rad))

    combined = base_risk_map + dynamic_risk_add
    risk_map_t = normalize_to_unit_interval(combined, floor=risk_floor)
    dynamic_block_mask_t = risk_map_t > block_risk_threshold
    return risk_map_t, dynamic_block_mask_t


def simulate_dynamic_replanning(
    config: PlannerConfig,
    grid: GridSpec,
    blocked_static_mask: np.ndarray,
    base_risk_map: np.ndarray,
    zones: List[DynamicZone],
    start_cell: Tuple[int, int],
    goal_cell: Tuple[int, int],
) -> Tuple[List[Tuple[int, int]], List[ReplanningStep]]:
    """
    Simulate UAV movement with periodic A* replanning under moving dynamic risk zones.

    The UAV attempts to follow the planned path for one grid step; then dynamics advance.
    If the next cell is blocked by the updated dynamic risk zone, the UAV stays and replans.
    """
    if len(zones) == 0:
        zones = [
            DynamicZone(
                center_r=float(grid.n_rows / 2),
                center_c=float(grid.n_cols / 2),
                radius_cells=3,
                risk_add=1.0,
                velocity_dr=0.5,
                velocity_dc=0.3,
            )
        ]

    k = len(zones)
    center_rs = np.array([z.center_r for z in zones], dtype=float)
    center_cs = np.array([z.center_c for z in zones], dtype=float)
    radius_cells = np.array([z.radius_cells for z in zones], dtype=float)
    risk_add = np.array([z.risk_add for z in zones], dtype=float)
    vel_dr = np.array([z.velocity_dr for z in zones], dtype=float)
    vel_dc = np.array([z.velocity_dc for z in zones], dtype=float)

    current = start_cell
    executed_path: List[Tuple[int, int]] = [current]
    history: List[ReplanningStep] = []

    # Initial environment at time t=0
    risk_map_t, dynamic_block_mask_t = _dynamic_risk_map_and_block(
        grid=grid,
        base_risk_map=base_risk_map,
        center_rs=center_rs,
        center_cs=center_cs,
        radius_cells=radius_cells,
        risk_add=risk_add,
        risk_floor=config.risk_dynamic_floor,
        block_risk_threshold=config.dynamic_block_risk_threshold,
    )
    blocked_t = np.logical_or(blocked_static_mask, dynamic_block_mask_t)

    path_cells: Optional[List[Tuple[int, int]]] = a_star_search(
        risk_map=risk_map_t,
        start_cell=current,
        goal_cell=goal_cell,
        blocked_mask=blocked_t,
        grid=grid,
        base_cost_per_step=config.base_cost_per_step,
        risk_cost_per_step=config.risk_cost_per_step,
        use_8_neighbors=config.connectivity_8,
        max_expansions=config.max_astar_expansions,
    ).path_cells

    # If the initial plan fails, stop early.
    if not path_cells or len(path_cells) < 2:
        return executed_path, history

    # Follow one step at a time; replan every k steps or when path invalidated.
    next_replan_in = 0
    for t in range(config.max_sim_steps):
        # Determine whether we should replan at this time step.
        if next_replan_in <= 0 or path_cells is None or len(path_cells) < 2:
            risk_map_t, dynamic_block_mask_t = _dynamic_risk_map_and_block(
                grid=grid,
                base_risk_map=base_risk_map,
                center_rs=center_rs,
                center_cs=center_cs,
                radius_cells=radius_cells,
                risk_add=risk_add,
                risk_floor=config.risk_dynamic_floor,
                block_risk_threshold=config.dynamic_block_risk_threshold,
            )
            blocked_t = np.logical_or(blocked_static_mask, dynamic_block_mask_t)
            path_cells = a_star_search(
                risk_map=risk_map_t,
                start_cell=current,
                goal_cell=goal_cell,
                blocked_mask=blocked_t,
                grid=grid,
                base_cost_per_step=config.base_cost_per_step,
                risk_cost_per_step=config.risk_cost_per_step,
                use_8_neighbors=config.connectivity_8,
                max_expansions=config.max_astar_expansions,
            ).path_cells
            if not path_cells or len(path_cells) < 2:
                return executed_path, history
            next_replan_in = config.replan_every_k_steps

        # Next cell along the current planned path.
        # path_cells always starts at current (replanned accordingly), so path_cells[1] exists.
        next_cell = path_cells[1]

        # Advance dynamics to t+1 (wrap within grid).
        center_rs_next = (center_rs + vel_dr) % float(grid.n_rows)
        center_cs_next = (center_cs + vel_dc) % float(grid.n_cols)

        risk_map_t1, dynamic_block_mask_t1 = _dynamic_risk_map_and_block(
            grid=grid,
            base_risk_map=base_risk_map,
            center_rs=center_rs_next,
            center_cs=center_cs_next,
            radius_cells=radius_cells,
            risk_add=risk_add,
            risk_floor=config.risk_dynamic_floor,
            block_risk_threshold=config.dynamic_block_risk_threshold,
        )
        blocked_t1 = np.logical_or(blocked_static_mask, dynamic_block_mask_t1)

        if blocked_t1[next_cell]:
            # UAV cannot move; it "waits" while time advances.
            center_rs = center_rs_next
            center_cs = center_cs_next
            next_replan_in -= 1
            history.append(ReplanningStep(t=t, current_cell=current, moved=False))
            continue

        # Move.
        current = next_cell
        executed_path.append(current)
        center_rs = center_rs_next
        center_cs = center_cs_next
        next_replan_in -= 1
        history.append(ReplanningStep(t=t, current_cell=current, moved=True))

        if current == goal_cell:
            break

        # Shrink the path so subsequent calls use a path that starts at the new current cell.
        # (This reduces computation when we follow the same plan.)
        try:
            idx_in_path = path_cells.index(current)
            path_cells = path_cells[idx_in_path:]
        except ValueError:
            # If current isn't on the planned path, we will replan next step.
            path_cells = None

    return executed_path, history

