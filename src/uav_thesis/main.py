from __future__ import annotations

import argparse
import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .a_star import a_star_search
from .config import DynamicZone, PlannerConfig
from .data_loading import get_place_and_buildings, load_road_graph_from_osm
from .dynamic_replanning import simulate_dynamic_replanning
from .geo_transform import (
    cells_to_xy_waypoints,
    latlon_to_xy,
    xy_points_to_latlon_waypoints,
)
from .grid_creation import cell_center_xy, create_grid, xy_to_cell
from .path_optimization import interpolate_path_xy, line_of_sight_smooth
from .risk_model import create_risk_map, find_nearest_free_cell
from .visualization import plot_buildings_risk_and_path


def _parse_latlon_pair(s: Optional[str]) -> Optional[Tuple[float, float]]:
    if s is None:
        return None
    parts = s.split(",")
    if len(parts) != 2:
        raise ValueError("Expected lat,lon format, e.g. --start-latlon '22.3052,87.3087'")
    lat = float(parts[0].strip())
    lon = float(parts[1].strip())
    return lat, lon


def _default_dynamic_zones(grid) -> List[DynamicZone]:
    # Two moving risk zones to demonstrate dynamic replanning.
    return [
        DynamicZone(
            center_r=float(grid.n_rows / 2),
            center_c=float(grid.n_cols / 2),
            radius_cells=4,
            risk_add=1.0,
            velocity_dr=0.6,
            velocity_dc=0.2,
        ),
        DynamicZone(
            center_r=float(grid.n_rows / 3),
            center_c=float(grid.n_cols * 0.75),
            radius_cells=3,
            risk_add=0.8,
            velocity_dr=-0.4,
            velocity_dc=0.35,
        ),
    ]


def _choose_start_goal_cells(
    grid,
    blocked_static_mask: np.ndarray,
    crs_projected: object,
    start_lat_lon: Optional[Tuple[float, float]],
    goal_lat_lon: Optional[Tuple[float, float]],
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    if start_lat_lon is not None and goal_lat_lon is not None:
        s_lat, s_lon = start_lat_lon
        g_lat, g_lon = goal_lat_lon
        s_x, s_y = latlon_to_xy(s_lat, s_lon, crs_projected=crs_projected)
        g_x, g_y = latlon_to_xy(g_lat, g_lon, crs_projected=crs_projected)
        start_cell = xy_to_cell(s_x, s_y, grid)
        goal_cell = xy_to_cell(g_x, g_y, grid)
    else:
        # Auto-choice: pick two far-apart cells while staying inside the grid.
        # row=0 is north; row=n_rows-1 is south.
        margin_r = max(2, int(0.1 * grid.n_rows))
        margin_c = max(2, int(0.1 * grid.n_cols))
        start_guess = (grid.n_rows - 1 - margin_r, margin_c)
        goal_guess = (margin_r, grid.n_cols - 1 - margin_c)
        start_cell = grid.clamp_cell(*start_guess)
        goal_cell = grid.clamp_cell(*goal_guess)
        # Ensure they are distinct for very small grids.
        if start_cell == goal_cell:
            goal_cell = grid.clamp_cell(start_cell[0] - 1, min(grid.n_cols - 1, start_cell[1] + 1))

    start_cell = find_nearest_free_cell(start_cell, blocked_static_mask)
    goal_cell = find_nearest_free_cell(goal_cell, blocked_static_mask)
    return start_cell, goal_cell


def _save_waypoints_csv(waypoints_latlon_alt: List[Tuple[float, float, float]], outputs_dir: str) -> str:
    os.makedirs(outputs_dir, exist_ok=True)
    df = pd.DataFrame(waypoints_latlon_alt, columns=["lat", "lon", "alt_m"])
    out_path = os.path.join(outputs_dir, "waypoints.csv")
    df.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamic Risk-Aware Path Planning UAV Thesis Demo")
    parser.add_argument("--place-name", type=str, default="IIT Kharagpur, India")
    parser.add_argument("--bbox-size-m", type=float, default=1000.0)
    parser.add_argument("--cell-size-m", type=float, default=10.0)
    parser.add_argument("--alpha1", type=float, default=0.7)
    parser.add_argument("--alpha2", type=float, default=0.3)
    parser.add_argument("--obstacle-radius-cells", type=int, default=2)
    parser.add_argument("--pop-num-centers", type=int, default=6)
    parser.add_argument("--pop-sigma-cells", type=float, default=6.0)
    parser.add_argument("--altitude-m", type=float, default=50.0)
    parser.add_argument("--outputs-dir", type=str, default="outputs")

    parser.add_argument("--start-latlon", type=str, default=None, help="lat,lon for start (EPSG:4326)")
    parser.add_argument("--goal-latlon", type=str, default=None, help="lat,lon for goal (EPSG:4326)")

    parser.add_argument("--max-sim-steps", type=int, default=3000)
    parser.add_argument("--replan-every-k-steps", type=int, default=5)
    parser.add_argument("--dynamic-block-risk-threshold", type=float, default=0.85)
    parser.add_argument(
        "--use-road-network-for-population",
        action="store_true",
        help="If enabled, bias the simulated population density toward areas near OSM roads.",
    )

    args = parser.parse_args()

    start_lat_lon = _parse_latlon_pair(args.start_latlon)
    goal_lat_lon = _parse_latlon_pair(args.goal_latlon)

    config = PlannerConfig(
        place_name=args.place_name,
        bbox_size_m=args.bbox_size_m,
        cell_size_m=args.cell_size_m,
        alpha1=args.alpha1,
        alpha2=args.alpha2,
        obstacle_radius_cells=args.obstacle_radius_cells,
        pop_num_centers=args.pop_num_centers,
        pop_sigma_cells=args.pop_sigma_cells,
        altitude_m=args.altitude_m,
        outputs_dir=args.outputs_dir,
        enable_dynamic_replanning=True,
        replan_every_k_steps=args.replan_every_k_steps,
        dynamic_block_risk_threshold=args.dynamic_block_risk_threshold,
        max_sim_steps=args.max_sim_steps,
        start_lat_lon=start_lat_lon,
        goal_lat_lon=goal_lat_lon,
        use_road_network_for_population=args.use_road_network_for_population,
    )

    os.makedirs(config.outputs_dir, exist_ok=True)

    # 1) Data loading (OSM buildings + projected centroid CRS)
    (cx, cy), crs_projected, buildings_proj = get_place_and_buildings(config.place_name)
    # Ensure we do not explode memory on huge building downloads.
    buildings_proj = buildings_proj[~buildings_proj.geometry.is_empty].copy()

    # 2) Grid creation
    grid = create_grid(
        centroid_xy=(cx, cy),
        bbox_size_m=config.bbox_size_m,
        cell_size_m=config.cell_size_m,
    )

    # 3) Risk map creation (static)
    road_cell_centers = None
    if config.use_road_network_for_population:
        # Extract a road graph and convert its nodes into candidate grid cell centers.
        G_road = load_road_graph_from_osm(config.place_name, network_type="drive")
        road_cells: List[Tuple[int, int]] = []
        for _n, data in G_road.nodes(data=True):
            x = data.get("x", None)
            y = data.get("y", None)
            if x is None or y is None:
                continue
            # Only keep nodes falling inside our local grid bounds.
            if x < grid.min_x or x > grid.max_x or y < grid.min_y or y > grid.max_y:
                continue
            r, c = xy_to_cell(float(x), float(y), grid)
            road_cells.append((r, c))
        if len(road_cells) > 0:
            road_cell_centers = np.array(road_cells, dtype=int)

    risk_components = create_risk_map(
        grid=grid,
        buildings_proj=buildings_proj,
        alpha1=config.alpha1,
        alpha2=config.alpha2,
        obstacle_radius_cells=config.obstacle_radius_cells,
        pop_num_centers=config.pop_num_centers,
        pop_sigma_cells=config.pop_sigma_cells,
        risk_floor=config.risk_dynamic_floor,
        rng_seed=42,
        road_cell_centers=road_cell_centers,
    )
    base_risk_map = risk_components.risk_map
    blocked_static_mask = risk_components.obstacle_mask.copy()

    # 4) Start & goal selection
    start_cell, goal_cell = _choose_start_goal_cells(
        grid=grid,
        blocked_static_mask=blocked_static_mask,
        crs_projected=crs_projected,
        start_lat_lon=config.start_lat_lon,
        goal_lat_lon=config.goal_lat_lon,
    )

    # 5) Dynamic risk-aware planning with replanning
    zones = _default_dynamic_zones(grid)
    executed_cells, _history = simulate_dynamic_replanning(
        config=config,
        grid=grid,
        blocked_static_mask=blocked_static_mask,
        base_risk_map=base_risk_map,
        zones=zones,
        start_cell=start_cell,
        goal_cell=goal_cell,
    )

    # Fallback if dynamic replanning failed.
    if executed_cells is None or len(executed_cells) < 2:
        # Plan once on the base risk map with static obstacles only.
        path_res = a_star_search(
            risk_map=base_risk_map,
            start_cell=start_cell,
            goal_cell=goal_cell,
            blocked_mask=blocked_static_mask,
            grid=grid,
            base_cost_per_step=config.base_cost_per_step,
            risk_cost_per_step=config.risk_cost_per_step,
            use_8_neighbors=config.connectivity_8,
            max_expansions=config.max_astar_expansions,
        )
        executed_cells = path_res.path_cells or []

    # 6) Path optimization (smoothing + interpolation)
    smoothed_cells = line_of_sight_smooth(executed_cells, blocked_static_mask)
    interp_step_m = max(config.cell_size_m / 2.0, 1.0)
    path_xy = interpolate_path_xy(smoothed_cells, grid, interp_step_m=interp_step_m)

    # 7) Convert to lat/lon/alt and export CSV (MATLAB/UAV-toolbox friendly)
    waypoints = xy_points_to_latlon_waypoints(
        points_xy=path_xy,
        crs_projected=crs_projected,
        altitude_m=config.altitude_m,
    )
    csv_path = _save_waypoints_csv(waypoints, outputs_dir=config.outputs_dir)

    # 8) Visualization
    fig_path = plot_buildings_risk_and_path(
        buildings_proj=buildings_proj,
        risk_map=base_risk_map,
        grid=grid,
        path_xy=path_xy,
        outputs_dir=config.outputs_dir,
        filename="planner_figure.png",
    )

    print("=== Planning complete ===")
    print(f"Place: {config.place_name}")
    print(f"Grid: {grid.n_rows} x {grid.n_cols} cells @ {config.cell_size_m} m")
    print(f"Start cell: {start_cell}")
    print(f"Goal cell: {goal_cell}")
    print(f"Executed path cells: {len(executed_cells)}")
    print(f"Smoothed waypoints: {len(path_xy)}")
    print(f"Waypoints CSV: {csv_path}")
    print(f"Figure: {fig_path}")


if __name__ == "__main__":
    main()

