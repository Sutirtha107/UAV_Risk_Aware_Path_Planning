from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class DynamicZone:
    """
    A moving/high-risk zone represented as a circle in grid space.

    The zone moves by (velocity_dr, velocity_dc) every time step and wraps at edges.
    """

    center_r: float
    center_c: float
    radius_cells: int = 3
    risk_add: float = 1.0
    velocity_dr: float = 0.5
    velocity_dc: float = 0.3


@dataclass(frozen=True)
class PlannerConfig:
    # -----------------------------
    # Real-world / OSM parameters
    # -----------------------------
    place_name: str = "IIT Kharagpur, India"
    bbox_size_m: float = 1000.0  # square area around the place centroid

    # -----------------------------
    # Grid parameters
    # -----------------------------
    cell_size_m: float = 10.0  # grid resolution in meters
    connectivity_8: bool = True

    # -----------------------------
    # Risk model parameters
    # -----------------------------
    alpha1: float = 0.7  # obstacle weight
    alpha2: float = 0.3  # population weight

    obstacle_radius_cells: int = 2  # smooth/dilate obstacle density
    pop_num_centers: int = 6
    pop_sigma_cells: float = 6.0
    risk_dynamic_floor: float = 0.0

    # -----------------------------
    # A* parameters
    # -----------------------------
    # Step cost uses: cost = (base_cost_per_step + risk_cost_per_step) * (risk is 0..1).
    # We keep a small base cost so A* remains well-behaved even if risk is zero.
    base_cost_per_step: float = 0.0
    risk_cost_per_step: float = 1.0
    heuristic_uses_distance_m: bool = True

    # A* can be run over a blocked mask; True means not passable.
    max_astar_expansions: int = 2_000_000

    # -----------------------------
    # Dynamic replanning parameters
    # -----------------------------
    enable_dynamic_replanning: bool = True
    replan_every_k_steps: int = 5
    dynamic_block_risk_threshold: float = 0.85  # dynamic risk above => blocked
    max_sim_steps: int = 3000

    # Optional: use a road graph to bias the population density simulation.
    use_road_network_for_population: bool = False

    # -----------------------------
    # Output parameters
    # -----------------------------
    altitude_m: float = 50.0
    outputs_dir: str = "outputs"

    # -----------------------------
    # Start/goal in lat/lon (optional)
    # -----------------------------
    # If not given, start/goal are auto-chosen to be relatively far apart and non-blocked.
    start_lat_lon: Optional[Tuple[float, float]] = None  # (lat, lon)
    goal_lat_lon: Optional[Tuple[float, float]] = None  # (lat, lon)

