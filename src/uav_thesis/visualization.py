from __future__ import annotations

import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .grid_creation import GridSpec


def plot_buildings_risk_and_path(
    buildings_proj,
    risk_map: np.ndarray,
    grid: GridSpec,
    path_xy: List[Tuple[float, float]],
    outputs_dir: str,
    filename: str = "planner_figure.png",
    title: str = "Risk-Aware UAV Path Planning (Dynamic Replanning Demo)",
) -> str:
    """
    Plot:
      - buildings footprints outline
      - risk heatmap
      - planned/smoothed path
    """
    os.makedirs(outputs_dir, exist_ok=True)
    out_path = os.path.join(outputs_dir, filename)

    path_xs = [p[0] for p in path_xy]
    path_ys = [p[1] for p in path_xy]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left: Buildings + path
    ax0 = axes[0]
    if hasattr(buildings_proj, "boundary"):
        buildings_proj.boundary.plot(ax=ax0, color="black", linewidth=0.5)
    ax0.plot(path_xs, path_ys, color="tab:blue", linewidth=2, label="Smoothed path")
    ax0.set_title("Buildings and Planned Path")
    ax0.set_xlabel("X (m)")
    ax0.set_ylabel("Y (m)")
    ax0.set_aspect("equal", adjustable="box")
    ax0.legend()

    # Right: Risk heatmap
    ax1 = axes[1]
    min_x, max_x, min_y, max_y = grid.min_x, grid.max_x, grid.min_y, grid.max_y
    im = ax1.imshow(
        risk_map,
        origin="upper",
        extent=[min_x, max_x, min_y, max_y],
        cmap="hot",
        alpha=0.85,
        interpolation="nearest",
    )
    if hasattr(buildings_proj, "boundary"):
        buildings_proj.boundary.plot(ax=ax1, color="black", linewidth=0.3)
    ax1.plot(path_xs, path_ys, color="cyan", linewidth=2, label="Smoothed path")
    ax1.set_title("Risk Heatmap (Normalized)")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_aspect("equal", adjustable="box")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Risk (0..1)")
    ax1.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path

