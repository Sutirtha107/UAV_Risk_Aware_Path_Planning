# Dynamic Risk-Aware Path Planning for UAVs

This repository contains a Python implementation of a dynamic, risk-aware path planner for Unmanned Aerial Vehicles (UAVs) in urban environments. The prototype aims to calculate the safest and most efficient flight paths by balancing path length against environmental risks.

## Overview

UAV path planning in urban areas must contend with numerous obstacles and dynamic risk zones (such as pop-up no-fly zones, varying weather patterns, or moving ground hazards). This project simulates an end-to-end pipeline:
- **Map Generation:** Downloads OpenStreetMap building footprints for a specified location (default: `IIT Kharagpur, India`) and builds a local grid.
- **Risk Assessment:** Computes a static risk map based on the urban geometry.
- **Pathfinding:** Compares standard A*, Risk-Aware A*, and Adaptive A* algorithms.
- **Dynamic Replanning:** Simulates dynamic risk zones and dynamically replans paths in real-time.
- **Smoothing:** Smooths the planned path for realistic UAV trajectories.

## Results & Visualizations

The planner is evaluated on multiple metrics including path length, average risk, and computational time. The algorithm trades off a slight increase in path length for a significant reduction in risk.

### Path Comparison
*Standard A* (shortest path) vs Risk-Aware A* (safest path) vs Adaptive A**
![Map Paths Comparison](assets/map_paths_comparison.png)

### Metrics Comparison
**Performance comparison among the algorithms:**
- **A*:** Length=77.78, AvgRisk=0.2415, Time(µs)=40.06
- **RiskA*:** Length=84.23, AvgRisk=0.0585, Time(µs)=82.87
- **Adaptive:** Length=86.57, AvgRisk=0.1330, Time(µs)=15.00

![Metrics Comparison](assets/metrics_comparison.png)

### Risk Map & Planning
Visualizations showing the underlying risk map generated for the urban environment and the overall planner figure showing waypoints and risk gradients.

**Urban Risk Map**
![Risk Map](assets/riskmap.png)

**Planner Figure Output**
![Planner Figure](assets/planner_figure.png)


## Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Sutirtha107/UAV_Risk_Aware_Path_Planning.git
   cd UAV_Risk_Aware_Path_Planning
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the simulation:**
   ```bash
   python -m uav_thesis.main
   ```

## Output Files

The simulation automatically generates Several output files in the `outputs/` directory:
- `outputs/waypoints.csv`: Contains the final smoothed UAV trajectory (latitude, longitude, altitude in meters).
- `outputs/planner_figure.png`: Visual output of the planned path.
- `results/`: Contains detailed performance metrics and visual plots of the paths and algorithms compared.
