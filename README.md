# Dynamic Risk-Aware Path Planning for UAVs (Thesis Prototype)

This repo contains a Python implementation of a dynamic, risk-aware path planner for UAVs in urban environments.

## Quick start

1. Create a virtual environment and install dependencies:
   - `pip install -r requirements.txt`
2. Run the demo:
   - `python -m uav_thesis.main`

The demo downloads OpenStreetMap building footprints for a place (default: `IIT Kharagpur, India`), builds a local grid, computes a risk map, plans a path with A* (8-direction), simulates dynamic risk zones, replans in real-time, smooths the path, then exports waypoints to CSV and plots results.

## Output files

- `outputs/waypoints.csv` (lat, lon, alt_m)
- `outputs/planner_figure.png`

