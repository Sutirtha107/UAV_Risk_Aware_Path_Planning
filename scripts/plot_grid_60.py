#!/usr/bin/env python3
# scripts/plot_grid_60.py
# Plot a 60x60 grid-style risk heatmap with cell borders + overlay paths.
# Usage:
#   python scripts/plot_grid_60.py results/risk_map.csv results/path_astar.csv results/path_static.csv out.png

import sys, os, csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker

TARGET_N = 60  # force display grid size 60x60

def read_risk_map(filename):
    arr = np.loadtxt(filename, delimiter=",")
    return np.array(arr, dtype=float)

def resample_to_target(arr, target_n=TARGET_N):
    """Resample (nearest) to target_n x target_n for visualization consistency."""
    if arr.shape[0] == target_n and arr.shape[1] == target_n:
        return arr
    # use simple nearest-neighbor resizing (no dependency on cv2/scipy)
    old_n0, old_n1 = arr.shape
    xi = (np.arange(target_n) * old_n0 / target_n).astype(int)
    yi = (np.arange(target_n) * old_n1 / target_n).astype(int)
    xi = np.clip(xi, 0, old_n0 - 1)
    yi = np.clip(yi, 0, old_n1 - 1)
    out = arr[np.ix_(xi, yi)]
    return out

def read_path(filename):
    pts = []
    try:
        with open(filename, newline='') as f:
            reader = csv.reader(f)
            first = next(reader, None)
            if first is None:
                return np.empty((0,2), int)
            # attempt to parse first row; if header, skip
            try:
                float(first[0]); float(first[1])
                pts.append([int(float(first[0])), int(float(first[1]))])
            except:
                pass
            for row in reader:
                if len(row) >= 2:
                    try:
                        pts.append([int(float(row[0])), int(float(row[1]))])
                    except:
                        continue
    except FileNotFoundError:
        return np.empty((0,2), int)
    return np.array(pts, dtype=int)

def infer_label_and_style(fname):
    name = os.path.basename(fname).lower()
    if 'astar' in name and 'risk' not in name:
        return 'A* (shortest)', 'tab:blue', '-'
    if 'riska' in name or ('risk' in name and 'static' in name) or 'static' in name:
        return 'RiskA* (risk-aware)', 'tab:orange', '--'
    if 'adaptive' in name or 'repair' in name:
        return 'Adaptive (repair)', 'tab:purple', '-.'
    return os.path.splitext(os.path.basename(fname))[0], 'tab:green', '-'

def plot_grid_map(riskmap60, path_files, out_filename, title="UAV Path over Risk Map (60x60)"):
    nrows, ncols = riskmap60.shape
    assert nrows == TARGET_N and ncols == TARGET_N

    fig, ax = plt.subplots(1,1, figsize=(7,7))
    # cell corners coordinates
    x = np.arange(0, ncols+1)
    y = np.arange(0, nrows+1)

    # pcolormesh for crisp cells
    pcm = ax.pcolormesh(x, y, riskmap60, cmap='YlOrRd_r', vmin=0.0, vmax=1.0, shading='auto')

    # draw thin grid lines for each cell (subtle)
    ax.set_xticks(np.arange(0, ncols+1, 1.0))
    ax.set_yticks(np.arange(0, nrows+1, 1.0))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(which='major', color='gray', linestyle=':', linewidth=0.35, alpha=0.55)

    # overlay paths
    added_start_goal = False
    for pfile in path_files:
        path = read_path(pfile)
        if path.size == 0:
            print(f"Warning: no points in {pfile}")
            continue
        # If path resolution != 60, we scale coordinates proportionally to 60
        max_row = np.max(path[:,0]) if path.size else TARGET_N-1
        max_col = np.max(path[:,1]) if path.size else TARGET_N-1
        label, color, ls = infer_label_and_style(pfile)

        # If the path grid is same shape (target) we plot directly
        # If not, rescale indices to [0, TARGET_N-1]
        rows = path[:,0].astype(float)
        cols = path[:,1].astype(float)
        if max_row != TARGET_N-1 or max_col != TARGET_N-1:
            rows = rows * (TARGET_N-1) / max(1, max_row)
            cols = cols * (TARGET_N-1) / max(1, max_col)

        # shift by 0.5 to center inside cell
        ax.plot(cols + 0.5, rows + 0.5, color=color, linestyle=ls, linewidth=2.4, label=label, zorder=5)

        if not added_start_goal:
            ax.scatter(cols[0] + 0.5, rows[0] + 0.5, s=80, c='green', edgecolor='k', zorder=6, label='Start')
            ax.scatter(cols[-1] + 0.5, rows[-1] + 0.5, s=80, c='black', edgecolor='k', zorder=6, label='Goal')
            added_start_goal = True

    ax.set_xlim(0, ncols)
    ax.set_ylim(0, nrows)
    ax.set_aspect('equal')
    ax.invert_yaxis()   # keep origin top-left like grid indexing
    ax.set_title(title, fontsize=13, pad=12)

    # colorbar
    cbar = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Risk value (0 = safe, 1 = no-fly)", rotation=270, labelpad=15)
    ax.legend(loc='lower right', fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(out_filename, dpi=220, bbox_inches='tight')
    print("Saved:", out_filename)
    plt.close(fig)

def main():
    if len(sys.argv) < 4:
        print("Usage: python scripts/plot_grid_60.py <risk_map.csv> <path1.csv> [<path2.csv> ...] <out.png>")
        sys.exit(1)

    args = sys.argv[1:]
    out = args[-1]
    risk_file = args[0]
    path_files = args[1:-1]

    risk = read_risk_map(risk_file)
    risk60 = resample_to_target(risk, TARGET_N)
    # clip to [0,1]
    risk60 = np.clip(risk60, 0.0, 1.0)

    plot_grid_map(risk60, path_files, out)

if __name__ == "__main__":
    main()
