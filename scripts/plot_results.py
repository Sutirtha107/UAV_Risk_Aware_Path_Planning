# scripts/plot_results.py
import sys, os, csv
import numpy as np
import matplotlib.pyplot as plt

def read_risk_map(filename):
    try:
        return np.loadtxt(filename, delimiter=",")
    except Exception as e:
        print(f"Error reading risk map '{filename}': {e}")
        sys.exit(1)

def read_path(filename):
    pts = []
    try:
        with open(filename, newline="") as f:
            reader = csv.reader(f)
            first = next(reader, None)
          
            try:
                if first is not None:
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
        print(f"Error: path file not found: {filename}")
        return np.empty((0,2))
    except Exception as e:
        print(f"Error reading path '{filename}': {e}")
        return np.empty((0,2))
    return np.array(pts)

def infer_label_and_style(fname):
    name = os.path.basename(fname).lower()
    label = os.path.splitext(os.path.basename(fname))[0]
    if 'astar' in name and 'risk' not in name:
        return 'A* (shortest)', 'cyan', '-'
    if 'riska' in name or 'risk' in name or 'static' in name:
        return 'RiskA* (risk-aware)', 'magenta', '--'
    if 'adaptive' in name or 'repair' in name:
        return 'Adaptive (repair)', 'purple', '-.'
    # fallback
    return label, None, '-'

def plot_risk_and_paths(risk_file, path_files, output_file):
    riskmap = read_risk_map(risk_file)
    plt.figure(figsize=(8,8))

   
    plt.imshow(riskmap, origin='lower', cmap='YlOrRd_r', interpolation='nearest', vmin=0, vmax=1)
    cbar = plt.colorbar()
    cbar.set_label('Risk (0 = safe, 1 = no-fly)', rotation=270, labelpad=15)

    default_colors = ['cyan','magenta','purple','orange','blue','lime']
    color_idx = 0

    added_start_goal = False
    for pfile in path_files:
        path = read_path(pfile)
        if path.size == 0:
            print(f"Warning: no points to plot from {pfile}")
            continue
        label, color, ls = infer_label_and_style(pfile)
        if color is None:
            color = default_colors[color_idx % len(default_colors)]
            color_idx += 1

        plt.plot(path[:,1], path[:,0], color=color, linewidth=2.2, linestyle=ls, label=label)

       
        if not added_start_goal:
            plt.scatter(path[0,1], path[0,0], color='blue', s=40, zorder=4, label='Start')
            plt.scatter(path[-1,1], path[-1,0], color='green', s=40, zorder=4, label='Goal')
            added_start_goal = True

    plt.title("UAV Risk-Aware Path Planning")
    plt.gca().invert_yaxis() 
    plt.legend(loc='upper right', fontsize='small')
    plt.tight_layout()

    out_ext = os.path.splitext(output_file)[1].lower()
    if out_ext not in ['.png','.jpg','.jpeg','.pdf','.svg','.tif','.tiff','bmp','webp']:
        output_file = os.path.splitext(output_file)[0] + ".png"

    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"Figure saved to: {output_file}")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python scripts/plot_results.py <risk_map.csv> <path1.csv> [<path2.csv> ...] <output.png>")
        sys.exit(1)
    risk_file = sys.argv[1]
    output_file = sys.argv[-1]
    path_files = sys.argv[2:-1]
    plot_risk_and_paths(risk_file, path_files, output_file)
