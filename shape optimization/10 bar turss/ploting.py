import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


def plot_convergence_point():
    # Read data
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, "fireflies results.xlsx")
    df = pd.read_excel(file_path)

    # Handle infinite and invalid weights
    df['weight'] = pd.to_numeric(df['weight'], errors='coerce')
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=['weight'])

    iterations = df[df.columns[0]]

    # Calculate cumulative minimum (best weight found so far)
    weights = df['weight'].values

    # min_index = weights.argmin()
    # min_weight = weights[min_index]
    # weights[min_index:] = weights[min_index]
    weights = np.minimum.accumulate(weights)
    min_index = weights.argmin()
    min_weight = weights[min_index]
    print(min_index)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(iterations, weights, linewidth=2,
             color='steelblue', label='Best weight')
    plt.axhline(y=min_weight, color='green', linestyle='--', linewidth=1.5,
                label=f'Optimum: {min_weight:.2f} lb')
    plt.axvline(x=min_index, color='red', linestyle='--', linewidth=1, alpha=0.6,
                label=f'Found at iteration {min_index}')

    plt.xlabel("Iterations", fontsize=12, fontweight='bold')
    plt.ylabel("Weight (lb)", fontsize=12, fontweight='bold')
    plt.title("Firefly Algorithm Convergence - Truss Optimization",
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()

    # Save
    output_path = os.path.join(base_dir, "convergence_point.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Convergence point saved: {output_path}")
    print(
        f"Optimal weight: {min_weight:.2f} lb (found at iteration {min_index})")

    plt.show()


def plot_topologies():
    # Read data
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, "fireflies results.xlsx")
    df = pd.read_excel(file_path)

    # Handle infinite and invalid weights
    df['weight'] = pd.to_numeric(df['weight'], errors='coerce')
    df['weight'] = df['weight'].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=['weight'])

    # Sort by weight so lowest comes first
    df_sorted = df.sort_values('weight')

    # Drop duplicate bar configurations, keep lowest weight for each
    df_unique = df_sorted.drop_duplicates(subset=['bars'], keep='first')

    # --- Extract top 3 unique rows ---
    top3 = df_unique.iloc[:4]

    # --- Plot each topology ---
    fig, axes = plt.subplots(1, 4, figsize=(18, 6))

    for idx, (row_index, row) in enumerate(top3.iterrows()):
        # Parse bars
        bar_values = np.fromstring(row['bars'].strip('[]'), sep=' ')
        bar_arr = bar_values.reshape(-1, 2).astype(int)

        # Parse nodes
        node_values = np.fromstring(row['new_node'].strip('[]'), sep=' ')
        node_arr = node_values.reshape(-1, 2).astype(int)

        # Plot nodes
        axes[idx].scatter(node_arr[:, 0], node_arr[:, 1],
                          s=50, c='blue', label="Nodes")

        # Plot bars
        for i, j in bar_arr:
            axes[idx].plot([node_arr[i, 0], node_arr[j, 0]],
                           [node_arr[i, 1], node_arr[j, 1]], c='black')

        axes[idx].set_title(f"Topology {idx+1}\nWeight={row['weight']}")
        axes[idx].legend()

    plt.tight_layout()
    output_path = os.path.join(base_dir, "top3_min_topologies.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Top 3 unique min-weight topologies saved at: {output_path}")
    plt.show()


def convo_plot():
    # Convert list of dicts to DataFrame
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, "fireflies conversion results.xlsx")
    df = pd.read_excel(file_path)

    iterations = df["iteration"].values
    weights = df["weight"].values
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # Cumulative minimum (best weight found so far)
    best_so_far = np.minimum.accumulate(weights)

    # Find optimum point
    min_index = np.argmin(best_so_far)
    min_weight = best_so_far[min_index]

    # Plot
    plt.figure(figsize=(6, 6))
    plt.plot(iterations, best_so_far, linewidth=2,
             color='steelblue', label='Best Weight')
    plt.axhline(y=min_weight, color='green', linestyle='--', linewidth=1.5,
                label=f'Optimum: {min_weight:.4f} lb')
    plt.axvline(x=iterations[min_index], color='red', linestyle='--',
                linewidth=1, alpha=0.6,
                label=f'Found at iteration {iterations[min_index]}')
    plt.scatter(iterations[min_index], min_weight,
                color='red', zorder=5, s=80)

    plt.xlabel("Iteration", fontsize=12, fontweight='bold')
    plt.ylabel("Weight (lb)", fontsize=12, fontweight='bold')
    plt.title("Firefly Algorithm Convergence - Truss Optimization",
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.ylim(2650, 3500)
    plt.tight_layout()

    plt.tight_layout()
    output_path = os.path.join(
        base_dir, "Firefly Algorithm Convergence - Truss Optimization.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    # print(f"Top 3 unique min-weight topologies saved at: {output_path}")
    plt.show()


convo_plot()
