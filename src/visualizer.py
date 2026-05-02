"""
Visualize the supply chain network and optimization results.

Produces:
    - network_solution.png : network graph showing open warehouses and flows
    - sensitivity_plot.png : how total cost changes with demand scaling

Author: Yongyan Zhang
"""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import copy
from pathlib import Path

from data_loader import load_instance
from deterministic_model import build_deterministic_model, solve_model


def plot_network_solution(instance, summary, save_path=None):
    """Plot the optimal supply chain network layout."""
    G = nx.DiGraph()

    # Position layout: plants left, warehouses middle, customers right
    pos = {}
    n_p = len(instance['plants'])
    n_w = len(instance['warehouses'])
    n_c = len(instance['customers'])

    for i, p in enumerate(instance['plants']):
        pos[p['id']] = (0, -i * 2 + n_p)
        G.add_node(p['id'], type='plant')

    for j, w in enumerate(instance['warehouses']):
        pos[w['id']] = (3, -j * 1.5 + n_w * 0.75)
        G.add_node(w['id'], type='warehouse',
                   opened=(w['id'] in summary['warehouses_opened']))

    for k, c in enumerate(instance['customers']):
        pos[c['id']] = (6, -k + n_c / 2)
        G.add_node(c['id'], type='customer')

    # Add edges from the flow tables
    for _, row in summary['flow_plant_warehouse'].iterrows():
        G.add_edge(row['plant'], row['warehouse'], flow=row['flow'])

    for _, row in summary['flow_warehouse_customer'].iterrows():
        G.add_edge(row['warehouse'], row['customer'], flow=row['flow'])

    # Draw
    fig, ax = plt.subplots(figsize=(12, 8))

    plant_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'plant']
    opened_wh = [n for n, d in G.nodes(data=True)
                 if d.get('type') == 'warehouse' and d.get('opened')]
    closed_wh = [n for n, d in G.nodes(data=True)
                 if d.get('type') == 'warehouse' and not d.get('opened')]
    cust_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'customer']

    nx.draw_networkx_nodes(G, pos, nodelist=plant_nodes,
                           node_color='#2E75B6', node_size=1200,
                           node_shape='s', label='Plant', ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=opened_wh,
                           node_color='#548235', node_size=1400,
                           node_shape='o', label='Warehouse (open)', ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=closed_wh,
                           node_color='lightgray', node_size=800,
                           node_shape='o', alpha=0.5,
                           label='Warehouse (closed)', ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=cust_nodes,
                           node_color='#C55A11', node_size=600,
                           node_shape='^', label='Customer', ax=ax)

    edges = [(u, v) for u, v in G.edges()]
    weights = [G[u][v]['flow'] / 50 for u, v in edges]
    nx.draw_networkx_edges(G, pos, edgelist=edges, width=weights,
                           alpha=0.6, arrows=True, arrowsize=10, ax=ax)

    nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold', ax=ax)

    ax.set_title(f"Optimal Supply Chain Network  (Total Cost: ${summary['total_cost']:,.0f})",
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    ax.axis('off')
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


def sensitivity_analysis(instance, scales=None, save_path=None):
    """
    Scale demand from 70% to 130%, re-solve, plot total cost.
    """
    if scales is None:
        scales = np.linspace(0.7, 1.3, 13)

    results = []
    for s in scales:
        inst = copy.deepcopy(instance)
        for c in inst['customers']:
            c['demand'] = int(c['demand'] * s)

        m = build_deterministic_model(inst)
        summary = solve_model(m, verbose=False)
        if summary is None:
            results.append({'scale': s, 'cost': np.nan, 'n_wh': np.nan})
            continue

        results.append({
            'scale': s,
            'cost': summary['total_cost'],
            'n_wh': len(summary['warehouses_opened']),
            'open_set': tuple(sorted(summary['warehouses_opened'])),
        })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Filter out infeasible points for plotting
    feasible = [r for r in results if not np.isnan(r['cost'])]
    scales_f = [r['scale'] for r in feasible]
    costs_f = [r['cost'] for r in feasible]
    n_whs_f = [r['n_wh'] for r in feasible]

    ax1.plot(scales_f, costs_f, marker='o', color='#2E75B6', linewidth=2)
    ax1.set_xlabel('Demand scale')
    ax1.set_ylabel('Total cost ($)')
    ax1.set_title('Sensitivity of Total Cost to Demand Scaling')
    ax1.grid(alpha=0.3)
    ax1.axvline(1.0, color='gray', linestyle='--', alpha=0.5)

    ax2.step(scales_f, n_whs_f, where='mid', marker='s', color='#548235', linewidth=2)
    ax2.set_xlabel('Demand scale')
    ax2.set_ylabel('# Warehouses opened')
    ax2.set_title('How Many Warehouses Should Be Opened?')
    ax2.grid(alpha=0.3)
    ax2.axvline(1.0, color='gray', linestyle='--', alpha=0.5)
    if n_whs_f:
        ax2.set_yticks(range(0, max(n_whs_f) + 2))

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig, results


if __name__ == '__main__':
    instance_path = Path(__file__).parent.parent / 'data' / 'instance_small.json'
    instance = load_instance(instance_path)

    # Solve and visualize baseline
    print("Solving deterministic baseline...")
    model = build_deterministic_model(instance)
    summary = solve_model(model, verbose=False)

    results_dir = Path(__file__).parent.parent / 'results'
    plot_network_solution(instance, summary,
                          save_path=results_dir / 'network_solution.png')

    # Sensitivity
    print("\nRunning sensitivity analysis...")
    fig, results = sensitivity_analysis(instance,
                                         save_path=results_dir / 'sensitivity_plot.png')

    print("\nSensitivity table:")
    for r in results:
        if np.isnan(r['cost']):
            print(f"  scale={r['scale']:.2f}  INFEASIBLE (capacity insufficient)")
        else:
            print(f"  scale={r['scale']:.2f}  cost=${r['cost']:>10,.0f}  "
                  f"n_wh={r['n_wh']}  open={r.get('open_set', 'N/A')}")
