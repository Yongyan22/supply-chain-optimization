"""
Data loader for supply chain network design instances.

Author: Yongyan Zhang
"""

import json
import numpy as np
from pathlib import Path


def load_instance(filepath):
    """
    Load a supply chain instance from JSON.

    Expected JSON structure:
        plants:     list of dicts with 'id', 'capacity', 'production_cost'
        warehouses: list of dicts with 'id', 'fixed_cost', 'throughput_capacity'
        customers:  list of dicts with 'id', 'demand'
        transport_cost_pw: 2D list, plant-to-warehouse unit cost
        transport_cost_wc: 2D list, warehouse-to-customer unit cost
    """
    with open(filepath, 'r') as f:
        data = json.load(f)

    # Basic validation
    n_p = len(data['plants'])
    n_w = len(data['warehouses'])
    n_c = len(data['customers'])

    assert len(data['transport_cost_pw']) == n_p
    assert len(data['transport_cost_pw'][0]) == n_w
    assert len(data['transport_cost_wc']) == n_w
    assert len(data['transport_cost_wc'][0]) == n_c

    return data


def generate_random_instance(n_plants=3, n_warehouses=5, n_customers=10, seed=42):
    """
    Generate a synthetic instance for testing.

    Returns a dict in the same format as load_instance().
    """
    rng = np.random.default_rng(seed)

    plants = [
        {
            'id': f'P{i}',
            'capacity': int(rng.integers(800, 1500)),
            'production_cost': round(float(rng.uniform(8, 15)), 2)
        }
        for i in range(n_plants)
    ]

    warehouses = [
        {
            'id': f'W{j}',
            'fixed_cost': int(rng.integers(15000, 40000)),
            'throughput_capacity': int(rng.integers(600, 1200))
        }
        for j in range(n_warehouses)
    ]

    customers = [
        {
            'id': f'C{k}',
            'demand': int(rng.integers(50, 250))
        }
        for k in range(n_customers)
    ]

    # Transport costs proportional to a synthetic "distance"
    transport_cost_pw = rng.uniform(2, 8, size=(n_plants, n_warehouses)).round(2).tolist()
    transport_cost_wc = rng.uniform(3, 10, size=(n_warehouses, n_customers)).round(2).tolist()

    return {
        'plants': plants,
        'warehouses': warehouses,
        'customers': customers,
        'transport_cost_pw': transport_cost_pw,
        'transport_cost_wc': transport_cost_wc,
    }


def save_instance(data, filepath):
    """Save an instance to JSON."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


if __name__ == '__main__':
    # Generate and save a small instance for testing
    instance = generate_random_instance(n_plants=3, n_warehouses=5, n_customers=10)
    save_instance(instance, 'data/instance_small.json')
    print(f"Generated instance: {len(instance['plants'])} plants, "
          f"{len(instance['warehouses'])} warehouses, "
          f"{len(instance['customers'])} customers")
    print(f"Total demand: {sum(c['demand'] for c in instance['customers'])}")
    print(f"Total capacity: {sum(p['capacity'] for p in instance['plants'])}")
