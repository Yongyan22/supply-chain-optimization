"""
Generate a 'tight-capacity' instance that makes the stochastic solution matter.

When plant capacity is tight relative to demand, the VSS becomes non-trivial:
opening the 'wrong' warehouses under the mean-value problem leads to shortfalls
under high-demand scenarios.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data_loader import generate_random_instance, save_instance

# Generate a larger, tighter instance
instance = generate_random_instance(n_plants=4, n_warehouses=8, n_customers=15, seed=7)

# Manually tighten capacity: 1.15× total demand instead of 1.9×
total_demand = sum(c['demand'] for c in instance['customers'])
total_cap = sum(p['capacity'] for p in instance['plants'])
scale = 1.15 * total_demand / total_cap

for p in instance['plants']:
    p['capacity'] = int(p['capacity'] * scale)

# Also tighten warehouse throughput
for w in instance['warehouses']:
    w['throughput_capacity'] = int(w['throughput_capacity'] * 0.85)

print(f"Customers: {len(instance['customers'])}")
print(f"Warehouses: {len(instance['warehouses'])}")
print(f"Plants: {len(instance['plants'])}")
print(f"Total demand: {total_demand}")
print(f"Total capacity (after tightening): {sum(p['capacity'] for p in instance['plants'])}")
print(f"Capacity ratio: {sum(p['capacity'] for p in instance['plants']) / total_demand:.2f}x")

save_instance(instance, 'data/instance_small.json')
print("Saved tight-capacity instance.")

