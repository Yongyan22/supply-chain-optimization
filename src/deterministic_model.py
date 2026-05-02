"""
Phase 1: Deterministic Mixed-Integer Linear Programming model for
three-echelon supply chain network design.

Mathematical formulation:
    min  sum_w (f_w * y_w)                         # fixed opening costs
       + sum_{p,w} (c_pw * x_pw)                    # production + inbound transport
       + sum_{w,c} (c_wc * z_wc)                    # outbound transport

    s.t.  sum_w x_pw <= Cap_p            for all p  # plant capacity
          sum_p x_pw == sum_c z_wc       for all w  # flow balance at warehouse
          sum_p x_pw <= M * y_w          for all w  # open before using
          sum_c z_wc <= T_w * y_w        for all w  # throughput capacity
          sum_w z_wc == d_c              for all c  # satisfy demand
          y_w in {0,1}, x_pw >= 0, z_wc >= 0

Author: Yongyan Zhang
"""

from pyomo.environ import (
    ConcreteModel, Set, Param, Var, Objective, Constraint,
    NonNegativeReals, Binary, minimize, SolverFactory, value
)
import pandas as pd
from pathlib import Path

from data_loader import load_instance, generate_random_instance


def build_deterministic_model(instance):
    """Build a concrete Pyomo model from an instance dict."""

    m = ConcreteModel(name="SC_Network_Design_Deterministic")

    # ---------- Sets ----------
    plant_ids = [p['id'] for p in instance['plants']]
    wh_ids = [w['id'] for w in instance['warehouses']]
    cust_ids = [c['id'] for c in instance['customers']]

    m.P = Set(initialize=plant_ids, doc="Plants")
    m.W = Set(initialize=wh_ids, doc="Candidate warehouses")
    m.C = Set(initialize=cust_ids, doc="Customers")

    # ---------- Parameters ----------
    plant_by_id = {p['id']: p for p in instance['plants']}
    wh_by_id = {w['id']: w for w in instance['warehouses']}
    cust_by_id = {c['id']: c for c in instance['customers']}

    m.capacity = Param(m.P, initialize={pid: plant_by_id[pid]['capacity'] for pid in plant_ids})
    m.prod_cost = Param(m.P, initialize={pid: plant_by_id[pid]['production_cost'] for pid in plant_ids})
    m.fixed_cost = Param(m.W, initialize={wid: wh_by_id[wid]['fixed_cost'] for wid in wh_ids})
    m.throughput = Param(m.W, initialize={wid: wh_by_id[wid]['throughput_capacity'] for wid in wh_ids})
    m.demand = Param(m.C, initialize={cid: cust_by_id[cid]['demand'] for cid in cust_ids})

    # Transport cost dictionaries
    cost_pw_dict = {}
    for i, pid in enumerate(plant_ids):
        for j, wid in enumerate(wh_ids):
            cost_pw_dict[(pid, wid)] = instance['transport_cost_pw'][i][j]

    cost_wc_dict = {}
    for j, wid in enumerate(wh_ids):
        for k, cid in enumerate(cust_ids):
            cost_wc_dict[(wid, cid)] = instance['transport_cost_wc'][j][k]

    m.cost_pw = Param(m.P, m.W, initialize=cost_pw_dict)
    m.cost_wc = Param(m.W, m.C, initialize=cost_wc_dict)

    # Big-M: safe upper bound on total flow through any warehouse
    big_M = sum(cust_by_id[c]['demand'] for c in cust_ids)
    m.big_M = Param(initialize=big_M)

    # ---------- Decision variables ----------
    m.y = Var(m.W, within=Binary, doc="1 if warehouse opened")
    m.x = Var(m.P, m.W, within=NonNegativeReals, doc="Flow plant to warehouse")
    m.z = Var(m.W, m.C, within=NonNegativeReals, doc="Flow warehouse to customer")

    # ---------- Objective ----------
    def total_cost_rule(m):
        fixed = sum(m.fixed_cost[w] * m.y[w] for w in m.W)
        production_inbound = sum((m.prod_cost[p] + m.cost_pw[p, w]) * m.x[p, w]
                                  for p in m.P for w in m.W)
        outbound = sum(m.cost_wc[w, c] * m.z[w, c] for w in m.W for c in m.C)
        return fixed + production_inbound + outbound

    m.total_cost = Objective(rule=total_cost_rule, sense=minimize)

    # ---------- Constraints ----------
    def plant_capacity_rule(m, p):
        return sum(m.x[p, w] for w in m.W) <= m.capacity[p]
    m.plant_capacity = Constraint(m.P, rule=plant_capacity_rule)

    def flow_balance_rule(m, w):
        return sum(m.x[p, w] for p in m.P) == sum(m.z[w, c] for c in m.C)
    m.flow_balance = Constraint(m.W, rule=flow_balance_rule)

    def open_before_use_rule(m, w):
        return sum(m.x[p, w] for p in m.P) <= m.big_M * m.y[w]
    m.open_before_use = Constraint(m.W, rule=open_before_use_rule)

    def throughput_rule(m, w):
        return sum(m.z[w, c] for c in m.C) <= m.throughput[w] * m.y[w]
    m.throughput_limit = Constraint(m.W, rule=throughput_rule)

    def demand_satisfaction_rule(m, c):
        return sum(m.z[w, c] for w in m.W) == m.demand[c]
    m.demand_satisfaction = Constraint(m.C, rule=demand_satisfaction_rule)

    return m


def solve_model(m, solver_name='glpk', verbose=True):
    """Solve the model and return a summary dict."""
    solver = SolverFactory(solver_name)
    results = solver.solve(m, tee=verbose)

    status = str(results.solver.termination_condition)
    if status != 'optimal':
        print(f"⚠️  Solver status: {status}")
        return None

    summary = {
        'total_cost': value(m.total_cost),
        'warehouses_opened': [w for w in m.W if value(m.y[w]) > 0.5],
        'solver_status': status,
    }

    # Flow tables
    flow_pw = []
    for p in m.P:
        for w in m.W:
            flow = value(m.x[p, w])
            if flow > 1e-6:
                flow_pw.append({'plant': p, 'warehouse': w, 'flow': round(flow, 2)})

    flow_wc = []
    for w in m.W:
        for c in m.C:
            flow = value(m.z[w, c])
            if flow > 1e-6:
                flow_wc.append({'warehouse': w, 'customer': c, 'flow': round(flow, 2)})

    summary['flow_plant_warehouse'] = pd.DataFrame(flow_pw)
    summary['flow_warehouse_customer'] = pd.DataFrame(flow_wc)

    return summary


def print_summary(summary):
    """Pretty-print the solution."""
    print("\n" + "=" * 60)
    print("OPTIMAL SOLUTION SUMMARY")
    print("=" * 60)
    print(f"Total cost:          ${summary['total_cost']:,.2f}")
    print(f"Warehouses opened:   {len(summary['warehouses_opened'])}  "
          f"({', '.join(summary['warehouses_opened'])})")
    print(f"\n--- Plant → Warehouse flows ---")
    print(summary['flow_plant_warehouse'].to_string(index=False))
    print(f"\n--- Warehouse → Customer flows ---")
    print(summary['flow_warehouse_customer'].to_string(index=False))
    print("=" * 60 + "\n")


if __name__ == '__main__':
    # Load or generate instance
    instance_path = Path(__file__).parent.parent / 'data' / 'instance_small.json'

    if instance_path.exists():
        instance = load_instance(instance_path)
        print(f"Loaded instance from {instance_path}")
    else:
        print("No instance file found, generating random instance...")
        instance = generate_random_instance(n_plants=3, n_warehouses=5, n_customers=10)

    print(f"Plants: {len(instance['plants'])}, "
          f"Warehouses: {len(instance['warehouses'])}, "
          f"Customers: {len(instance['customers'])}")
    print(f"Total demand: {sum(c['demand'] for c in instance['customers'])}")
    print(f"Total plant capacity: {sum(p['capacity'] for p in instance['plants'])}")

    # Build and solve
    model = build_deterministic_model(instance)
    summary = solve_model(model, verbose=False)

    if summary:
        print_summary(summary)
