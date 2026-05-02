"""
Phase 2: Two-stage stochastic programming extension.

Formulation (extensive form):
    min  sum_w (f_w * y_w)                                      # 1st stage
       + (1/|S|) * sum_s [ sum_{p,w} c_pw * x_pw^s               # 2nd stage,
                         + sum_{w,c} c_wc * z_wc^s ]             # scenario-averaged

    s.t.  (same warehouse/capacity/flow constraints for each scenario s)
          demand is now d_c^s, drawn from distribution

Key concepts demonstrated:
    - First-stage (here-and-now) variables:  y_w (same across scenarios)
    - Second-stage (wait-and-see) variables: x_pw^s, z_wc^s (scenario-indexed)
    - Expected value of perfect information (EVPI)
    - Value of the stochastic solution (VSS)

Author: Yongyan Zhang
"""

import numpy as np
from pyomo.environ import (
    ConcreteModel, Set, Param, Var, Objective, Constraint,
    NonNegativeReals, Binary, minimize, SolverFactory, value
)
from pathlib import Path

from data_loader import load_instance, generate_random_instance
from deterministic_model import build_deterministic_model, solve_model as solve_deterministic


def solve_stochastic(m, solver_name='glpk', verbose=False):
    """Solve a stochastic model and return a lightweight summary."""
    solver = SolverFactory(solver_name)
    results = solver.solve(m, tee=verbose)

    status = str(results.solver.termination_condition)
    if status != 'optimal':
        print(f"⚠️  Solver status: {status}")
        return None

    return {
        'total_cost': value(m.total_cost),
        'warehouses_opened': [w for w in m.W if value(m.y[w]) > 0.5],
        'solver_status': status,
    }


def generate_demand_scenarios(instance, n_scenarios=50, cv=0.25, seed=123):
    """
    Generate demand scenarios via Monte Carlo sampling from a
    truncated normal (nonnegative) distribution.

    cv = coefficient of variation (std / mean)
    """
    rng = np.random.default_rng(seed)
    nominal_demand = [c['demand'] for c in instance['customers']]

    scenarios = []
    for _ in range(n_scenarios):
        realized = []
        for d in nominal_demand:
            # Truncated normal: resample if negative
            sample = rng.normal(d, cv * d)
            realized.append(max(0, sample))
        scenarios.append(realized)

    return np.array(scenarios)  # shape (n_scenarios, n_customers)


def build_stochastic_model(instance, scenarios):
    """
    Build extensive-form two-stage stochastic program.

    scenarios: np.array of shape (S, |C|) with demand realizations
    """
    S, n_c = scenarios.shape
    probabilities = np.full(S, 1.0 / S)  # equiprobable scenarios

    m = ConcreteModel(name="SC_Network_Design_Stochastic")

    # ---------- Sets ----------
    plant_ids = [p['id'] for p in instance['plants']]
    wh_ids = [w['id'] for w in instance['warehouses']]
    cust_ids = [c['id'] for c in instance['customers']]

    m.P = Set(initialize=plant_ids)
    m.W = Set(initialize=wh_ids)
    m.C = Set(initialize=cust_ids)
    m.S = Set(initialize=list(range(S)))  # scenarios

    # ---------- Parameters ----------
    plant_by_id = {p['id']: p for p in instance['plants']}
    wh_by_id = {w['id']: w for w in instance['warehouses']}

    m.capacity = Param(m.P, initialize={pid: plant_by_id[pid]['capacity'] for pid in plant_ids})
    m.prod_cost = Param(m.P, initialize={pid: plant_by_id[pid]['production_cost'] for pid in plant_ids})
    m.fixed_cost = Param(m.W, initialize={wid: wh_by_id[wid]['fixed_cost'] for wid in wh_ids})
    m.throughput = Param(m.W, initialize={wid: wh_by_id[wid]['throughput_capacity'] for wid in wh_ids})
    m.prob = Param(m.S, initialize={s: probabilities[s] for s in range(S)})

    # Scenario-indexed demand
    demand_dict = {}
    for s in range(S):
        for k, cid in enumerate(cust_ids):
            demand_dict[(cid, s)] = float(scenarios[s, k])
    m.demand = Param(m.C, m.S, initialize=demand_dict)

    # Transport costs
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

    # Big-M for indicator constraints
    max_scenario_demand = scenarios.sum(axis=1).max()
    m.big_M = Param(initialize=float(max_scenario_demand))

    # ---------- Variables ----------
    # First-stage: warehouse opening (same across scenarios)
    m.y = Var(m.W, within=Binary)

    # Second-stage: flows, one set per scenario
    m.x = Var(m.P, m.W, m.S, within=NonNegativeReals)
    m.z = Var(m.W, m.C, m.S, within=NonNegativeReals)

    # Slack for demand shortfall (heavily penalized, but keeps model feasible)
    # This is a standard technique in stochastic SC design
    shortfall_penalty = 1000.0
    m.shortfall_penalty = Param(initialize=shortfall_penalty)
    m.u = Var(m.C, m.S, within=NonNegativeReals)  # unmet demand

    # ---------- Objective ----------
    def total_cost_rule(m):
        first_stage = sum(m.fixed_cost[w] * m.y[w] for w in m.W)
        second_stage = sum(
            m.prob[s] * (
                sum((m.prod_cost[p] + m.cost_pw[p, w]) * m.x[p, w, s]
                    for p in m.P for w in m.W)
                + sum(m.cost_wc[w, c] * m.z[w, c, s]
                      for w in m.W for c in m.C)
                + sum(m.shortfall_penalty * m.u[c, s] for c in m.C)
            )
            for s in m.S
        )
        return first_stage + second_stage

    m.total_cost = Objective(rule=total_cost_rule, sense=minimize)

    # ---------- Constraints (per scenario) ----------
    def plant_cap_rule(m, p, s):
        return sum(m.x[p, w, s] for w in m.W) <= m.capacity[p]
    m.plant_cap = Constraint(m.P, m.S, rule=plant_cap_rule)

    def flow_balance_rule(m, w, s):
        return sum(m.x[p, w, s] for p in m.P) == sum(m.z[w, c, s] for c in m.C)
    m.flow_balance = Constraint(m.W, m.S, rule=flow_balance_rule)

    def open_rule(m, w, s):
        return sum(m.x[p, w, s] for p in m.P) <= m.big_M * m.y[w]
    m.open_before_use = Constraint(m.W, m.S, rule=open_rule)

    def throughput_rule(m, w, s):
        return sum(m.z[w, c, s] for c in m.C) <= m.throughput[w] * m.y[w]
    m.throughput_limit = Constraint(m.W, m.S, rule=throughput_rule)

    def demand_rule(m, c, s):
        # Can either fulfil or pay shortfall penalty
        return sum(m.z[w, c, s] for w in m.W) + m.u[c, s] == m.demand[c, s]
    m.demand_satisfaction = Constraint(m.C, m.S, rule=demand_rule)

    return m


def compute_vss_and_evpi(instance, scenarios, solver='glpk'):
    """
    Compute the Value of the Stochastic Solution (VSS) and
    Expected Value of Perfect Information (EVPI).

    VSS = EV_mean_value_problem - RP (recourse problem)
        measures how much better it is to use stochastic programming
        vs. using the expected-value (mean) solution

    EVPI = RP - WS (wait-and-see)
        upper bound on how much we'd pay to know the future perfectly
    """
    # ----- RP: Stochastic solution (recourse problem) -----
    m_sp = build_stochastic_model(instance, scenarios)
    _ = solve_stochastic(m_sp, solver_name=solver, verbose=False)
    rp_cost = value(m_sp.total_cost)
    sp_opened = [w for w in m_sp.W if value(m_sp.y[w]) > 0.5]

    # ----- EV: mean-value problem (use expected demand) -----
    mean_instance = {**instance}
    mean_instance['customers'] = [
        {'id': c['id'], 'demand': float(scenarios[:, k].mean())}
        for k, c in enumerate(instance['customers'])
    ]
    m_ev = build_deterministic_model(mean_instance)
    _ = solve_deterministic(m_ev, solver_name=solver, verbose=False)
    ev_opened = [w for w in m_ev.W if value(m_ev.y[w]) > 0.5]

    # ----- EEV: evaluate mean-value solution under real scenarios -----
    # Fix y_w to the EV solution, then solve stochastic 2nd stage
    m_eev = build_stochastic_model(instance, scenarios)
    for w in m_eev.W:
        if w in ev_opened:
            m_eev.y[w].fix(1)
        else:
            m_eev.y[w].fix(0)
    _ = solve_stochastic(m_eev, solver_name=solver, verbose=False)
    eev_cost = value(m_eev.total_cost)

    # VSS = EEV - RP
    vss = eev_cost - rp_cost

    return {
        'RP_cost': rp_cost,
        'EEV_cost': eev_cost,
        'VSS': vss,
        'VSS_percent': 100 * vss / eev_cost if eev_cost > 0 else 0,
        'stochastic_warehouses': sp_opened,
        'mean_value_warehouses': ev_opened,
    }


if __name__ == '__main__':
    # Load instance
    instance_path = Path(__file__).parent.parent / 'data' / 'instance_small.json'
    if instance_path.exists():
        instance = load_instance(instance_path)
    else:
        instance = generate_random_instance(n_plants=3, n_warehouses=5, n_customers=10)

    # Generate scenarios
    print("Generating 50 demand scenarios (CV = 0.45)...")
    scenarios = generate_demand_scenarios(instance, n_scenarios=50, cv=0.45)
    print(f"Scenario demand mean:  {scenarios.mean(axis=0).round(1)}")
    print(f"Scenario demand std:   {scenarios.std(axis=0).round(1)}")

    # Solve stochastic model
    print("\nSolving two-stage stochastic program (extensive form)...")
    m = build_stochastic_model(instance, scenarios)
    summary = solve_stochastic(m, verbose=False)

    if summary:
        print(f"\nStochastic solution cost (expected): ${summary['total_cost']:,.2f}")
        print(f"Warehouses opened: {summary['warehouses_opened']}")

    # Compute VSS
    print("\n" + "=" * 60)
    print("VALUE OF THE STOCHASTIC SOLUTION (VSS)")
    print("=" * 60)
    metrics = compute_vss_and_evpi(instance, scenarios)
    print(f"RP (Stochastic solution):  ${metrics['RP_cost']:,.2f}")
    print(f"EEV (Mean-value solution evaluated stochastically):  ${metrics['EEV_cost']:,.2f}")
    print(f"VSS = EEV - RP = ${metrics['VSS']:,.2f}  ({metrics['VSS_percent']:.2f}%)")
    print(f"\nStochastic chose: {metrics['stochastic_warehouses']}")
    print(f"Mean-value chose: {metrics['mean_value_warehouses']}")
    print("=" * 60)
