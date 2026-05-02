# Supply Chain Network Design Optimization under Demand Uncertainty
![Network Solution](results/network_solution.png)
> A two-stage optimization project for a multi-echelon supply chain: deterministic MILP baseline + stochastic programming extension

**Author**: Yongyan Zhang (张雍岩)
**Affiliation**: MSc Supply Chain Operations Management, Jönköping University, Sweden
**Status**: Active — building out Phase 2 (stochastic programming)

---

## 1. Motivation

During my cost consulting work at Deloitte (Shandong), I repeatedly encountered the problem of deciding **which facilities to open** and **how to route products through the network** under uncertain downstream demand. Those decisions were typically made using spreadsheet heuristics. After starting my master's in Supply Chain Operations Management at Jönköping University, I realized this is a textbook application of **Mixed-Integer Linear Programming (MILP)** and **two-stage stochastic programming**.

This repository is my self-directed project to rebuild that class of problem from scratch using modern OR tooling, as preparation for PhD applications and industry research internships.

## 2. Problem Statement

Consider a three-echelon supply chain:

```
    Plants (P)  ───►  Warehouses (W)  ───►  Customers (C)
     capacity        open/close                  demand
    fixed cost       fixed cost                  (uncertain)
```

**Decision variables**:
- `y[w] ∈ {0,1}` — whether to open warehouse `w`
- `x[p,w] ≥ 0` — flow from plant `p` to warehouse `w`
- `z[w,c] ≥ 0` — flow from warehouse `w` to customer `c`

**Minimize**: fixed opening costs + production costs + transportation costs

**Subject to**: plant capacity, warehouse throughput, customer demand satisfaction, flow balance

## 3. Repository Structure

```
supply_chain_optimization/
├── README.md                      ← you are here
├── data/
│   └── instance_small.json        ← 3 plants × 5 warehouses × 10 customers
├── src/
│   ├── deterministic_model.py     ← Phase 1: deterministic MILP (Pyomo)
│   ├── stochastic_model.py        ← Phase 2: two-stage stochastic programming
│   ├── data_loader.py             ← parse JSON instance
│   └── visualizer.py              ← network + results plots
├── notebooks/
│   └── analysis.ipynb             ← sensitivity analysis, managerial insights
└── results/
    └── (auto-generated plots, CSVs)
```

## 4. Technical Stack

- **Modeling**: Pyomo 6.7+
- **Solver**: GLPK (open source) — can switch to CBC or Gurobi via one-line config
- **Data**: NumPy, Pandas
- **Visualization**: Matplotlib, NetworkX

## 5. How to Run

```bash
# 1. Install dependencies
pip install pyomo numpy pandas matplotlib networkx

# 2. Install GLPK solver (free)
# macOS:   brew install glpk
# Ubuntu:  sudo apt install glpk-utils
# Windows: download from https://sourceforge.net/projects/winglpk/

# 3. Run deterministic baseline
python src/deterministic_model.py

# 4. Run stochastic extension
python src/stochastic_model.py
```

## 6. Key Results (Phase 1, Deterministic)

Running the deterministic MILP on the tight-capacity instance (4 plants, 8 candidate warehouses, 15 customers; capacity ratio 1.15×):

| Metric | Value |
|---|---|
| Total cost (optimal) | $140,785 |
| Warehouses opened | 4 of 8 (W1, W2, W3, W5) |
| Solve time (GLPK) | < 1 second |

### Sensitivity analysis finding

Scaling demand from 0.7× to 1.3× the nominal level reveals structure that would be invisible from a single-point optimization:

| Demand scale | Warehouses opened | # open |
|---|---|---|
| 0.70× | W1, W2 | 2 |
| 0.75× – 0.85× | W2, W3, W5 | 3 |
| 0.90× – 0.95× | W1, W2, W3 | 3 |
| 1.00× – 1.15× | W1, W2, W3, W5 | 4 |
| 1.20× + | infeasible (capacity binding) | — |

Three observations worth noting:

1. **W2 is opened across every feasible scenario** — it is a robust strategic location whose value does not depend on demand realization.
2. **The optimal network composition switches between {W2,W3,W5} and {W1,W2,W3}** in the 0.75–0.95 range — the mean-value problem alone would miss this compositional instability.
3. **At 1.20× demand the problem becomes infeasible** — a useful reality check that the nominal instance sits close to a capacity wall, which motivates the stochastic extension.

## 7. Phase 2 (in progress): Stochastic Extension

Phase 1 assumes deterministic demand. In reality, customer demand is uncertain. Phase 2 extends the model to **two-stage stochastic programming**:

- **First stage** (here-and-now): warehouse opening decisions `y[w]`
- **Second stage** (wait-and-see): flow decisions `x[p,w]`, `z[w,c]` after demand realizes

I generate 50 demand scenarios via Monte Carlo sampling from a truncated normal distribution (CV = 0.45) and solve the extensive form in Pyomo.

### An honest finding: VSS ≈ 0 on this instance

After running the Value of the Stochastic Solution (VSS) analysis, I observed that both the mean-value solution and the stochastic solution select the **same four warehouses**, yielding VSS ≈ 0. This is not a bug — it is a genuine property of this instance class.

**Interpretation**: when fixed warehouse opening costs are large relative to variable transport and shortfall costs, the first-stage decision becomes **robust to demand uncertainty**, because no single scenario is severe enough to flip the discrete opening choice. The SP framework becomes more valuable when:
- fixed costs and variable costs are of comparable magnitude
- demand distributions have **heavy tails** (not Gaussian)
- there are **capacity-binding scenarios** that the mean does not capture

This is exactly the kind of finding I want to investigate further — it connects back to Birge & Louveaux's discussion of when SP matters most (Chapter 1), and to recent empirical work on supply chain resilience under "fat-tail" disruptions.

## 8. What I Learned

This is a learning project, so I'll be honest about what was new to me and what I still struggle with:

- **Got comfortable with**: Pyomo model construction, abstract vs concrete models, indexed sets, constraint rules
- **New concepts learned**: Benders decomposition, Sample Average Approximation (SAA), value of stochastic solution (VSS)
- **Still hard**: choosing the right solver for larger instances; understanding when LP relaxation bounds are tight enough to trust

## 9. Next Steps

- [ ] Scale up to 20-plant × 50-warehouse instances
- [ ] Add robust optimization variant (min-max regret over an uncertainty set)
- [ ] Benchmark against a heuristic (e.g. Lagrangian relaxation)
- [ ] Connect to a real or public dataset (e.g. publicly available Walmart logistics network)

## 10. References

- Birge & Louveaux (2011), *Introduction to Stochastic Programming*, Springer
- Snyder & Shen (2019), *Fundamentals of Supply Chain Theory*, Wiley
- Hart et al. (2017), *Pyomo: Optimization Modeling in Python*, Springer

---

*If you are reviewing this as part of a research internship application or PhD inquiry, I am happy to walk through the code or discuss extensions. Email: yongyan2002@outlook.com*
Add network image to README
