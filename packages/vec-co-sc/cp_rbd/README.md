# CP-RBD: Critical-Path and Risk-Bounded Decomposition

**Scenario-Adaptive Predictive Many-Objective DAG Resource Optimization Framework for Energy-Efficient Autonomous Vehicular Networks**

## Overview

This framework implements the CP-RBD algorithm for joint computation offloading, CPU allocation, transmission power control, and bandwidth allocation in MEC-enabled autonomous vehicular networks with DAG-structured applications.

**4 Objectives:** Energy (J_E), DAG Completion Delay (J_D), Load Imbalance (J_B), Reliability Risk (J_R)

**6 Algorithms:**

| # | Algorithm | Type | Description |
|---|-----------|------|-------------|
| 1 | **CP-RBD** (proposed) | Evolutionary + Heuristic | Critical-path identification, risk-bounded decomposition, sub-population evolution, Pareto archive |
| 2 | Local-Only | Baseline | All tasks on vehicle CPU |
| 3 | Full-Edge | Baseline | All tasks to nearest RSU |
| 4 | Random | Baseline | Stochastic offloading decisions |
| 5 | Greedy-RSU | Baseline | Nearest-RSU with minimum CPU (Liu 2023, Zhang 2024) |
| 6 | TD3 | DRL | Twin Delayed DDPG with per-vehicle continuous actions |

## Project Structure

```
cp_rbd/
├── __init__.py                    # Package exports
├── run_experiments.py             # Entry point
├── config.py                      # Simulation configuration
├── models/
│   ├── dag_application.py         # DAG generation + critical path (PERT/CPM)
│   ├── vec_network.py             # VEC network model (vehicles, RSUs, channels)
│   └── decision_vars.py           # Solution encoding (offload, CPU, power, BW)
├── objectives/
│   └── __init__.py                # J_E, J_D, J_B, J_R evaluators
├── algorithms/
│   ├── cp_rbd.py                  # ★ Proposed CP-RBD algorithm
│   ├── baselines.py               # LocalOnly, FullEdge, Random, GreedyRSU
│   └── td3_baseline.py            # TD3 comparison baseline
├── simulation/
│   └── __init__.py                # Parameter sweeps, experiment runner
└── results/
    └── __init__.py                # 10 publication-quality figures + tables
```

## Quick Start

```bash
# Single config demo (runs all 6 algorithms, ~2 min)
python cp_rbd/run_experiments.py --single

# Quick parameter sweep (3 seeds, 3 values per param, ~15 min)
python cp_rbd/run_experiments.py --quick

# Full parameter sweep (5 seeds, 5 values per param, ~60 min)
python cp_rbd/run_experiments.py
```

## Requirements

- Python 3.9+
- numpy
- matplotlib
- pandas

No GPU required. All algorithms run on CPU.

## Configuring Parameters

Edit `cp_rbd/config.py` or pass overrides via `RBDSimulationConfig(...)`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_vehicles` | 10 | Number of vehicles |
| `num_mec_servers` | 4 | Number of RSUs/MEC servers |
| `subtasks_per_app` | (4, 12) | Min/max subtasks per DAG |
| `subtask_data_range` | (0.5, 10.0) | MB per subtask |
| `subtask_workload_range` | (0.5, 5.0) | Giga-cycles per subtask |
| `cp_risk_threshold` | 0.15 | Risk threshold for CP tasks |
| `max_iterations` | 200 | CP-RBD evolutionary generations |
| `td3_episodes` | 200 | TD3 training episodes |

## Outputs

```
cp_rbd_results/
├── sweep_*.csv              # Per-parameter sweep data
├── results_seed*.csv        # Per-seed results
└── figures/
    ├── fig_energy_vs_vehicles.pdf      # F1: Energy vs. Vehicles
    ├── fig_delay_vs_vehicles.pdf       # F2: Delay vs. Vehicles
    ├── fig_balance_vs_vehicles.pdf     # F3: Load Balance vs. Vehicles
    ├── fig_reliability_vs_vehicles.pdf # F4: Reliability vs. Vehicles
    ├── fig_impact_rsu_count.pdf        # F5: Impact of RSU count
    ├── fig_impact_dag_size.pdf         # F6: Impact of DAG size
    ├── fig_impact_data_size.pdf        # F7: Impact of data size
    ├── fig_convergence.pdf             # F8: Convergence curves
    ├── fig_comparison_bar.pdf          # F9: Method comparison
    ├── results_table.csv               # Summary table
    └── results_table.tex               # LaTeX table
```

## Reproducibility

- All random seeds fixed (`config.random_seeds`)
- Same command → same results
- No hardcoded numbers or pre-generated figures
- Cross-validated across multiple seeds
- Adjust simulation scale in `config.py`
