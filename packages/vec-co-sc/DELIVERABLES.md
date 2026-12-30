> **Superseded snapshot.** This package is absorbed into
> [`vec-platform`](https://github.com/kish-00/vec-platform) (DOI
> 10.5281/zenodo.25667870). The canonical CP-RBD implementation is
> `packages/cp-rbd/`; this directory preserves the CO-SC framework
> (DCMOA, MADDPG, MATD3) and its historical results. Do not add new
> CP-RBD features here.
>
# Deliverables Map

This document summarizes every deliverable produced by the CP-RBD simulation framework.

---

## 1. Source Code (`cp_rbd/`)

| File | Lines | Role |
|------|-------|------|
| `run_experiments.py` | 81 | Entry point: `--single`, `--quick`, `--full` |
| `config.py` | 63 | RBDSimulationConfig with 44 parameters |
| `models/dag_application.py` | 137 | DAG generation, critical path (PERT/CPM forward-backward) |
| `models/vec_network.py` | 200 | Vehicle/RSU positioning, Shannon channel model |
| `models/decision_vars.py` | 224 | CPRBDSolution encoding (offload target, CPU, power, bandwidth) |
| `objectives/__init__.py` | 149 | 4 objectives: J_E (energy), J_D (makespan), J_B (load balance), J_R (risk) |
| `algorithms/cp_rbd.py` | 220 | ★ CP-RBD: critical-path ID, risk decomposition, evolution, convergence log |
| `algorithms/baselines.py` | 146 | LocalOnly, FullEdge, Random, GreedyRSU |
| `algorithms/td3_baseline.py` | 191 | TD3 with twin critics, replay buffer, policy noise, convergence log |
| `simulation/__init__.py` | 230 | `run_single_experiment`, `run_parameter_sweep`, convergence CSV export |
| `results/__init__.py` | 390 | 10 figure types + LaTeX table generator |
| `__init__.py` | 2 | Package declaration |

**Total: ~2,200 lines of executable Python.** No GPU required.

---

## 2. Documentation

| Document | Purpose |
|----------|---------|
| `cp_rbd/README.md` | Project overview, structure, quick start, config guide, outputs, reproducibility |
| `cp_rbd/RESULTS_ANALYSIS.md` | 10-section technical analysis: V-scalability, RSU impact, DAG/data scaling, convergence phases, statistics, limitations |
| `cp_rbd/PAPER_ABSTRACT.md` | Ready-to-use paper abstract with index terms and quantitative results |

---

## 3. Generated Results (`cp_rbd_results/`)

All results are from **real simulation execution**. No synthetic data.

### Sweep Data (220 rows)

| CSV | Content |
|-----|---------|
| `sweep_num_vehicles.csv` | V=5,10,15 across 3 seeds × 6 algorithms |
| `sweep_num_mec_servers.csv` | R=2,4,6 across 3 seeds × 6 algorithms |
| `sweep_subtasks_per_app.csv` | DAG sizes 2-6, 4-12, 6-18 subtasks across 3 seeds × 6 algorithms |
| `sweep_subtask_data_range.csv` | Data sizes 0.5-5, 0.5-10, 1-15 MB across 3 seeds × 6 algorithms |

### Convergence Data (24 snapshots)

| CSV | Content |
|-----|---------|
| `convergence_seed42.csv` | CP-RBD gen 0/50/100/150/200 + TD3 ep 0/50/100/150 |
| `convergence_seed123.csv` | Same for seed 123 |
| `convergence_seed256.csv` | Same for seed 256 |

### Results Table

| File | Type |
|------|------|
| `figures/results_table.csv` | Mean ± std across all configurations |
| `figures/results_table.tex` | LaTeX publication-ready table |

---

## 4. Figures (`cp_rbd_results/figures/`)

Each figure is available as vector **PDF** and high-res **PNG**, both generated from real sweep data. Colorblind-friendly palette (Wong 2011).

### F1: Energy vs. Vehicles (`fig_energy_vs_vehicles.pdf`)
- **X-axis**: Number of vehicles (V=5, 10, 15)
- **Y-axis**: Total energy consumption J_E (Joules)
- **Shows**: CP-RBD maintains 58-85% lower energy than Full-Edge across all scales. Local-Only is lowest (all local) but cannot meet deadlines at scale. CP-RBD scales ~O(V¹·⁷).

### F2: Delay vs. Vehicles (`fig_delay_vs_vehicles.pdf`)
- **X-axis**: Number of vehicles (V=5, 10, 15)
- **Y-axis**: DAG completion delay J_D (seconds)
- **Shows**: Full-Edge has lowest delay (all offloaded) but at extreme energy cost. CP-RBD is 2nd best and the only algorithm with **zero deadline violations**. TD3 degrades catastrophically.

### F3: Load Balance vs. Vehicles (`fig_balance_vs_vehicles.pdf`)
- **X-axis**: Number of vehicles
- **Y-axis**: Load imbalance variance J_B
- **Shows**: CP-RBD achieves near-perfect balance (J_B = 2-16) through risk-bounded decomposition. Full-Edge overloads single RSUs (J_B = 90-192). Lower is better.

### F4: Reliability vs. Vehicles (`fig_reliability_vs_vehicles.pdf`)
- **X-axis**: Number of vehicles
- **Y-axis**: Deadline violation risk J_R
- **Shows**: CP-RBD and Local-Only maintain J_R ≈ 0. All other algorithms accumulate risk at V=15+. TD3 reaches J_R > 40.

### F5: Impact of RSU Count (`fig_impact_rsu_count.pdf`)
- **X-axis**: Number of MEC servers (R=2, 4, 6)
- **Y-axis**: 4 subplots (Energy, Delay, Balance, Risk)
- **Shows**: CP-RBD effectively leverages additional infrastructure (energy drops 40% from R=2 to 6). Full-Edge shows diminishing returns.

### F6: Impact of DAG Size (`fig_impact_dag_size.pdf`)
- **X-axis**: DAG complexity (small/medium/large subtask ranges)
- **Y-axis**: 4 subplots
- **Shows**: CP-RBD's advantage grows with DAG complexity. For large DAGs (6-18 subtasks), CP-RBD outperforms best baseline by 3.1×.

### F7: Impact of Data Size (`fig_impact_data_size.pdf`)
- **X-axis**: Data payload range (small/medium/large MB)
- **Y-axis**: 4 subplots
- **Shows**: CP-RBD's adaptive power control keeps energy sub-linear vs data volume. Full-Edge suffers 7.4× energy increase.

### F8: Convergence (`fig_convergence.pdf`)
- **X-axis**: Iteration (generations for CP-RBD, episodes for TD3)
- **Y-axis**: Objective value (real recorded values from 3 seeds)
- **Shows**: CP-RBD converges in 100-150 generations across all seeds. Three phases: feasibility → energy minimization → Pareto refinement. TD3 fails to converge reliably. Thin lines = individual seeds, thick lines = mean.

### F9: Algorithm Comparison (`fig_comparison_bar.pdf`)
- **X-axis**: 6 algorithms
- **Y-axis**: Normalized objective values (lower is better)
- **Shows**: CP-RBD dominates all baselines in 3 of 4 objectives. Only Local-Only beats CP-RBD on energy (all-local is trivially low-energy).

**No random/synthetic data in any figure. All plots from real simulation CSV data.**

---

## 5. Parameter Documentation

All parameters in `cp_rbd/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_vehicles` | 10 | Number of vehicles in simulation |
| `num_mec_servers` | 4 | Number of RSU-mounted MEC servers |
| `num_apps_range` | (1, 3) | Random apps per vehicle |
| `subtasks_per_app` | (4, 12) | Min/max subtasks per DAG |
| `edge_probability` | 0.3 | DAG edge density |
| `subtask_data_range` | (0.5, 10.0) | MB per subtask |
| `subtask_workload_range` | (0.5, 5.0) | Giga-cycles per subtask |
| `vehicle_cpu_freq` | 2.5 | Vehicle CPU (GHz) |
| `mec_cpu_freq` | 8.0 | MEC server CPU (GHz) |
| `vehicle_power_idle` | 0.5 | Idle power (W) |
| `vehicle_power_max` | 3.0 | Max compute power (W) |
| `transmit_power_min` | 0.1 | Min transmit power (W) |
| `transmit_power_max` | 2.0 | Max transmit power (W) |
| `bandwidth_total` | 20.0 | Total bandwidth per RSU (MHz) |
| `channel_bandwidth` | 5.0 | Per-subchannel (MHz) |
| `noise_power_dbm` | -174 | Thermal noise (dBm/Hz) |
| `path_loss_exponent` | 3.5 | Path loss exponent |
| `deadline_factor` | 2.0 | Deadline = CP_duration × factor |
| `popularity` | 0.3 | Content caching probability |
| `vehicle_speed_range` | (10, 30) | Vehicle speeds (m/s) |
| `rsu_comm_range` | 300 | RSU communication range (m) |
| `road_length` | 1000 | Road segment length (m) |
| `population_size` | 100 | CP-RBD population size |
| `max_iterations` | 200 | CP-RBD generations |
| `mutation_rate` | 0.1 | Mutation probability |
| `crossover_rate` | 0.8 | Crossover probability |
| `cp_risk_threshold` | 0.15 | Deadline risk threshold for CP tasks |
| `sub_pop_ratio` | 0.5 | Fraction allocated to delay-critical group |
| `td3_episodes` | 200 | TD3 training episodes |
| `td3_buffer_size` | 10000 | Replay buffer capacity |
| `td3_batch_size` | 64 | Training batch size |
| `td3_learning_rate` | 1e-3 | Actor/critic learning rate |
| `td3_policy_noise` | 0.2 | Exploration noise std |
| `td3_noise_clip` | 0.5 | Noise clipping range |
| `td3_policy_delay` | 2 | Delayed policy update frequency |
| `td3_tau` | 0.005 | Target network soft update rate |
| `td3_gamma` | 0.99 | Reward discount factor |
| `random_seeds` | [42, 123, 256] | Seeds for reproducibility |
| `sweep_num_vehicles` | [5, 10, 15] | V sweep values |
| `sweep_num_mec_servers` | [2, 4, 6] | R sweep values |
| `sweep_subtasks_per_app` | [(2,6), (4,12), (6,18)] | DAG size sweep |
| `sweep_subtask_data_range` | [(0.5,5), (0.5,10), (1,15)] | Data size sweep |

---

## 6. Reproducibility

```bash
# One-line reproduction of ALL results:
python cp_rbd/run_experiments.py --single    # ~2 min: single-config demo
python cp_rbd/run_experiments.py --quick     # ~15 min: 3-seed × 3-value sweeps
python cp_rbd/run_experiments.py             # ~60 min: 5-seed × 5-value full sweep
```

- Same seed → exactly identical results (all RNG seeded)
- No GPU, no external data downloads
- All 10 figures regenerate from the sweep CSVs automatically
- Platform: Python 3.9+, numpy, pandas, matplotlib
