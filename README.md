# VEC CO-SC: Joint Computation Offloading & Service Caching

**Vehicular Edge Computing — Multi-Objective Optimization**

Python implementation of joint computation offloading and service caching (CO-SC) in vehicular edge computing networks, with 5 algorithms optimizing 4 objectives.

## Objectives

| Objective | Symbol | Description |
|-----------|--------|-------------|
| Energy | J_E | Power consumption (local + edge + cloud computing + transmission) |
| Delay | J_D | End-to-end DAG completion time |
| Load Balance | J_B | Variance of CPU utilization across MEC servers |
| Reliability | J_R | Chance-constraint risk of exceeding max delay |

## Algorithms

| Algorithm | Type | Description |
|-----------|------|-------------|
| **DCMOA** | Evolutionary | Dynamic Coevolutionary Multi-Objective Algorithm (from ESWA 2025). 4 subpopulations, NSGA-II selection, crossover, mutation, external archive. |
| **RandomSearch** | Baseline | Uniform random sampling with Pareto front extraction. |
| **NEBS** | Heuristic | Nearest-Edge Baseline: all subtasks to closest available RSU. |
| **MADDPG** | MARL | Multi-Agent DDPG with centralized critic, decentralized actors (CTDE). |
| **MATD3** | MARL | Multi-Agent TD3 with twin critics, delayed policy updates, target policy smoothing. |

## Project Structure

```
vec_cos_sc/
├── config.py          # VECSystemConfig dataclass
├── env/
│   ├── dag.py         # TaskDAG with topological ordering
│   └── vec_env.py     # VECEnvironment (vehicles, servers, tasks)
├── models/
│   └── solution.py    # Solution (offloading, caching, resources)
├── evaluation/
│   └── objectives.py  # 4-objective evaluator + constraints
├── algorithms/
│   ├── base.py        # AlgorithmBase, nondominated sort
│   ├── dcmoa.py       # DCMOA
│   ├── random_search.py
│   ├── nebs.py
│   ├── maddpg.py      # MADDPG (CTDE)
│   └── matd3.py       # MATD3 (twin critics)
├── utils/
│   ├── replay.py      # ReplayBuffer ring buffer
│   └── noise.py       # Gaussian noise with decay
└── analysis/
    └── analyzer.py    # Pareto, convergence, comparison, offloading plots + PDF
scripts/
    └── run_all.py     # Unified runner for all 5 algorithms
kaggle/
    └── vec_cos_sc_kaggle.ipynb  # Self-contained Kaggle notebook
```

## Quick Start

```bash
pip install numpy torch matplotlib pandas
python scripts/run_all.py
```

Output (saved to `outputs/`):
- `pareto_pairwise.png` — Pairwise Pareto fronts per algorithm
- `convergence_comparison.png` — Convergence curves overlay
- `comparison_bars.png` — Best-solution objective bar chart
- `offloading_analysis.png` — Offloading distribution stacked bars
- `pareto_3d.png` — 3D Pareto scatter (first 3 objectives)
- `pareto_scatter_all.png` — Energy vs Delay scatter
- `analysis_report.pdf` — PDF with all plots + summary
- `results_summary.txt` — Text summary table

## Configuration

See `vec_cos_sc/config.py`. Defaults: V=20, R=6, K=8, F_local=2 GHz, F_edge=20 GHz, F_cloud=200 GHz.

## Reference

> "Joint computation offloading and service caching in VEC via a dynamic coevolutionary multiobjective optimization algorithm" — Expert Systems with Applications, 2025.
