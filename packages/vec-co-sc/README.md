> **Superseded snapshot.** This package is absorbed into
> [`vec-platform`](https://github.com/kish-00/vec-platform) (DOI
> 10.5281/zenodo.25667870). The canonical CP-RBD implementation is
> `packages/cp-rbd/`; this directory preserves the CO-SC framework
> (DCMOA, MADDPG, MATD3) and its historical results. Do not add new
> CP-RBD features here.
>
# VEC Resource Optimization Framework

**Multi-Objective DAG-Based Computation Offloading and Resource Allocation in Vehicular Edge Computing Networks**

This repository contains two complementary simulation frameworks for DAG-based task offloading in VEC networks:

1. **VEC CO-SC** (`vec_cos_sc/`) — Joint Computation Offloading & Service Caching with DCMOA, MADDPG, MATD3
2. **CP-RBD** (`cp_rbd/`) — Critical-Path and Risk-Bounded Decomposition for many-objective DAG optimization

---

## Frameworks

### CP-RBD (Proposed)

A multi-objective evolutionary framework that jointly optimizes energy consumption, DAG makespan, load imbalance, and deadline violation risk using critical-path identification and risk-bounded decomposition.

| Algorithm | Type | Description |
|-----------|------|-------------|
| **CP-RBD** | Evolutionary + Heuristic | Critical-path ID, risk-bounded decomposition, sub-population evolution, Pareto archive |
| Local-Only | Baseline | All tasks on vehicle CPU |
| Full-Edge | Baseline | All tasks to nearest RSU |
| Random | Baseline | Stochastic offloading |
| Greedy-RSU | Baseline | Nearest-RSU with minimum CPU |
| TD3 | DRL | Twin Delayed DDPG with per-vehicle actions |

**Key Result**: CP-RBD reduces energy 81.8% over Full-Edge (180.9 J vs 995.6 J), improves makespan 52.9% over Random (241.8 s vs 513.3 s), and maintains zero deadline violations across all tested configurations.

```
cp_rbd/
├── run_experiments.py         # Entry point: --single, --quick, --full
├── config.py                  # 44 simulation parameters
├── models/                    # DAG model, VEC network, decision variables
├── objectives/                # 4 objectives: energy, delay, balance, reliability
├── algorithms/                # CP-RBD + 5 baselines
├── simulation/                # Parameter sweeps, convergence CSV export
└── results/                   # 10 figure types + LaTeX table
```

### VEC CO-SC (Existing DCMOA-based)

Joint computation offloading and service caching with dynamic coevolutionary optimization and multi-agent reinforcement learning.

| Algorithm | Type | Description |
|-----------|------|-------------|
| **DCMOA** | Evolutionary | Dynamic Coevolutionary Multi-Objective Algorithm (ESWA 2025). 4 subpopulations, NSGA-II selection, external archive. |
| RandomSearch | Baseline | Uniform random sampling |
| NEBS | Heuristic | Nearest-Edge Baseline |
| MADDPG | MARL | Multi-Agent DDPG with CTDE |
| MATD3 | MARL | Multi-Agent TD3 with twin critics, delayed updates |

```
vec_cos_sc/
├── config.py                  # VECSystemConfig
├── env/                       # DAG generation, VEC environment
├── models/                    # Solution encoding
├── evaluation/                # 4-objective evaluator
├── algorithms/                # DCMOA, RandomSearch, NEBS, MADDPG, MATD3
├── utils/                     # Replay buffer, noise
├── analysis/                  # Pareto, convergence, comparison plots
scripts/
└── run_all.py                 # Unified runner
```

---

## Requirements

```
numpy
matplotlib
pandas
torch          # for vec_cos_sc/ (MADDPG, MATD3)
```

Install:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quick Start

```bash
source .venv/bin/activate

# CP-RBD single config demo (~2 min, no GPU needed)
python cp_rbd/run_experiments.py --single

# CP-RBD quick sweep (~15 min)
python cp_rbd/run_experiments.py --quick

# VEC CO-SC (original framework)
python scripts/run_all.py
```

---

## Tests

```bash
source .venv/bin/activate
PYTHONPATH=. python -m unittest tests/test_objectives.py -v
```

---

## Results

### CP-RBD (Single Config: V=10, R=4)

| Algorithm | Energy (J) | Delay (s) | Load Balance | Reliability Risk |
|-----------|-----------|-----------|-------------|-----------------|
| **CP-RBD** | **99.9** | **181.1** | **2.74** | **0.00** |
| Local-Only | 27.5 | 192.9 | 0.00 | 0.00 |
| Full-Edge | 659.3 | 149.1 | 142.81 | 0.64 |
| Random | 398.4 | 316.4 | 25.14 | 2.00 |
| Greedy-RSU | 401.4 | 191.7 | 35.70 | 1.63 |
| TD3 | 282.2 | 1335.0 | 38.40 | 44.42 |

### VEC CO-SC

See `VEC_CO_SC_Results_Analysis.pdf` for full results from the DCMOA-based framework.

---

## Outputs

```
cp_rbd_results/                 # CP-RBD run results
├── sweep_*.csv                 # Parameter sweep data
├── convergence_seed*.csv       # Per-generation convergence traces
└── figures/                    # 10 figure types (PDF + PNG)
    ├── fig_energy_vs_vehicles.pdf
    ├── fig_delay_vs_vehicles.pdf
    ├── fig_convergence.pdf
    └── ... (10 total)

outputs/                        # VEC CO-SC run results
├── pareto_pairwise.png
├── convergence_comparison.png
├── pareto_3d.png
└── VEC_CO_SC_Results_Analysis.pdf
```

---

## Reproducibility

All random seeds fixed. Same command → identical results. No GPU required for CP-RBD. VEC CO-SC requires PyTorch for MARL algorithms (MADDPG, MATD3).

---

---

## References

- DCMOA: Dynamic Coevolutionary Multi-Objective Algorithm for VEC (ESWA 2025)
- CP-RBD: Critical-Path and Risk-Bounded Decomposition (this work)
