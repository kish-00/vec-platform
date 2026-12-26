# VEC Research Platform

A unified, open research platform for **vehicular edge computing (VEC)** task offloading,
DAG scheduling, and admission control with statistical guarantees.

It consolidates three research artefacts into one codebase:

| Package | Focus | Key contribution |
|---|---|---|
| `packages/cp-rbd/` | Many-objective DAG scheduling (energy × delay × load × risk) | CP-RBD optimizer + 7 baselines (Local, FullEdge, Random, Greedy, DQN, TD3, CP-RBD), real AVN/EV data adapter |
| `packages/sacra-pf/` | Admission control with statistical guarantees | SACRA-PF conformal layer, Pareto filtering, 13 baselines + 4 ablations, certified coverage ≥ 0.975 |
| `packages/vfc-offloading-rl/` | VFC offloading delay optimization | Gymnasium environments (5/10/20 vehicles), DRL vs greedy/conventional baselines |

Shared infrastructure:
- `shared/schema/` — common dataset schema (V1–V11) for zero-modification ingestion
- `shared/runner/` — common experiment runner with checkpoint/resume
- `shared/harness/` — unified comparison harness across all packages
- `shared/metrics/` — shared metric definitions (J_E, J_D, J_B, J_R, coverage, service rate)

## Status

**Private development.** Not yet published. All three packages are working and verified:

- `cp-rbd`: smoke test (4.7s) + full sweep V∈{50,100,200,489}, R=10 (349.6s); CP-RBD lowest energy (1206.9 J) and delay (147.5 s) at V=489
- `sacra-pf`: 1,950-cell suites re-run; pooled coverage 0.9801–0.9854 (≥ 0.975)
- `vfc-offloading-rl`: 3 Gymnasium scenarios, RL vs greedy/conventional

## Quick start

```bash
# 1. Create environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r packages/cp-rbd/requirements.txt

# 2. Run CP-RBD smoke test
cd packages/cp-rbd/src
python3 run_with_real_data.py --smoke

# 3. Run SACRA-PF experiments
cd ../../sacra-pf/src
python3 scripts/run_experiments.py --help

# 4. Run VFC environments (Python 3.10/3.11 for torch stack;
#    Python 3.14 needs a stubbed stable_baselines3 import)
cd ../../vfc-offloading-rl/src
python3 vfcenv.py
```

> **Python version note:** CP-RBD and SACRA-PF run on Python 3.14.
> VFC-Offloading-RL's full RL stack (torch, stable-baselines3) requires
> Python 3.10/3.11 — no 3.14 wheels exist yet. Core VFC env logic can be
> exercised without torch by stubbing the `stable_baselines3` import.

## Repository layout

```
vec-platform/
├── LICENSE                  Apache 2.0
├── README.md                this file
├── CITATION.cff             citation metadata
├── requirements.txt         shared Python dependencies
├── .gitignore
├── packages/                three research artefacts
│   ├── cp-rbd/              CP-RBD DAG scheduler
│   ├── sacra-pf/            SACRA-PF admission control
│   └── vfc-offloading-rl/   VFC offloading RL envs
├── shared/                  cross-cutting infrastructure
│   ├── schema/              common dataset schema (V1–V11)
│   ├── runner/              common experiment runner
│   ├── harness/             unified comparison harness
│   └── metrics/             shared metric definitions
├── docs/                    architecture, API, reproducibility, references
│   ├── architecture/
│   ├── api/
│   ├── reproducibility/
│   └── references/          research papers (PDFs)
├── scripts/                 top-level orchestration
└── results/                 shared experiment outputs
```

## License

Apache License 2.0. See `LICENSE`.

## Citation

See `CITATION.cff`.
