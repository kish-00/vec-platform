# VEC Research Platform

[![CI](https://github.com/kish-00/vec-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/kish-00/vec-platform/actions)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**Research artefact (public).** A unified research platform for **vehicular edge computing (VEC)**
task offloading, DAG scheduling, and admission control with statistical guarantees. Code and
results are released for reproduction and citation; see `CITATION.cff`.

It consolidates four research artefacts into one codebase:

| Package | Focus | Key contribution |
|---|---|---|
| `packages/cp-rbd/` | Many-objective DAG scheduling (energy × delay × load × risk) | CP-RBD optimizer + 7 baselines (Local, FullEdge, Random, Greedy, DQN, TD3, CP-RBD), real AVN/EV data adapter |
| `packages/sacra-pf/` | Admission control with statistical guarantees | SACRA-PF conformal layer, Pareto filtering, 13 baselines + 4 ablations, certified coverage ≥ 0.975 |
| `packages/vfc-offloading-rl/` | VFC offloading delay optimization | Gymnasium environments (5/10/20 vehicles), DRL vs greedy/conventional baselines |
| `packages/vec-co-sc/` | Joint computation offloading & service caching | DCMOA, MADDPG, MATD3 + NEBS/RandomSearch baselines |

Shared infrastructure:
- `shared/schema/` — common dataset schema (V1–V11) for zero-modification ingestion
- `shared/runner/` — common experiment runner with checkpoint/resume
- `shared/harness/` — unified comparison harness across all packages
- `shared/metrics/` — shared metric definitions (J_E, J_D, J_B, J_R, coverage, service rate)

## Status

All three packages are working and verified. The headline contribution is the
**certified deadline-risk conformal layer (Option A)**, which combines CP-RBD
scheduling with the SACRA-PF conformal admission tier; its broad-grid results
(the paper tables) are in [`docs/option-a/OPTIONA.md`](docs/option-a/OPTIONA.md).

| Package | Verification | Result |
|---|---|---|
| `cp-rbd` | Unit tests + smoke test + full sweep V∈{50,100,200,489}, R=10 | PASS (~4.7s smoke; ~349.6s full). CP-RBD lowest energy (1206.9 J) and delay (147.5 s) at V=489 |
| `sacra-pf` | pytest suite | PASS (1,950-cell suites; pooled coverage 0.9801–0.9854 ≥ 0.975) |
| `vfc-offloading-rl` | **Experimental**; import test only | Full RL stack needs Python 3.10/3.11 (torch/stable-baselines3 have no 3.14 wheels) — not a release blocker |

## Quick start

```bash
# 1. Clone and enter
git clone https://github.com/kish-00/vec-platform.git
cd vec-platform

# 2. Create environment (CP-RBD + SACRA-PF + Option A run on Python 3.10+)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. CP-RBD smoke test (~5 s)
cd packages/cp-rbd/src
python run_with_real_data.py --smoke

# 4. SACRA-PF experiments
cd ../../sacra-pf/src
python scripts/run_experiments.py --help

# 5. Option A — deadline-risk conformal bridge (paper tables)
cd ../.. && python packages/deadline-risk/src/run_smoke.py --help

# 6. VFC environments — EXPERIMENTAL, requires Python 3.10 or 3.11
#    (torch / stable-baselines3 have no 3.14 wheels). Use a SEPARATE venv:
python3.11 -m venv .venv-vfc && source .venv-vfc/bin/activate
pip install -r requirements-vfc.txt
cd packages/vfc-offloading-rl/src && python vfcenv.py
```

## Continuous integration

GitHub Actions runs on every push/PR to `main`:

1. Shared infrastructure tests — `shared/tests/`
2. CP-RBD smoke test — `packages/cp-rbd/src/run_with_real_data.py --smoke`
3. SACRA-PF test suite — `packages/sacra-pf/src/tests/`
4. Deadline-risk smoke (Option A conformal bridge)
5. Cross-package smoke (harness + adapters)

VFC-Offloading-RL is exercised by an import job on Python 3.10/3.11; its full RL
training stack is experimental and not part of the release gate.

## Repository layout

```
vec-platform/
├── LICENSE                  Apache License 2.0
├── README.md                this file
├── CITATION.cff             citation metadata (DOI assigned on first release)
├── requirements.txt         shared Python dependencies
├── requirements-vfc.txt     VFC RL stack (Python 3.10/3.11)
├── .gitignore
├── .github/workflows/ci.yml GitHub Actions (5 test steps + VFC import matrix)
├── CONTRIBUTING.md          branch + PR workflow, test commands
├── CHANGELOG.md             release history
├── SECURITY.md              vulnerability reporting
├── packages/                research artefacts
│   ├── cp-rbd/              CP-RBD DAG scheduler (+ docs: audit, conformance, figure guide)
│   ├── sacra-pf/            SACRA-PF admission control (+ tests/)
│   ├── vfc-offloading-rl/   VFC offloading RL envs
│   └── deadline-risk/       Option A bridge: certified deadline-risk admission over CP-RBD schedules
├── shared/                  cross-cutting infrastructure
│   ├── schema/              V1–V11 dataset contract
│   ├── runner/              experiment runner scaffold
│   ├── harness/             unified comparison harness scaffold
│   ├── metrics/             shared metric definitions
│   └── conformal/           certified deadline-risk conformal layer (Option A)
├── docs/                    architecture, API, reproducibility, references
│   ├── architecture/ARCHITECTURE.md
│   ├── api/API.md
│   ├── reproducibility/REPRODUCIBILITY.md
│   ├── option-a/OPTIONA.md  certified deadline-risk conformal layer findings
│   └── references/          research papers (PDFs) + REFERENCES.md
├── scripts/                 top-level orchestration (smoke_test.sh)
└── .archives/               preserved legacy Git histories (not tracked, local only)
```

## License

Apache License 2.0. See `LICENSE`.

## Citation

See `CITATION.cff`. The archived release is on Zenodo at [10.5281/zenodo.25667870](https://doi.org/10.5281/zenodo.25667870) (concept DOI for all versions: 10.5281/zenodo.25667869).

```
@software{vec-platform-2026,
  author       = {Kish-00},
  title        = {VEC Research Platform},
  year         = 2026,
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25667870},
  url          = {https://github.com/kish-00/vec-platform}
}
```
