# Shared Experiment Runner

Common experiment runner with deterministic seeding and checkpoint/resume.

## Design principles

- **Deterministic**: cell seed derived from `(GLOBAL_SEED, density, rep)`;
  drives the episode sampler and contact geometry so all methods at a cell
  receive identical arrival streams (paired streams).
- **Checkpoint/resume**: results written incrementally to `results/raw/`;
  interrupted runs can resume without recomputing completed cells. Each cell
  key includes `(method, scenario, density, rep)` plus a config fingerprint,
  so stale checkpoints are never silently reused after algorithm changes.
- **Package-agnostic**: methods are plugged in through `shared.harness`
  `MethodAdapter`.

## Implementation

- `shared/runner/runner.py` — `Runner` class with `cell_seed()`,
  `run_cells()`, checkpoint/resume, and `summary()`.
- `shared/tests/test_runner.py` — unit tests for seeding, checkpoint/resume,
  scenario-aware keys, name sanitization, and numpy scalar coercion.

## Usage (from repo root)

```python
from shared.runner import Runner

runner = Runner(global_seed=42, results_dir="results/raw")
results = runner.run_cells(
    methods=["CP-RBD", "SACRA-PF"],
    densities=[0.5, 1.0],
    reps=3,
    run_method=lambda method, scenario, density, rep, seed: {"J_E": 1.0},
    scenario="baseline",
)
```
