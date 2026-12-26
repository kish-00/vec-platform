# Unified Comparison Harness

Single harness that runs all methods from all packages on identical cells —
enabling apples-to-apples comparison between CP-RBD's 7 algorithms,
SACRA-PF's 13 baselines + 4 ablations, and VFC-Offloading-RL's RL vs
greedy/conventional.

## Implementation

- `shared/harness/harness.py` — `MethodAdapter`, `ComparisonReport`,
  `CompareHarness`. Register each package's algorithms as adapters, then call
  `run_all()` to run them on paired per-cell seeds.
- `shared/tests/test_harness.py` — unit tests for registration, CSV export
  (union of metric keys), empty registry, per-density stats, and paired seeds.

## Usage (from repo root)

```python
from shared.harness import CompareHarness, MethodAdapter

harness = CompareHarness(global_seed=42, results_dir="results/raw")
harness.register(MethodAdapter("CP-RBD", "cp-rbd",
                               lambda s, d, r, seed: {"J_E": 1.0}))
harness.register(MethodAdapter("SACRA-PF", "sacra-pf",
                               lambda s, d, r, seed: {"J_E": 1.0}))
report = harness.run_all(densities=[0.5, 1.0], reps=3, scenario="baseline")
harness.to_csv(report, "results/summary.csv")
harness.to_csv_per_density(report, "results/summary_by_density.csv")
```

Status: scaffold — zero `MethodAdapter`s are registered yet. The next
milestone is wiring CP-RBD's 7 algorithms and SACRA-PF's methods as adapters.
