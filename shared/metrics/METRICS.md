# Shared Metrics Catalog

Canonical metric definitions used across `cp-rbd`, `sacra-pf`, and
`vfc-offloading-rl` so results are comparable. Pure NumPy; no heavy ML
dependencies.

```python
from vec_platform.metrics import MetricResult
from vec_platform.metrics import energy, delay, load_imbalance, deadline_risk
```

## Primary objectives (CP-RBD / SACRA-PF)

| Symbol | Name | Definition | Range |
|---|---|---|---|
| J_E | Energy | Total compute + transmit energy (J) | ≥ 0 |
| J_D | Delay | DAG / task makespan (s) | ≥ 0 |
| J_B | Load imbalance | Variance of per-MEC server utilisation | ≥ 0 |
| J_R | Deadline risk | Fraction of DAGs with makespan > deadline (empirical Pr violation) | [0, 1] |

## SACRA-PF admission / coverage metrics

| Symbol | Name | Definition | Target |
|---|---|---|---|
| R_adm | Admission rate | Fraction of offered DAGs admitted | [0, 1] |
| R_service | Service rate | Fraction of admitted DAGs meeting deadlines | [0, 1] |
| Coverage | Joint coverage | Pooled simultaneous coverage over admitted cells: sum(covered) / sum(total), empty cells excluded (use ``joint_coverage_pooled``). ``joint_coverage`` remains the unweighted mean of per-cell fractions. | ≥ 0.975 |

## VFC metrics

| Name | Definition |
|---|---|
| global_delay | Average task completion delay (s) |
| queue_congestion | Time-averaged queue length (tasks) |

## CP-RBD scalar objective

```
scalar = w_E*J_E + w_D*J_D + w_B*J_B + w_R*J_R
```

Default weights: `w_energy=1.0, w_delay=1.0, w_load=1.0, w_risk=5.0`.

## Implementation

All functions return `MetricResult(name, value, method, scenario, cell, seed,
extras)` dataclasses carrying the value plus provenance so cross-package
comparisons are reproducible. See `shared/metrics/metrics.py`.

## Tests

`shared/tests/test_metrics.py` — unit tests for every metric function.
