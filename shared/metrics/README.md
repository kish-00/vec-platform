# Shared Metrics

Canonical metric definitions used across all packages so results are
comparable. Pure NumPy; no heavy ML dependencies.

## Primary objectives (CP-RBD / SACRA-PF)

| Symbol | Name | Definition |
|---|---|---|
| J_E | Energy | Total compute + transmit energy (J) |
| J_D | Delay | DAG makespan / completion time (s) |
| J_B | Load imbalance | Variance of MEC server utilisation |
| J_R | Deadline risk | Fraction of DAGs missing their deadline |

## SACRA-PF admission metrics

| Symbol | Name | Definition |
|---|---|---|
| R_adm | Admission rate | Fraction of offered DAGs admitted |
| R_service | Service rate | Fraction of admitted DAGs meeting deadlines |
| Coverage | Joint coverage | Pooled simultaneous coverage over admitted cells: sum(covered) / sum(total), empty cells excluded (``joint_coverage_pooled``). ``joint_coverage`` is the unweighted mean of per-cell fractions. | target ≥ 0.975 |

## VFC metrics

| Name | Definition |
|---|---|
| Global delay | Average task completion delay (s) |
| Queue congestion | Time-averaged queue length (tasks) |

## Implementation

- `shared/metrics/metrics.py` — `MetricResult` dataclass + `energy`, `delay`,
  `load_imbalance`, `deadline_risk`, `admission_rate`, `service_rate`,
  `joint_coverage`, `global_delay`, `queue_congestion`, `cp_rbd_scalar`.
- `shared/metrics/METRICS.md` — full metric catalog with symbols and ranges.

## Tests

`shared/tests/test_metrics.py` — unit tests for every metric function.
