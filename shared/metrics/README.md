# Shared Metrics

Common metric definitions used across all packages so results are comparable.

## Primary objectives (CP-RBD / SACRA-PF)

| Symbol | Name | Definition |
|---|---|---|
| J_E | Energy | Total compute + transmit energy (J) |
| J_D | Delay | DAG makespan / completion time (s) |
| J_B | Load imbalance | Variance of MEC server utilisation |
| J_R | Deadline risk | Pr(makespan > T_max) — Monte-Carlo violation probability |

## SACRA-PF admission metrics

| Symbol | Name | Definition |
|---|---|---|
| R_adm | Admission rate | Fraction of admitted DAGs |
| R_service | Service rate | Fraction of admitted DAGs meeting deadlines |
| Coverage | Joint coverage | Pooled simultaneous coverage (target ≥ 0.975) |

## VFC metrics

| Name | Definition |
|---|---|
| Global delay | Average task completion delay |
| Queue congestion | Queue length over time |

## Status

Metric definitions documented here; implementation lives in each package.
`shared/metrics/` will hold a canonical Python module as the next milestone.
