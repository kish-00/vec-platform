# Shared Dataset Schema (V1–V11)

Drop-in ingestion contract shared by all packages (`cp-rbd`, `sacra-pf`,
`vfc-offloading-rl`). A dataset that validates here loads with **zero code
changes** into any package.

## Tables

| File | Columns |
|---|---|
| `dags.csv` | dag_id:int, vehicle_id:int, arrival_time_s:float, deadline_s:float, n_tasks:int |
| `tasks.csv` | dag_id:int, task_id:int, cycles:float(>0), in_bits:float(>=0), out_bits:float(>=0) |
| `edges.csv` | dag_id:int, src:int, dst:int (src != dst, acyclic) |
| `mobility.csv` | vehicle_id:int, slot:int(>=0), x_m:float, speed_mps:float |
| `meta.json` | schema_version, generator_seed, n_vehicles, pool_horizon_s, arrival_rate_per_vehicle, notes |

## Validation rules

| Rule | Description |
|---|---|
| V1 | All five files present |
| V2 | Exact column names per table |
| V3 | Numeric columns coerce to float/int without error |
| V4 | `dag_id` unique in `dags.csv` and matches across `tasks`/`edges` |
| V5 | `0 <= vehicle_id < n_vehicles` |
| V6 | `arrival_time_s >= 0`, `deadline_s > 0` |
| V7 | `n_tasks` == row count for that dag_id in `tasks.csv` |
| V8 | `cycles > 0`, `bits >= 0` |
| V9 | Edge referential integrity + no self loops |
| V10 | Per-DAG acyclicity (Kahn's algorithm) |
| V11 | Mobility slots >= 0, finite values |

Parquet is optional; the core stack is pure NumPy/CSV.

## Location

Reference implementation: `packages/sacra-pf/src/sacra/data/schema.py`
