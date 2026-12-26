# Shared Dataset Schema (V1–V11)

Drop-in ingestion contract shared by all packages (`cp-rbd`, `sacra-pf`,
`vfc-offloading-rl`). A dataset that validates here loads with zero code
changes into any package.

## Implementation

- `shared/schema/schema.py` — `Dataset` dataclass, `DatasetError`, `load()`
  validator enforcing V1–V11 (files present, exact columns, numeric coercion,
  `dag_id` uniqueness, vehicle range, arrival/deadline bounds, `n_tasks`
  match, positive cycles/nonnegative bits, edge integrity + acyclicity,
  finite floats, mobility slots).
- `shared/schema/__init__.py` — package exports.
- `shared/tests/test_schema.py` — unit tests for valid loads and every
  rejection rule.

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
| V1 | All five files + meta.json present |
| V2 | Exact column names per table |
| V3 | Numeric columns coerce without error |
| V4 | `dag_id` unique in `dags.csv` and matches across `tasks`/`edges` |
| V4b | `(dag_id, task_id)` unique in `tasks.csv` |
| V5 | `0 <= vehicle_id < n_vehicles` |
| V6 | `arrival_time_s >= 0`, `deadline_s > 0` |
| V7 | `n_tasks` == row count for that dag_id in `tasks.csv` |
| V8 | `cycles > 0`, `bits >= 0` |
| V9 | Edge referential integrity + no self loops + no duplicate edges |
| V10 | Per-DAG acyclicity (Kahn's algorithm) |
| V11 | Mobility slots >= 0, finite values |

All float columns are checked for finiteness (rejects NaN / Inf).
Integer columns reject fractional values. `meta.json` must match
`SCHEMA_VERSION` ("1.0") and contain all documented keys with correct types.
