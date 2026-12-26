# Platform Architecture

The VEC Research Platform consolidates three packages around shared
infrastructure:

```
packages/
  cp-rbd/          # DAG scheduler + 7 baselines (CP-RBD, TD3, DQN, ...)
  sacra-pf/        # Admission control + conformal layer (13 methods + 4 ablations)
  vfc-offloading-rl/  # Gymnasium VFC envs + DRL training
shared/
  schema/          # V1–V11 dataset contract (zero-modification ingestion)
  runner/          # experiment runner w/ checkpoint/resume
  harness/         # unified comparison harness
  metrics/         # shared metric definitions (J_E, J_D, J_B, J_R, coverage, ...)
```

## Data flow

1. **Ingest**: raw dataset → validated against `shared/schema/` (V1–V11) → `Dataset` object
2. **Run**: experiment runner executes each method on identical streams/cells
3. **Measure**: shared metrics (J_E, J_D, J_B, J_R, coverage, service rate)
4. **Report**: unified CSV/JSON summary + figures

## Package boundaries

Each package owns its domain logic and runner integration. The `shared/`
layer owns the contract (schema, metrics) and cross-package orchestration
(runner, harness). Packages meet through `shared/`, with thin adapters in
`packages/*/src` wrapping package methods for the harness; the Option A
bridge (`packages/deadline-risk/src`) additionally imports CP-RBD and
SACRA-PF internals to score their placements through the conformal layer.
