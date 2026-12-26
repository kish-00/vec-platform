# Shared Experiment Runner

Common experiment runner with checkpoint/resume, deterministic seeding, and
paired arrival streams across methods at each cell.

## Design principles

- **Deterministic**: cell seed derived from `(GLOBAL_SEED, density, rep)`; drives
  episode sampler and network instance so all methods at a cell receive
  identical arrival streams and contact geometry.
- **Checkpoint/resume**: results written incrementally to `results/raw/`;
  interrupted runs can resume without recomputing completed cells.
- **Package-agnostic**: the runner imports package modules through a thin
  adapter interface; see `packages/sacra-pf/src/sacra/experiments/runner.py`
  for the reference implementation.

## Status

Reference implementation lives in `packages/sacra-pf/src/sacra/experiments/`.
A platform-level wrapper (`shared/runner/`) is planned as the next milestone
after consolidation.
