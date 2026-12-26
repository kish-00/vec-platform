# Unified Comparison Harness

Single harness that runs all methods from all packages on identical candidate
sets, schedulers, contact windows, admission, and replay paths — enabling
apples-to-apples comparison between CP-RBD's 7 algorithms, SACRA-PF's 13
baselines + 4 ablations, and VFC-Offloading-RL's RL vs greedy/conventional.

## Planned structure

- `shared/harness/compare.py` — top-level entrypoint: `--package`, `--method`,
  `--scenario`, `--reps`
- `shared/harness/registry.py` — method registry (each package registers its
  algorithms under a common interface)
- `shared/harness/report.py` — unified CSV/JSON summary + figures

## Status

Scaffold only. Each package currently has its own runner; unification is the
next milestone after consolidation.
