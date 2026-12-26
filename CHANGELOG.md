# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.0] - 2026-12-26

Pre-public preview of the research platform. This entry summarises the history
that predates public tagging; subsequent releases are tracked chronologically.

### Added
- **Option A certified deadline-risk conformal layer** (`packages/deadline-risk` +
  `shared/conformal`): CP-RBD schedules scored through a split-conformal
  admission tier with pilot/validation separation; broad-grid results in
  `docs/option-a/OPTIONA.md`.
- `sacra-pf` conformal admission control (13 methods + 4 ablations) with pooled
  coverage 0.9801–0.9854 ≥ 0.975 target.
- `cp-rbd` many-objective DAG scheduler plus 7 baselines (Local, FullEdge,
  Random, Greedy, DQN, TD3, CP-RBD) and a real AVN/EV data adapter.
- `vfc-offloading-rl` Gymnasium environments (5/10/20 vehicles) — **experimental**
  (Python 3.10/3.11 only).
- Shared infrastructure: V1–V11 dataset schema, checkpointed experiment runner,
  unified comparison harness, shared metrics.
- CI covering shared tests, CP-RBD smoke, SACRA-PF suite, deadline-risk smoke,
  and cross-package smoke.

### Changed
- `_executed` uses like-for-like realised costs (#24).
- Citation metadata set to `Kish-00`; placeholder DOIs removed (#27).

### Notes
- Release hygiene: runtime `checkpoint.json` files and the tracked agent
  `.codegraph` symlink are no longer version-controlled.
