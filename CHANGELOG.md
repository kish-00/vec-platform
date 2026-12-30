# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `packages/vec-co-sc/`: CO-SC framework (DCMOA, MADDPG, MATD3, NEBS,
  RandomSearch), absorbed from the legacy `vec-cos-sc` repository with full
  git history via `git subtree add` (22 commits). The legacy `cp_rbd` copy is
  intentionally omitted: `packages/cp-rbd/` is the audited, DOI'd canonical
  implementation.
- CI job `cosc-test` (Python 3.11/3.12, CPU torch) running the 73 CO-SC tests.

## [1.0.0] - 2026-12-26

First public release.

### Added
- CP-RBD test suite (`packages/cp-rbd/tests/`): unit tests for the DAG/Solution
  data structures and generator, plus an end-to-end smoke test asserting the
  `smoke_V50_all.csv` artefact contract (columns, all 7 algorithms, finite
  positive metrics). Wired into CI as its own step (#32).
- VFC import CI job on Python 3.10/3.11 (`vfc-import`) installing the pinned
  torch/SB3 stack and asserting `import vfcenv` — experimental package,
  surfaced but not gating the release (#34).
- `CONTRIBUTING.md` (branch + PR workflow, local verification commands),
  `CHANGELOG.md`, `SECURITY.md` (#30).

### Changed
- README: framed as a public research artefact with the Option A certified
  deadline-risk conformal layer as the headline contribution; full 5-step CI
  matrix documented; VFC marked experimental (Python 3.10/3.11) with the
  separate-venv quick start (#30).
- `docs/references/REFERENCES.md` rewritten to match the actual reference
  files across `docs/references/` and `packages/sacra-pf/`, with a
  redistribution note for third-party publisher PDFs (#36).

### Removed
- Runtime resume checkpoints (`packages/*/results*/checkpoint.json`, ~15 MB)
  and a tracked agent `.codegraph` symlink are no longer version-controlled;
  both are git-ignored (#30).

### Notes
- Open research follow-ups tracked in issues #28 (battery-aware joint
  admission) and #29 (n_min=30 calibration cliff).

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
