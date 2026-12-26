# Reproducibility

## Seeds

All randomness is seeded. Cell seeds derived from `(GLOBAL_SEED, density, rep)`
so all methods at a cell receive identical arrival streams and contact
geometry (paired streams).

## Per-package reproducibility

### CP-RBD
- Smoke test: `packages/cp-rbd/src/run_with_real_data.py --smoke` (~4.7s)
- Full sweep: V∈{50,100,200,489}, R=10, 7 algorithms (~349.6s)
- Seed: `SimConfig.seed = 42`, per-run offset `run_id * 101`

### SACRA-PF
- 1,950-cell suites (13 methods × 5 densities × 30 reps), checkpoint/resume
- Pooled coverage 0.9801–0.9854 (≥ 0.975 target)

### VFC-Offloading-RL
- 3 Gymnasium scenarios (5/10/20 vehicles)
- DRL vs greedy/conventional baselines

## Regenerating results

Run `scripts/smoke_test.sh` to verify all packages load and execute. Full
regeneration is per-package (see each package's README).

## Environment

Core requirements: `requirements.txt` (numpy, scipy, pandas, matplotlib,
openpyxl, reportlab, pypdf, pytest). VFC extras: `requirements-vfc.txt`.
