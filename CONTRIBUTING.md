# Contributing

Thanks for your interest in the VEC Research Platform. This project is a
research artefact; contributions that improve reproducibility, correctness, or
documentation are especially welcome.

## Workflow: issue → branch → PR

`main` is protected — **never push directly to it.** All changes go through a
pull request that keeps CI green.

1. **Open (or pick up) an issue** describing the change. Small, single-purpose
   issues make review and bisecting easier.
2. **Branch off `main`:**
   ```bash
   git checkout main && git pull
   git checkout -b <type>/<short-slug>      # e.g. fix/cprbd-summary-columns
   ```
   Use conventional prefixes: `feat/`, `fix/`, `test/`, `docs/`, `chore/`.
3. **Make the smallest change that fixes the issue**, plus tests where
   behaviour changes.
4. **Verify locally** (see below).
5. **Open a PR** against `main`. Reference the issue in the body with
   `Fixes #N` so it closes on merge. Keep the PR description focused on *what*
   and *why*.
6. **Wait for CI to be green**, then squash-merge and delete the branch.

## Verify locally

Run every step CI runs before you push:

```bash
# Shared infrastructure tests (73 tests)
python -m pytest shared/tests/ -q

# CP-RBD smoke + package tests
python packages/cp-rbd/src/run_with_real_data.py --smoke
python -m pytest packages/cp-rbd/tests/ -q

# SACRA-PF suite (45 tests)
python -m pytest packages/sacra-pf/src/tests/ -q

# Option A deadline-risk smoke
python packages/deadline-risk/src/run_smoke.py --densities 50 --reps 1 --out /tmp/deadline_risk_smoke.csv

# Cross-package smoke
python scripts/cross_package_smoke.py --densities 30 --reps 1 --out /tmp/cross_package_smoke
```

VFC-Offloading-RL needs Python 3.10/3.11 and a separate environment
(`pip install -r requirements-vfc.txt`); only `import vfcenv` is required to
pass CI.

## Style

- Keep changes consistent with the surrounding modules (naming, structure,
  docstrings).
- Prefer typed, `from __future__ import annotations` modules in `src/`.
- Do not commit generated run artefacts: `results/`, `packages/*/results*/checkpoint.json`,
  `*.npy`, and `*.log` are git-ignored. Checked-in summaries under
  `results*/` are the evidence of record; regenerate with the commands in each
  package README.

## License

By contributing you agree that your contributions are licensed under the
Apache License 2.0 (see `LICENSE`).
