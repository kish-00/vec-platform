# deadline-risk — CP-RBD x SACRA-PF conformal admission bridge (Option A)

Applies SACRA-PF-style split-conformal admission (delay-only variant of
Eq. 48-56, in `shared/conformal`) to CP-RBD's seven scheduling algorithms on
the real-data scenario, and evaluates three admission policies offline on
identical per-DAG records:

| policy | rule | certificate |
|---|---|---|
| `none` | always execute the algorithm's placement | none (baseline) |
| `gauss` | CP-RBD Eq. (29) `mu + beta*sigma <= deadline` | Gaussian only |
| `confDR` | certified bound `T+ = t_hat + s(ctx)*q <= deadline` | split-conformal marginal `P(T_real <= T+) >= 1-alpha` |
| `sacraConf` | SACRA-PF joint Eq. (56) `T+ <= deadline, E+ <= B` (B non-binding) | SACRA-PF joint coverage `>= 1-alpha` marginal |

Rejected DAGs fall back to all-local execution. `sacraConf` is implemented in
`src/sacra_bridge.py` using SACRA-PF's own `ConformalModel` (joint delay+energy
max-score, alpha = 0.025); realised energy replays the fresh channel through
`compute_service_times` on a copy so the nominal solution is untouched. Split-conformal protocol:
even-index DAGs (across slots) calibrate, odd-index DAGs are scored; policy
metrics are computed on test DAGs only. Service metrics are conditional on
admission (SACRA-PF convention): rejected DAGs contribute no service
observation. Admission-conditional coverage is reported as a diagnostic
only — Corollary 1 scope: no admission-conditional claim is certified.

Layout: `src/bridge.py` (cell runner + offline policy evaluation),
`src/run_smoke.py`. The same cells are registered as `MethodAdapter`s in
`packages/cp-rbd/src/adapters.py` (`<algo>+confDR`, `<algo>+gauss`) for the
cross-package comparison (`scripts/cross_package_smoke.py`).
