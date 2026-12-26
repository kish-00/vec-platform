# shared/conformal — certified deadline-risk bounds

Pure-NumPy split-conformal calibration of a scheduler's makespan prediction,
plus the Gaussian chance-constraint comparator, wired as the admission layer
of Option A (CP-RBD scheduling x SACRA-PF-style conformal admission).

- `ConformalDR` — per-context MAD scales floored at `s_min` (SACRA-PF Eq. 48),
  max-normalised residual score `|T_real - T_hat| / s(ctx)` (Eq. 49-52 delay-only),
  finite-sample quantile `k = ceil((n+1)(1-alpha))` with cease-admission guard
  `k > n -> q = +inf` (Eq. 53-54), certified bound `T+ = T_hat + s(ctx)*q`
  (Eq. 55), admission test with context support (Eq. 56).
- `GaussianDR` — CP-RBD Eq. (29) `mu + beta*sigma <= deadline` comparator
  (valid only under Gaussian residuals; measured empirically, see
  `packages/deadline-risk`).
- `Record` / `empirical_miss_rate` — per-DAG (prediction, realisation,
  deadline) tuples and admission-conditional diagnostics.

Scope guards (Corollary 1): unsupported context -> reject; infinite quantile ->
cease admission; **no admission-conditional coverage claim** — the certificate
`P(T_real <= T+) >= ceil((n+1)(1-alpha))/(n+1) >= 1-alpha` is marginal over
calibration + test exchangeability for the fixed rule.

Tests: `shared/tests/test_conformal.py` (9 tests) run with
`python -m pytest shared/tests/ -q` from the repository root.
