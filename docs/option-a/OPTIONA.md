# Option A — certified deadline-risk conformal/admission layer (first cut)

**CP-RBD scheduling × SACRA-PF-style conformal admission.** CP-RBD's seven
algorithms run on the real-data scenario cell by cell; per-DAG
(prediction `t_hat`/`e_hat`, fresh-channel realisation `t_real`/`e_real`,
deadline) records are split even→calibration / odd→test, and three admission
policies are evaluated offline on identical records. Rejected DAGs fall back to
all-local execution; service metrics are conditional on admission (SACRA-PF
convention).

| policy | rule | certificate |
|---|---|---|
| `none` | always execute the placement | none |
| `gauss` | CP-RBD Eq. (29) `mu + beta*sigma <= deadline` | Gaussian only |
| `confDR` | `T+ = t_hat + s(ctx)*q <= deadline`, delay-only split-conformal (SACRA-PF Eq. 48-56 variant) | marginal `P(T_real <= T+) >= 1-alpha`, alpha=0.05 |
| `sacraConf` | SACRA-PF joint Eq. (56) via its own `ConformalModel` (joint delay+energy max-score, alpha=0.025, battery non-binding) | SACRA-PF joint coverage `>= 1-alpha` marginal |

Scope guards (Corollary 1): unsupported context → reject; infinite quantile →
cease admission; **admission-conditional coverage is a diagnostic only** — the
certificate is marginal over calibration+test exchangeability for the fixed
rule.

## Results (7 algos × V∈{50,100,200,489} × 3 reps × 4 slots; pooled over 12 cells)

Coverage diagnostics among admitted DAGs (admission-conditional, disclosed):

| algo | none R_svc | gauss R_adm / bound-cov | confDR R_adm / miss / cov | sacraConf R_adm / joint-cov |
|---|---|---|---|---|
| CP-RBD | 1.000 | 1.00 / 0.997 | 1.00 / 0.000 / 0.985 | 1.00 / 0.989 |
| Local | 1.000 | 1.00 / 1.000 | 1.00 / 0.000 / 1.000 | 1.00 / 1.000 |
| Random | 0.847 | 0.68 / 0.877 | 0.34 / 0.012 / 0.984 | 0.01 / 1.000 |
| Greedy | 0.510 | 0.40 / 0.869 | 0.09 / 0.000 / 1.000 | 0.00 / — |
| FullEdge | 0.505 | 0.40 / 0.872 | 0.08 / 0.000 / 1.000 | 0.00 / — |
| DQN | 0.491 | 0.41 / 0.945 | 0.00 / — / — | 0.00 / — |
| TD3 | 0.581 | 0.52 / 0.951 | 0.03 / 0.000 / 1.000 | 0.00 / — |

Reading (prototype scale, disclose small reps):

- **The Gaussian chance constraint under-covers** wherever the scheduler's
  residuals are heavy-tailed: bound coverage 0.87–0.95 ≪ 0.95 target for
  Random/Greedy/FullEdge/DQN/TD3, while `confDR` holds ≥ 0.984 at alpha=0.05
  (admitted miss ≤ 0.012 everywhere it admits) and `sacraConf` ≥ 0.989 at
  alpha=0.025 wherever it admits anything.
- **The certificate is the admission filter**: poor schedulers (DQN) have such
  inflated conformal quantiles that `confDR`/`sacraConf` admit nothing at these
  tight deadlines (deadline_factor=1.0); CP-RBD/Local keep full admission with
  zero misses. TD3+confDR admits 3% with zero misses.
- Pooled raw miss rate over test DAGs is unchanged by admission only through
  the local fallback; rejected DAGs' misses are excluded from conditional
  service metrics per the SACRA-PF convention.

Regenerate with `python3 packages/deadline-risk/src/run_smoke.py --algos Local
FullEdge Random Greedy DQN TD3 CP-RBD --densities 50 100 200 489 --reps 3
--slots 4 --out results/deadline_risk_broad.csv` (rows per algo×V×rep×policy;
CSV is git-ignored under `/results/`).
