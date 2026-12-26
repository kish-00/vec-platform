# Option A — certified deadline-risk conformal/admission layer (first cut)

**CP-RBD scheduling × SACRA-PF-style conformal admission.** CP-RBD's seven
algorithms run on the real-data scenario cell by cell; per-DAG
(prediction `t_hat`/`e_hat`, fresh-channel realisation `t_real`/`e_real`,
deadline) records are split even→calibration / odd→test, and four admission
policies are evaluated offline on identical records. Conformal scales and
quantiles are fitted on disjoint calibration sub-pools (pilot / validation
separation); the test set is never used for calibration. Rejected DAGs fall
back to all-local execution; service metrics are conditional on admission
(SACRA-PF convention).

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
| CP-RBD | 1.000 | 1.00 / 0.998 | 1.00 / 0.000 / 0.985 | 1.00 / 0.989 |
| Local | 1.000 | 1.00 / 1.000 | 1.00 / 0.000 / 1.000 | 1.00 / 1.000 |
| Random | 0.850 | 0.70 / 0.884 | 0.30 / 0.009 / 0.991 | 0.04 / 0.997 |
| Greedy | 0.528 | 0.39 / 0.859 | 0.12 / 0.000 / 1.000 | 0.01 / 1.000 |
| FullEdge | 0.522 | 0.38 / 0.863 | 0.09 / 0.000 / 1.000 | 0.01 / 1.000 |
| DQN | 0.494 | 0.42 / 0.934 | 0.00 / 0.000 / 1.000 | 0.00 / — |
| TD3 | 0.595 | 0.53 / 0.946 | 0.08 / 0.000 / 1.000 | 0.00 / — |

Reading (prototype scale, disclose small reps):

- **The Gaussian chance constraint under-covers** wherever the scheduler's
  residuals are heavy-tailed: bound coverage 0.86–0.93 ≪ 0.95 target for
  Random/Greedy/FullEdge/DQN/TD3, while `confDR` holds ≥ 0.985 at alpha=0.05
  (admitted miss ≤ 0.009 everywhere it admits) and `sacraConf` ≥ 0.989 at
  alpha=0.025 wherever it admits anything.
- **The certificate is the admission filter**: poor schedulers (DQN, TD3)
  have such inflated conformal quantiles that `confDR` admits almost nothing
  (0.04% / 8%) and `sacraConf` admits nothing at these tight deadlines
  (deadline_factor=1.0); CP-RBD/Local keep full admission with zero misses.
  Greedy/FullEdge admit ~0.1% with zero misses.
- Pooled raw miss rate over test DAGs is unchanged by admission only through
  the local fallback; rejected DAGs' misses are excluded from conditional
  service metrics per the SACRA-PF convention.

Regenerate with `python3 packages/deadline-risk/src/run_smoke.py --algos Local
FullEdge Random Greedy DQN TD3 CP-RBD --densities 50 100 200 489 --reps 3
--slots 4 --out results/deadline_risk_broad.csv` (rows per algo×V×rep×policy;
CSV is git-ignored under `/results/`).
