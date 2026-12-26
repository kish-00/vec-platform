# Review Response — Fixes Applied to SACRA-PF

This document maps every finding of the independent technical review
(verdict 6.5/10, "accept with major revisions") to the fix landed in this
package, with file references and verification evidence. Both P0 items and
all P1/P2 items are implemented; both 1,950-cell suites were re-run from
clean checkpoints afterwards, and every dependent number, figure, and
document was regenerated.

> **Addendum (28 Oct 2026, v1.2) — response to the review's v1.1
> addendum.** The archive the review received on 28 October was
> byte-identical to the originally reviewed package: the pre-fix tree was
> uploaded in error, and the post-fix tree documented here never reached
> the reviewer. This package is that post-fix tree, now additionally
> verified against every Table-7 probe via the shipped
> `src/scripts/verify_review_probes.py` (10/10 PASS — see "Verification
> after the fixes" below). One further defect was found and fixed during
> that verification: zero-admission repetitions were scored R_service = 0
> instead of excluded as undefined, which had produced a spurious service
> dip at real d = 90 (0.9303); the NaN convention (same as coverage)
> now applies, summaries were re-aggregated from the shipped checkpoints
> (no cell recomputation needed), and all dependent documents were
> regenerated. The corrected real-data service range is 0.9942–0.9968 at
> every density.

## P0 (release-blocking)

### P0-1 — Stale real-data summary → regenerated everything
- **Fix**: clean full re-run of the real-data suite with the shipped code
  (13 × 5 × 30 = 1950 cells, resumable, `--workers 2`), then regenerated
  `summary.{csv,json}`, `checkpoint.json` (now SHIPPED — it was missing),
  `raw/` record dumps, all 7 `figures_real/` PNGs, `COMPARISON.md`,
  `README.md`, `INTEGRATION_README.md`, and both documentation PDFs from
  the new numbers. The synthetic suite was re-run identically (P0-2 changes
  every cell's stream), so both result directories are internally
  consistent with the shipped code.
- **Evidence**: `results_real/summary.csv` reconciles with
  `results_real/raw/records_*.npy` and with the per-repetition metrics in
  `checkpoint.json` (three-way reconciliation, exact count identities);
  fresh SACRA-PF real numbers — R_adm
  0.287/0.249/0.205/0.221/0.217, R_service 0.9954/0.9968/0.9967/0.9942/
  0.9950, pooled coverage 0.9801–0.9854 (≥ 0.975 everywhere), q ≈ 33–56;
  `replay_fail` column populated (7–30 per SACRA cell).
- The old (stale) summaries are retained outside the package for audit.

### P0-2 — Paired-streams claim was false → seed protocol fixed
- **Fix**: `src/sacra/experiments/runner.py::_cell_seeds` now derives the
  STREAM seed from (GLOBAL_SEED, density, rep) **only** — it drives the
  episode sampler AND the network instance, so all 13 methods at a cell
  receive identical arrival streams and contact geometry. The crc32(method)
  offset now touches only the method's own policy/learner/replay
  generator (METHOD seed). Both suites re-run; every cell's stream changed.
- **Evidence**: new unit test `test_cell_seed_protocol_pairs_streams`
  (identical stream seed across methods; distinct method seeds);
  `test_baseline_replay_failures_counted_not_swallowed`; the seed formula
  is documented identically in README, developer PDF §7, and code.

## P1 (material)

### P1-1 — Replay-failure accounting asymmetries → propagated end-to-end
- `LifecycleResult.n_replay_fail` is populated from test-episode replay
  failures and used by `run_cell` for SACRA-PF and ablation cells (was
  hard-coded `fails = 0`).
- Baselines: training-phase failures no longer leak into metrics; only
  test-phase failures count (metrics cover test episodes for every method).
- `aggregate_reps` sums per-cell `replay_fail` into the aggregated row —
  the CSV column is populated for all 130 rows.
- **Evidence**: fresh summary shows non-zero `replay_fail` for every
  method (SACRA 4–30 synthetic, 7–30 real per cell); docstring of
  `metrics.py` states the contract.

### P1-2 — Two-timescale units → dimensionally coherent, slow_period honoured
- `TwoTimescaleController` now expresses reservation, observed load, and
  route demand in ONE unit: cycles per slow window
  (F_win = capacity × slow_period × slot_s). Init prior = tt_init_frac ×
  F_win; EMA update (Eq. 60) over the closing window's executed cycles;
  gate (Eq. 39–40): demand ≤ R_m + supp_frac × F_win.
- The EMA now fires every `slow_period` slots (3 windows per 24-slot
  episode) via the slot-aligned window loop in `calibration.py::
  _run_episode`, instead of once per episode.
- Re-tuning outcome (disclosed): with coherent units the gate is
  physically non-binding on synthetic 7-task DAGs (max demand ≤ 26% of one
  3-core window — the ablation delta there is ≈ 0, as physics dictates)
  and removes only the largest real workflows (1.7–3.0% of candidate
  routes); on the real workload the ablation also tracks the full method
  on service (R_service 0.9926–0.9961 vs 0.9942–0.9968), so the gate is
  disclosed as protective headroom that does not bind on either shipped
  workload. Config fractions (0.70/0.60) retained; analysis in
  `src/scripts/tt_retune_analysis.py`.
- **Evidence**: `test_two_timescale_reservation_and_gate` (unit coherence
  assertion), `test_slow_windows_fired_every_slow_period` (3 windows per
  episode, window-scoped accounting).

### P1-3 — Real-data deficit re-attribution → gate vs conformal split published
- New instrumentation: `Decision.n_gate_blocked` counts Eq. 39–40 removals
  per arrival (pure bookkeeping; decisions unchanged).
- New probe: `src/scripts/reattribution_probe.py` →
  `results_real/reattribution.json`. Headline: with fixed units the ladder
  (certified bound) accounts for **67–83% of test arrivals**; the gate
  removes **1.7–3.0% of routes**; `no_feasible_route` rejections are ~0.
  Ablation deltas agree: no-conformal +12.0–36.1% admission vs no-TT
  −2.6–+7.1%.
- `COMPARISON.md`, `README.md`, and technical PDF §10 re-state the
  trade-off with the corrected attribution; the pilot-fallback frequency
  is stated (fresh final calibration engages in 14/15 probed lifecycles;
  d=30 mean n_val = 32 < 39 → disclosed fallback) and auditable via the
  `n_val` column.

### P1-4 — eval() on checkpoint keys → ast.literal_eval
- `runner.py` parses checkpoint keys with `ast.literal_eval`; a tampered
  checkpoint can no longer execute code. Documented in the developer PDF.

## P2 (hygiene)

### P2-1 — evaluate.py handover accounting
- Removed the dead `cfg.ho_signal_s * 0.0` term (Eq. 25 path).
- Migration energy charged exactly once (the barrier upload already
  carries the session-state bits; the second `e_tx` term is gone).
- The Eq. 11 dependency transfer now sits on the delay timeline:
  `ready1 = max(mig_end, barrier_end + t_xfer)` and the contact-window
  check covers the full upload interval — handover delays are no longer
  optimistic for transfer-heavy DAGs.

### P2-2 — Harness comparability
- `decide_ms` for baselines now covers the full decision path
  (enumeration → features → act → ladder → admission), matching the
  SACRA-PF `decide()` scope (replay/learning excluded in both).
- Battery feature wiring fixed: writer and reader both use slot 1 of the
  local-state tuple, and the value is the REAL remaining battery fraction
  from the live `EpisodeState` (the neutral 0.8 stub is gone).
- `reward_from` normalises energy by `cfg.battery_usable_j` (was
  hard-coded 3.4 J).

### P2-3 — Documentation accuracy
- Figures + PDFs say "admission rate" (was "provisioning rate").
- The coverage estimand (admission- and replay-conditional, conservative
  vs the theorem's marginal estimand) is stated in the technical PDF §8.3,
  COMPARISON.md, and the conformal docstring context.
- The baseline disclosure is strengthened in the technical PDF §11:
  protocol-level re-implementations at the same decision interface, not
  faithful reproductions of the published machinery.
- The no-conformal ablation's validation-phase detail (w* selected under
  conformal admission even for the ablation, since the lifecycle is
  shared) is disclosed here and in COMPARISON.md context; the ablation
  still re-runs its own complete lifecycle.

### P2-4 — Packaging hygiene
- `LICENSE` (MIT, code only; dataset licences remain in
  `data/real/PROVENANCE.md`) added at the package root.
- `checkpoint.json` ships in BOTH result directories (audit trail + the
  documented resume workflow now actually runs).
- No dead config remains: `slow_period` is honoured by the runtime since
  P1-2.

## Verification after the fixes

- **Review-probe battery: 10/10 PASS** (`src/scripts/verify_review_probes.py`,
  re-implementing the review addendum's Table 7 against this package):
  unit suite 45/45 in ~2 s; static AST seed audit (episode rng + network
  rng derive from the stream seed only); paired streams byte-identical
  across 5 methods × 13 episodes (468 arrivals/method), direct AND through
  the instrumented `run_cell` path, with identical vehicle
  positions/speeds; worst-pair test-phase stream overlap **100.0%**
  (review measured 80.9% before the fix); cross-cell variation (rep = 1,
  d = 60 differ); determinism (run_cell twice → identical non-timing
  metrics + record dumps); checkpoint resume via `ast.literal_eval` →
  zero cells recomputed, R_service bit-identical; record-layer invariants
  (92,271 records in 10 files, 0 violations); three-way
  records/checkpoint/summary reconciliation at all 10 record files.
- 45/45 unit tests pass in ~2 s in the repo layout and inside the packaged
  tree (`python -m pytest src/tests -q`), including the new
  seed-protocol, slow-window-cadence, and window-coherence tests.
- Clean-room check: extracting the tarball into an empty directory and
  running the test suite + the probe battery + figure
  regeneration succeeds with zero setup.
- Both suites were executed from empty checkpoints after the seed fix
  (1,950 cells each; sequential resume chunks — equivalent to a single
  invocation because cell seeds are fully deterministic, which the resume
  and determinism probes verify bit-for-bit); `checkpoint.json` ships
  with both.
- The coverage guarantee — independently verified by the review from raw
  records — still holds on both datasets: synthetic pooled 0.980–0.988,
  real pooled 0.980–0.985, all ≥ 0.975; no-conformal collapses to
  0.15–0.31.
- **Metric convention (new, disclosed)**: service metrics are conditional
  on admission. Zero-admission repetitions (9 real-data cells: SACRA-PF ×2
  at d = 90, no-pareto ×2, no-handover ×1, no-two-timescale ×4) emit NaN
  for R_service/R_miss and are excluded from means — the same convention
  coverage already uses. `metrics.py::cell_metrics` implements it;
  `aggregate_reps` masks stored zero-admission reps for backward
  compatibility; `COMPARISON.md` documents the change and the retraction
  of the earlier "d = 90 regime note".

## Residual doc-sync round (28 Oct 2026, post review v1.2)

The v1.2 re-verification raised the verdict to 8.5/10 and named the last
two stragglers: a stale seed formula in the README and a stale test count
in the technical PDF. Fixing those surfaced two more instances of the same
class, all corrected in this round:

1. **README determinism paragraph** — still showed the pre-fix single-seed
   formula (`... + hash(method) mod 977` inside the cell seed) while
   claiming paired streams three lines below. Now states the two-domain
   protocol exactly as `runner._cell_seeds` implements it: stream seed
   `(GLOBAL_SEED + 1000·density + 100000·rep) mod 2^31` drives the episode
   sampler AND the network instance; method seed `stream + crc32(method)
   mod 977` offsets only policy/learner/replay randomness.
2. **Technical PDF callout** — "44/44 unit tests" → "45/45" (Section 8
   callout row), matching the suite since the zero-admission NaN test.
3. **Technical PDF reproduction block** — "# run the unit suite (44
   tests)" → "(45 tests)" (same file, same defect class).
4. **README test tree** — `test_select.py (16)` → `(18)`: the header said
   45 but the per-file counts summed to 43 because two remediation-round
   tests (window-unit coherence, slow-window cadence) landed without the
   tree being updated. Counts now reconcile: 11 + 18 + 11 + 5 = 45.

- Technical PDF rebuilt via `build_technical_pdf.py` + `merge_pdfs.py
  technical` (18 pages, unchanged structure); text-verified: "45/45" and
  "(45 tests)" present, "44/44", "(44 tests)", "hash(method)" absent,
  `crc32(method) mod 977` present.
- Historical entries in `DEVELOPMENT_LOG.md` (41/41, 44/44) are left
  untouched by design — the log is an append-only build history; its
  latest entries already record 45/45.
- Suite re-run after the edits: **45 passed in ~2 s**.
