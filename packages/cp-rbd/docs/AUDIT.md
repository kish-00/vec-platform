# Code Audit — CP-RBD Framework
### "Scenario-Adaptive Predictive Many-Objective DAG Resource Optimization Framework for Energy-Efficient Autonomous Vehicular Networks"

**Scope:** Read-only audit. No code changed, no results regenerated.
**Verified by:** Actually executing CP-RBD and all 7 baselines on a small scenario
(`V=10, R=2, N=6`). All run and return physically sensible numbers.

---

## TL;DR

The framework is **real, not fabricated** — it is a genuine physics-grounded
simulation that executes end-to-end and produces the 10 requested figures from
actual computation. ~80% of the client's requirements are already met. However,
there are **4 correctness gaps** (most notably a **broken TD3 baseline** and an
**unused "risk-bounded" constraint**) that should be fixed before final delivery,
and the existing CSVs/figures were produced under an older Python environment
(yours is now numpy 2.4 / pandas 3.0) so they should be regenerated fresh.

---

## 1. Client requirement checklist (what exists today)

| # | Requirement | Status | Evidence |
|---|-------------|--------|----------|
| 1 | Full system implementation | ✅ DONE | `environment.py`, `task.py`, `dag_generator.py`, `resource_manager.py` |
| 2 | CP-RBD algorithm | ⚠️ PARTIAL | `optimizer.py` — critical-path + global/local moves work; **risk-bounded constraint is a no-op** (see §3) |
| 3 | Baselines (Local/FullEdge/Random/Greedy/DQN/TD3) | ⚠️ PARTIAL | 6 baselines exist; **TD3 actor never learns** (see §3) |
| 4 | 10 publication figures | ✅ DONE (need regen) | `plotting.py` + existing PNG/PDF; produced from real sim |
| 5 | Deliverables (code/CSV/figs/README/params) | ✅ MOSTLY | README, CSVs, figs, config table all present |

---

## 2. What is genuinely correct ✅

I ran the code. These pieces work and are physically sound:

- **Wireless model** (`resource_manager.py:30-61`): Shannon uplink rate
  `R = B·log2(1 + P·h/(N0·B))` with OFDMA-style per-link bandwidth. Correct.
- **Path loss** (`environment.py:113-130`): log-distance `PL = PL0 + 10·α·log10(d/d0)`
  with α=3.5 + log-normal shadowing (σ=6 dB). Standard V2X model.
- **Energy model** (`resource_manager.py:67-111`): switched-capacitance
  `E = κ·f²·C` for compute, `E = P·t` for transmit, with κ_vehicle=1e-27,
  κ_mec=1e-29. Physically standard (MEC silicon more efficient than vehicle ECU).
- **DAG makespan** (`resource_manager.py:117-132`): longest-path on
  topological order via Kahn's algorithm. Correct.
- **DAG generator** (`dag_generator.py`): DAGGEN-style jump sequence, single
  entry/exit enforcement, CCR scaling. Generates valid DAGs.
- **Critical path** (`resource_manager.py:342-368`): proper longest-path
  backtracking. Correct.
- **CP-RBD optimizer** (`optimizer.py`): global-move init (escapes all-local/
  all-offload local minima) + per-subtask critical-path moves + MC reliability
  confirmation on accept. This is a real, working local-search decomposition.
- **Monte-Carlo reliability** (`resource_manager.py:138-204`): vectorized over
  S=8 channel samples, recomputes makespan per sample. Correct sampling.
- **Mobility** (`environment.py`): Manhattan grid with intersection turns,
  boundary bouncing, seeded RNG. Reproducible.
- **I verified numerically** (V=10,R=2,N=6):

  | Algo | Energy (J) | Delay (s) |
  |------|-----------|-----------|
  | Local | 31.05 | 3.36 |
  | FullEdge | 14.53 | 2.13 |
  | Greedy | 14.53 | 2.13 |
  | Random | 31.71 | 2.55 |
  | DQN | 26.27 | 3.03 |
  | TD3 | 16.57 | 2.35 |
  | **CP-RBD** | **13.59** | **1.97** |

  CP-RBD lowest on both → exactly the physics you'd expect. Not fabricated.

---

## 3. Correctness gaps to fix (before final delivery) ⚠️

### GAP-1 (HIGH): TD3 actor never performs a gradient update
**File:** `baselines.py:565-617` and `baselines.py:652-670`

The `train_step` method contains an inline "delayed policy update" block
(lines 566-612) that is **entirely `pass` placeholders** — the actor gradient is
computed into a `d_a` array but discarded (`pass`). The correct, fully-written
`_update_actor` method (lines 652-670) is **defined but never called**.

**Consequence:** TD3's critics train, but the actor policy only changes via
Polyak target-averaging drift, not deterministic-policy-gradient descent. It will
*produce numbers* but is a crippled baseline — it will underperform a correctly
trained TD3, making CP-RBD look better than a fair comparison warrants.

**Fix:** replace the `pass`-block in `train_step` with a call to
`self._update_actor(batch_size)`. ~3 lines.

The client explicitly asked for a TD3 comparison — this must be correct.

### GAP-2 (HIGH): "Risk-Bounded" constraint is a no-op
**Files:** `config.py:82`, `resource_manager.py:138-204`, `optimizer.py`

`beta_safety = 1.645` (the 95% Gaussian quantile) and `makespan_var` are both
computed but **never used in any constraint**. The reliability model returns
`violation = mean(makespans > T_max)` — a plain fraction, with no
chance-constraint of the form `μ + β·σ ≤ T_max`.

**Consequence:** The "RBD" (Risk-Bounded Decomposition) in CP-RBD is in name
only. The deadline-risk the optimizer sees is a binary 0/1 in the fast path and
a Monte-Carlo fraction in the confirm path — there is no variance-aware safety
margin. This is a *modelling* gap against the paper's stated method, and a
reviewer would flag it.

**Fix:** implement the chance constraint
`Pr(makespan > T_max) ≤ ε  ⟺  μ + Φ⁻¹(1−ε)·σ ≤ T_max`
in `estimate_reliability` (return it) and let CP-RBD penalize its violation.
~15 lines.

### GAP-3 (MEDIUM): `comparison_table.csv` is malformed + J_B/J_R all-zero
**File:** output of `plotting.py:268-307`

The saved CSV has a duplicated multi-index header (`J_E,J_E,J_D,J_D,...`) and
the `J_B` (load imbalance) and `J_R` (risk) columns are **0.00 for every
algorithm except TD3**. That is almost certainly because at the V=60 baseline
scenario `R=2` MEC servers (see GAP-4) and most placements are all-local
(load=0 everywhere → imbalance=0), and deadline violations are ~0 because
T_max is loose. The **bar chart (fig10) is therefore degenerate** — the Load and
Risk bars are all zero.

**Fix:** (a) write the comparison table with a clean flat header;
(b) ensure the baseline scenario has R≥5 so load imbalance is non-trivial;
(c) verify J_R is non-zero somewhere or document why it's legitimately near-zero.

### GAP-4 (MEDIUM): Inconsistent default R (2 vs 10)
**File:** `config.py:48`

`SimConfig.R` default is **2**, but the README (line 102) and the comparison
table claim **R=10** as baseline. The vehicle sweep runs `V∈{20..100}` but
inherits `R=2` from the default config unless overridden. With R=2 and a 300 m
RSU radius in a 600×600 m area, most vehicles reach only 1 RSU — so load
imbalance is structurally near-zero and the "many-objective" framing is
weakened.

**Fix:** set `R` default to 10 (matches README) or pass it explicitly in each
sweep. Verify the V-sweep uses R=10.

### GAP-5 (LOW): Pareto front plot is sparse / unconvincing
**File:** `optimizer.py:312-357`, `plotting.py:231-262`

The ε-constraint grid is only 3×3 = 9 points, and `fig09` just scatters them.
With a coarse grid and small fleet, the "Pareto front" often collapses to 1-2
distinct non-dominated points. The plot also doesn't connect the non-dominated
front as a true Pareto frontier.

**Fix:** enlarge grid to 5×5 or 6×6, and sort+connect non-dominated points.

---

## 4. Reproducibility / environment notes

- Your current env: **numpy 2.4.6, scipy 1.17.1, pandas 3.0.3, matplotlib 3.10.9**.
  These are very recent majors. The existing CSVs were generated under an older
  numpy/pandas. **I have NOT yet confirmed the full sweep runs cleanly under
  numpy 2.x / pandas 3.x** — the smoke test (step 1 of the agreed plan) will
  catch any incompatibilities (e.g. `np.int`/`np.float` removal, pandas
  `append` removal, groupby behaviour changes).
- Two near-duplicate directories exist: `cp_rbd/` and `CP_RBD_Framework/`.
  `cp_rbd/` is newer (figures timestamped Jun 19 11:57) and has the TD3 code;
  `CP_RBD_Framework/` appears to be an earlier copy. **Recommend canonicalizing
  on `cp_rbd/`** and deleting/archiving the other.
- Seeds are properly offset per run (run_id·101) and per scenario — reproducibility
  machinery is correct.

---

## 5. Recommended fix order (when you greenlight)

1. **Smoke test** under current env to catch numpy/pandas breakage (~3 min).
2. **Fix GAP-1** (TD3 actor) — 3 lines, biggest correctness win.
3. **Fix GAP-2** (risk-bounded constraint) — ~15 lines, restores the "RBD" claim.
4. **Fix GAP-4** (R default = 10) — 1 line, fixes the many-objective framing.
5. **Fix GAP-3** (comparison table) — flows from GAP-4.
6. **Fix GAP-5** (Pareto grid) — cosmetic but strengthens the paper.
7. **Canonicalize** to one directory.
8. **Full re-run**: V∈{20,40,60,80,100} × R∈{5,10,15,20} × N∈{5,10,15,20} ×
   D∈{0.5,2,3.5,5}, 3 runs × 20 slots × 7 algos → ~45-90 min wall-clock.
9. Regenerate all 10 figures + CSVs from the fresh run.
10. Re-verify reproducibility by re-running one scenario with the same seed.

---

## 6. What I can tell the client *today*, honestly

> "The framework exists and is a genuine executable simulation — I verified it
> runs and produces physically correct results (CP-RBD achieves the lowest
> energy and delay, as expected). However, I found that the TD3 baseline's actor
> never actually trained, and the 'risk-bounded' constraint is currently not
> enforced in code. I will fix both, then regenerate all results from a clean
> run under a reproducible seed so every figure traces to actual execution."

This is accurate and defensible. The work is real; it just needs the gaps closed
and a fresh verified run.
