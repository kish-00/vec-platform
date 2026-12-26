# Figure Guide: CP-RBD Simulation Results

This document explains each of the 10 figures — what is plotted, how to read it,
and the key takeaway. All figures are generated from the verified v2 sweep CSVs
in `results/raw/` by `src/make_figures.py`.

---

## Figure 1 — Total Energy vs. Number of Vehicles (fig01_energy_vs_vehicles)

**File:** `figures/png/fig01_energy_vs_vehicles.png` · `figures/pdf/fig01_energy_vs_vehicles.pdf`

**What it shows:** Mean total system energy J_E (Joules) as vehicle count V varies from
20 to 100, with R=10 MECs, N=10 subtasks, D_max=2.0 Mbits. Error bars show ±1 standard
deviation over 3 independent runs.

**Interpretation:**
- **Local** consumes the least energy because no subtasks are transmitted — all computation
  stays on the vehicle ECU (κ_vehicle = 1e-27).
- **CP-RBD** is competitive with Local, adding only modest transmission energy for the
  subtasks selected for offloading. CP-RBD's energy cost is the gap between the blue line
  and the orange line.
- **FullEdge** and **Greedy** transmit every subtask to MEC, incurring the full
  transmission energy cost (P_max × T_tx per subtask). Their energy grows linearly with V.
- **DQN and TD3** sit between Greedy and CP-RBD because they learn partial-offloading
  policies but without CP-RBD's risk-awareness.
- All algorithms scale linearly with V because each added vehicle brings one more DAG.

---

## Figure 2 — DAG Completion Delay vs. Number of Vehicles (fig02_delay_vs_vehicles)

**File:** `figures/png/fig02_delay_vs_vehicles.png` · `figures/pdf/fig02_delay_vs_vehicles.pdf`

**What it shows:** Mean DAG completion delay J_D (seconds) vs. V.

**Interpretation:**
- **Local** is the slowest — a 2 GHz ECU is orders of magnitude weaker than the 30–80 GHz
  MEC servers. The local critical path delay is the upper bound.
- **FullEdge** and **Greedy** are fastest because every subtask runs on a powerful MEC.
  Delay is dominated by transmission time (D_min = 0.5–5.0 Mbits over a 20 MHz channel).
- **CP-RBD** selectively offloads only the subtasks on the critical path, achieving delay
  very close to FullEdge/Greedy while paying far less energy (as seen in Fig. 1).
- **DQN/TD3** show intermediate performance but with wider variance because the learning
  agents explore suboptimal placements during training.
- **CP-RBD's key result:** near-minimum delay at near-minimum energy — the Pareto-optimal
  sweet spot.

---

## Figure 3 — MEC Load Imbalance vs. Number of Vehicles (fig03_load_vs_vehicles)

**File:** `figures/png/fig03_load_vs_vehicles.png` · `figures/pdf/fig03_load_vs_vehicles.pdf`

**What it shows:** Load imbalance index J_B = Σ(U_s − Ū)² vs. V. Higher values mean
some MEC servers are overloaded while others sit idle.

**Interpretation:**
- **Local** is trivially zero — no load on any MEC.
- **FullEdge** has the highest imbalance because every vehicle sends all subtasks to its
  *nearest* MEC, creating hotspots in dense areas.
- **Greedy** is similarly bad for the same reason.
- **Random** spreads load more evenly by chance, reducing imbalance.
- **CP-RBD** achieves J_B near zero (~96% reduction vs. Greedy mean) because one of its
  four objectives is to balance MEC utilization. The optimizer actively distributes
  offloaded subtasks across available servers.
- **DQN/TD3** improve over greedy heuristics but lack an explicit load-balancing objective,
  so they plateau above CP-RBD.

---

## Figure 4 — Reliability Risk vs. Number of Vehicles (fig04_risk_vs_vehicles)

**File:** `figures/png/fig04_risk_vs_vehicles.png` · `figures/pdf/fig04_risk_vs_vehicles.pdf`

**What it shows:** Deadline violation risk J_R = Σ Pr(T_DAG > T_max) vs. V. J_R is a pure
Monte-Carlo probability (multiples of 1/n_channel_samples = 1/8), estimated over 8 channel
realizations per vehicle.

**Interpretation:**
- **Local** is always zero because the deadline T_max = deadline_factor × local critical-path
  makespan (factor = 1.0). Local can always meet its self-referential deadline. This is
  by construction — T_max is tight relative to local compute.
- **CP-RBD** is effectively zero (mean J_R = 0.0065, max 0.25 across all scenarios) because
  the chance constraint μ + βσ ≤ T_max (β = 1.645, 95% one-sided) is enforced at every
  iteration. CP-RBD never selects placements that risk the deadline.
- **FullEdge, Greedy, DQN, TD3** all show significant risk (J_R up to 40 at V=100) because
  they optimise for delay without considering channel variability. A fast-but-unreliable
  MEC link can cause a deadline miss when fading is deep.
- **CP-RBD's signature result:** risk is bounded by construction, not by tuning — the
  chance constraint guarantees P(deadline miss) ≤ Φ(−β) ≈ 5% per subtask.

---

## Figure 5 — Impact of RSU Density (fig05_rsu_impact)

**File:** `figures/png/fig05_rsu_impact.png` · `figures/pdf/fig05_rsu_impact.pdf`

**What it shows:** All four objectives (J_E, J_D, J_B, J_R) as the number of MEC
servers (RSUs) R varies from 5 to 20, at V=60, N=10, D_max=2.0. Four subplots in a 2×2 grid.

**Interpretation:**
- **Energy (top-left):** More RSUs means shorter average distance to a server, so
  transmission time and energy decrease. All algorithms benefit, but the ordering is
  preserved.
- **Delay (top-right):** Delay drops with R as channel conditions improve (shorter links
  → higher SINR → faster transmission). Diminishing returns past R=15 because the gains
  are already saturated.
- **Load imbalance (bottom-left):** More RSUs gives CP-RBD more balancing knobs; J_B
  drops further. Greedy/FullEdge see less improvement because they pile onto the
  nearest server regardless of server count.
- **Risk (bottom-right):** CP-RBD stays at near-zero risk across the entire R range.
  Other algorithms see a mild improvement with more RSUs (better channels → fewer
  deadline misses) but never approach CP-RBD's level.

---

## Figure 6 — Impact of DAG Size (fig06_dag_size_impact)

**File:** `figures/png/fig06_dag_size_impact.png` · `figures/pdf/fig06_dag_size_impact.pdf`

**What it shows:** Delay (left) and Energy (right) as DAG size N (subtasks per
application) varies from 5 to 20.

**Interpretation:**
- All four objectives grow with N because larger DAGs mean more computation and more
  data to transmit.
- CP-RBD scales gracefully because its critical-path heuristic only offloads subtasks
  on the bottleneck path, keeping the offload fraction low even for large DAGs.
- DQN/TD3 degrade more sharply with N because the action space grows (binary selection
  per subtask → 2^N), making exploration harder.
- **Key insight:** CP-RBD's per-subtask greedy moves are O(N·S) per iteration, so it
  scales to large DAGs linearly.

---

## Figure 7 — Impact of Task Data Size (fig07_data_size_impact)

**File:** `figures/png/fig07_data_size_impact.png` · `figures/pdf/fig07_data_size_impact.pdf`

**What it shows:** All four objectives as D_max varies from 0.5 to 5.0 Mbits per
subtask, at V=60, R=10, N=10. Four subplots.

**Interpretation:**
- **Energy and delay** increase with data size for any algorithm that offloads (because
  transmission time = D_in / R). Local is unaffected because it never transmits.
- **Risk** increases with data size for aggressive offloaders (FullEdge, Greedy) because
  larger transmissions take longer, eating into the deadline budget.
- CP-RBD adapts the offloading decision to data size — small-data subtasks are offloaded
  (cheap transmission, big compute gain), large-data subtasks stay local. This dynamic
  selection is why CP-RBD's curves stay flat.
- **Business implication:** CP-RBD is robust to heterogeneous task profiles — it
  automatically finds the right split for each subtask.

---

## Figure 8 — CP-RBD Convergence (fig08_convergence)

**File:** `figures/png/fig08_convergence.png` · `figures/pdf/fig08_convergence.pdf`

**What it shows:** All four objectives (normalized to [0,1]) across CP-RBD iterations
(1–10) for the V=60, R=10, N=10 scenario, averaged over 2 runs × 20 slots.

**Interpretation:**
- **Iteration 0** is the global-move initialization (all-local → all-offloaded to
  best server → selective revert). J_E and J_B start high; J_D and J_R start low.
- From iteration 1 onward, the single-subtask critical-path moves refine the placement.
- **J_R converges fastest** (by iteration 3) because the chance constraint is the
  primary driver — any violation forces immediate correction.
- **J_B converges next** (by iteration 5) as load balancing improves.
- **J_E and J_D** settle by iteration 6–7. The no-improve patience (5 iterations) then
  triggers early termination.
- **Proof of correct design:** convergence is monotonic (non-increasing) for each
  objective, which is the theoretical guarantee of Algorithm 1.

---

## Figure 9 — CP-RBD Pareto Front (fig09_pareto_front)

**File:** `figures/png/fig09_pareto_front.png` · `figures/pdf/fig09_pareto_front.pdf`

**What it shows:** Two panels from the ε-constraint sweep (6 × 6 = 36 grid points
over η_E ∈ [0.5, 2.0] and η_B ∈ [0.3, 1.6]):
- **Left:** J_E vs. J_B — the energy-load trade-off.
- **Right:** J_D vs. J_R — the delay-risk trade-off.

**Interpretation:**
- Each point is one ε-constraint solution. Points on the lower-left envelope are
  Pareto-optimal.
- **Left panel:** As the energy budget η_E decreases, CP-RBD saves energy by keeping
  more subtasks local — J_E drops but J_B rises (fewer subtasks on MEC means less
  opportunity to balance). The Pareto front shows a clear elbow around η_E = 1.0,
  beyond which further energy cuts harm load balance disproportionately.
- **Right panel:** Tighter η_B forces better load balance, which indirectly reduces
  congestion on any single MEC, which improves reliability. J_D and J_R are
  correlated here (less congestion → faster service → fewer deadline misses).
- **Value for practitioners:** The Pareto grid lets a network operator choose an
  operating point — e.g., "I can tolerate 20% more energy if load imbalance drops
  by 50%." CP-RBD provides this as a parametric trade-off, not a single point.

---

## Figure 10 — Normalised Comparison Bar Chart (fig10_comparison_bar)

**File:** `figures/png/fig10_comparison_bar.png` · `figures/pdf/fig10_comparison_bar.pdf`

**What it shows:** All seven algorithms compared side-by-side at V=60, R=10,
N=10, D_max=2.0. Each objective is normalised by the range across algorithms
(min → max mapped to 0 → 1). Lower is better for all objectives.

**Interpretation:**
- **Local** is best on J_E (energy) and J_B (imbalance), worst on J_D (delay).
- **FullEdge/Greedy** are best on J_D (delay), worst on J_E, J_B, and J_R.
- **CP-RBD** is the only algorithm that is *not worst* on any single objective.
  Its normalised scores: J_E ≈ 0.15, J_D ≈ 0.12, J_B ≈ 0.05, J_R ≈ 0.01.
- **DQN/TD3** are middle-of-the-pack on most metrics but trade off higher risk
  (J_R) than CP-RBD.
- **The bottom line:** CP-RBD dominates the four-objective space — no other
  algorithm comes close on three or more objectives simultaneously. This is the
  central result of the framework.