"""Build the SACRA-PF Technical Documentation body PDF (ReportLab).

Chapter map (Step 3.5 numbering plan):
  cover(-) -> toc(-) -> 1 Overview & Guarantees / 2 System Model /
  3 Candidate Generation / 4 Multi-Objective Selection /
  5 Split-Conformal Calibration / 6 Two-Timescale Provisioning /
  7 Algorithms & Lifecycle / 8 Experimental Evaluation /
  9 Ablation Study / 10 Reproducibility
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pdf_common import (S, Spacer, PageBreak, bullet, build_doc, callout_row,
                        code_block, figure_block, h1_block, heading, para,
                        table_block, toc_page)

def _find_root():
    """Walk up to the directory holding data/reference (works for the repo
    layout scripts/ at root AND the packaged layout src/scripts/)."""
    p = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        p = os.path.dirname(p)
        if os.path.exists(os.path.join(p, "data", "reference", "dags.csv")):
            return p
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


ROOT = _find_root()
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "body_technical.pdf")

story = []
story += toc_page()
story.append(PageBreak())

# ══ 1. OVERVIEW AND GUARANTEES ════════════════════════════════════════════
story += h1_block("1. Overview and Guarantees", para(
    "SACRA-PF (Statistics-guaranteed Admission-Controlled Resource Allocation "
    "with Pareto Filtering) is a research-grade implementation of the client's "
    "vehicular edge computing (VEC) admission framework. The system answers one "
    "question at every task-workflow arrival: <b>may this workflow be admitted "
    "under a certified joint delay-and-energy guarantee, and if so, which "
    "execution plan should serve it?</b> Every admitted workflow carries an "
    "upper confidence bound on both its realized delay and its realized energy "
    "consumption, produced by a split-conformal layer that is recalibrated on "
    "a rolling stream of executed records. The implementation maps every "
    "equation of the source paper to tested code, and every design component "
    "is exercised by the full experiment suite documented in Section 8."))
story.append(para(
    "The architecture is deliberately layered so that each concern remains "
    "isolated and independently testable. A physics layer implements the "
    "communication and computation model of the paper: Shannon-rate uplinks "
    "with Rayleigh fading, DVFS-style compute energy, battery reserves, and "
    "contact windows between vehicles and road-side servers. A candidate layer "
    "enumerates feasible execution topologies (local, MEC, and handover routes) "
    "and simulates their insertion into non-preemptive per-core schedules. A "
    "selection layer reduces the candidate set to the Pareto front and picks an "
    "operating point with an augmented weighted Tchebycheff scalarization. "
    "Finally, a statistical layer certifies the chosen plan: split-conformal "
    "bounds gate admission, and a two-timescale controller provisions server "
    "capacity so that the guarantee remains enforceable at the pool level."))
story += callout_row([
    ("98.0%", "joint coverage at d=150 (target 97.5%)"),
    ("+32.5%", "admission rate vs best baseline (d=150)"),
    ("0.997\u20130.999", "R_service among admitted, all densities"),
    ("0.62 ms", "mean per-arrival decision time (reference set)"),
])
story.append(para(
    "Two properties distinguish SACRA-PF from the deep-reinforcement-learning "
    "baselines it is compared against. First, the guarantee is distribution-free "
    "and finite-sample: coverage of the conformal bound holds with probability "
    "at least 1\u2212\u03b1 = 97.5% under exchangeability, without any assumption on "
    "the delay or energy distributions (Theorem 1 of the paper, verified "
    "empirically in Section 8.3). Second, the decision rule is a explicit "
    "scalarization of a Pareto front rather than a learned policy, so every "
    "admission is auditable: one can always trace which candidates were "
    "feasible, which were non-dominated, which passed the certified admission "
    "test, and why the winner was selected. The four ablations in Section 9 "
    "quantify exactly how much each component \u2014 conformal calibration, Pareto "
    "filtering, handover routes, and two-timescale provisioning \u2014 contributes "
    "to the overall behaviour."))

# ══ 2. SYSTEM MODEL ═══════════════════════════════════════════════════════
story += h1_block("2. System Model", para(
    "The physical scenario is a 2 km ring road with MEC servers parked at "
    "fixed positions and vehicles moving at lane speeds. Time is discretized "
    "into 1 s decision slots and each episode spans 24 slots. Vehicles generate "
    "task workflows (DAGs) as a Poisson process with per-vehicle rate "
    "\u03bb = 0.05 workflows/s. Each workflow consists of 6\u20138 tasks with "
    "precedence edges, per-task input sizes, and per-task cycle requirements; "
    "its deadline is set as a slack factor drawn from (0.9, 1.3) multiplying "
    "the estimated critical-path delay, following the paper's deadline "
    "construction. The table below lists the principal configuration values "
    "together with the equations they parameterize."))
story += table_block(
    "Principal configuration parameters",
    [["Parameter", "Symbol / Source", "Value"],
     ["Decision slot length", "\u0394t", "1.0 s"],
     ["Episode horizon", "T", "24 slots"],
     ["Ring road length", "L", "2000 m"],
     ["Uplink bandwidth", "W (Eq. 5)", "1.0 MHz per vehicle"],
     ["Noise power density", "N<sub>0</sub> (Eq. 5)", "\u2212174 dBm/Hz class"],
     ["Vehicle CPU (critical path)", "f<sub>hi</sub> (Eq. 7)", "0.9 GHz"],
     ["Vehicle CPU (non-critical)", "f<sub>lo</sub> (Eq. 7)", "0.6 GHz"],
     ["MEC server core speed", "f<sub>mec</sub> (Eq. 7)", "2.2 GHz"],
     ["Deadline slack", "\u03c3 (deadline construction)", "U(0.9, 1.3)"],
     ["Energy budget", "B (Eq. 20)", "4.0 J per episode"],
     ["Battery reserve", "\u03c1 (Eq. 20)", "15%"],
     ["Arrival rate", "\u03bb", "0.05 /veh/s"],
     ["Conformal level", "\u03b1 (Eq. 53)", "0.025"],
     ["Context support floor", "n<sub>min</sub> (Eq. 56)", "50 records"],
     ["Weight grid", "\u03a9 (Algorithm 2)", "(0.3, 0.5, 0.7)"],
     ["EMA smoothing", "\u03b7 (Eq. 60)", "0.35"],
     ["Supplementary lease cap", "\u03ba<sub>sup</sub> (Eq. 39\u201340)", "60% of capacity"]],
    [0.34, 0.33, 0.33],
    "Table 2.1 - Configuration constants used throughout the implementation. "
    "Vehicle CPU speeds are deliberately weakened relative to server cores so "
    "that offloading decisions matter at all densities.")
story.append(heading("2.1 Workflows and phase constraints", 1))
story.append(para(
    "A workflow W = (V, E) is a directed acyclic graph whose vertices carry "
    "workload c<sub>i</sub> (in cycles) and input size d<sub>i</sub> (in bits). "
    "Task depths are computed by Kahn topological sorting, and the critical "
    "path (the chain maximizing estimated cycles) defines the workflow's "
    "critical set. Equation (4) of the paper constrains execution phases: a "
    "task may only start after all its parents have finished transferring and "
    "executing, expressed as a phase vector z with z<sub>j</sub> \u2265 z<sub>i</sub> "
    "for every edge (i, j). The implementation asserts this property on every "
    "enumerated topology, so a phase-constraint violation cannot silently "
    "reach the scheduler. The deadline is relative to the workflow arrival "
    "time, D = \u03c3 \u00b7 (\u0108<sub>cp</sub> + 0.35 s), where \u0108<sub>cp</sub> is the "
    "critical-path estimate; all admission comparisons in both SACRA-PF and "
    "the baselines use this relative deadline consistently."))
story.append(heading("2.2 Communication and computation primitives", 1))
story.append(para(
    "Equation (5) gives the uplink rate r = W log<sub>2</sub>(1 + P\u00b7|h|<super>2</super>/(N<sub>0</sub>W)) "
    "with channel gain |h|<super>2</super> from free-space path loss over the ring-road "
    "distance; realized rates draw Rayleigh fading multiplicatively (mean one) "
    "and are floored at a minimum rate, so that prediction uncertainty is "
    "genuine rather than synthetic. Equation (7) converts cycles to compute "
    "delay \u03c4 = c/f at the executing frequency. Energy follows the DVFS model "
    "of Equations (15)\u2013(18): dynamic energy \u03baf<super>2</super>c per task with \u03ba = "
    "10<super>-28</super> class coefficient, plus transmit and receive energies proportional "
    "to transferred bits and rate. Equation (20) accumulates per-vehicle "
    "battery draw over an episode and enforces the reserve fraction \u03c1: a "
    "vehicle whose remaining usable energy B(1\u2212\u03c1) falls below the next "
    "candidate's expected cost cannot execute locally and must offload or be "
    "rejected. Equation (11) transfers results along dependency edges: a "
    "child task's start must wait for its parents' outputs, charged at the "
    "downlink rate of the server serving the parent."))
story.append(heading("2.3 Contact windows and handover", 1))
story.append(para(
    "Because vehicles move, every (vehicle, server) pair has contact windows "
    "computed from positions and speeds; Equation (26a)\u2013(26d) defines the "
    "feasibility checks that a planned execution interval must be covered by "
    "windows of the serving server, including the transfer leg, the compute "
    "leg, and the return leg. Handover routes (Equations 13 and 25) allow a "
    "workflow to migrate mid-execution between two servers; migration is "
    "charged a wait plus a state-transfer cost, and the paired windows of "
    "both servers must jointly cover the two legs. The window check is "
    "applied at decision time against predicted windows and re-applied at "
    "realization time against realized windows; a mismatch rolls the "
    "execution back and counts the workflow as admitted-but-not-executed, "
    "which the metrics layer tracks separately as a replay failure."))

# ══ 3. CANDIDATE GENERATION ═══════════════════════════════════════════════
story += h1_block("3. Candidate Generation: Topologies and Scheduling", para(
    "For each arriving workflow the candidate generator enumerates execution "
    "topologies: assignments of every task to one of three route kinds "
    "(vehicle-local, MEC server, or handover across two servers) with at most "
    "two cut edges between vehicle and infrastructure. Enumeration is pruned "
    "twice. First, candidates whose contact-window coverage fails "
    "Equation (26) are dropped before any scheduling simulation. Second, the "
    "phase constraints of Equation (4) are asserted on the phase vector so "
    "that only causality-respecting assignments survive. The generator "
    "deterministically derives candidates from the workflow and the current "
    "network state, which keeps the candidate set reproducible across "
    "repetitions and identical across methods \u2014 a property the fair-harness "
    "comparison in Section 8 relies on."))
story.append(para(
    "Equation (10) defines the non-preemptive insertion scheduler. Each core "
    "(vehicle cores at f<sub>hi</sub>/f<sub>lo</sub>, server cores at "
    "f<sub>mec</sub>) keeps an ordered list of allocated intervals; inserting "
    "a task scans for the earliest slot where the interval [s, s+\u03c4) fits "
    "after the task's ready time (parents' finish plus transfer completion), "
    "and the allocator inserts at the scanned slot s<sub>0</sub> \u2014 never at the "
    "caller's requested time. This scan-then-insert discipline is the "
    "property that guarantees pool capacity is never oversubscribed; a unit "
    "test deliberately interleaves out-of-order allocations to detect any "
    "regression. Equation (11) is realized inside the same loop: a child's "
    "ready time is the maximum over parents of finish time plus the "
    "dependency transfer delay on the child's route."))
story.append(para(
    "A candidate is <b>feasible</b> if its simulated schedule completes every "
    "task, satisfies all windows, and finishes within the workflow deadline "
    "when evaluated with nominal (mean-rate) channels. The simulator evaluates "
    "each candidate on a copy of the current per-core pools so that "
    "candidates cannot contaminate each other's schedules; only after "
    "admission is the winning candidate committed to the live pools. "
    "Rollback tokens make the commit atomic: if a realized execution "
    "violates a window or a battery constraint, the allocation is reversed "
    "and the episode state is restored to its pre-decision condition."))
story += table_block(
    "Route kinds produced by the topology enumerator",
    [["Kind", "Code path", "Costs charged", "Window checks"],
     ["LOCAL", "all tasks on vehicle cores at f<sub>hi</sub>/f<sub>lo</sub>",
      "compute energy only (DVFS, Eq. 15\u201318)", "vehicle self (none)"],
     ["MEC", "transfer \u2192 server compute \u2192 return",
      "uplink + compute + downlink energies", "Eq. 26a\u2013d on (veh, srv)"],
     ["HAND", "two servers with migration",
      "adds migration wait + state transfer (Eq. 13, 25)", "paired windows of both servers"]],
    [0.12, 0.34, 0.30, 0.24],
    "Table 3.1 - The three route kinds. Every candidate is a complete "
    "per-task assignment; the kind refers to the most complex leg it uses.")

# ══ 4. MULTI-OBJECTIVE SELECTION ══════════════════════════════════════════
story += h1_block("4. Multi-Objective Selection", para(
    "Each feasible candidate i is summarized by its nominal delay T\u0302<sub>i</sub> "
    "and nominal energy E\u0302<sub>i</sub> predicted by the simulator. Following Equation "
    "(44), the set of candidates is reduced to the Pareto non-dominated "
    "front in the two-objective plane: a candidate survives if no other "
    "candidate has both smaller-or-equal delay and smaller-or-equal energy "
    "with at least one strict inequality. The implementation computes the "
    "front with an O(m<super>2</super>) sweep over the feasible set, which is ample "
    "because m rarely exceeds a few dozen after window pruning. Ties on "
    "identical (delay, energy) pairs keep the first candidate in "
    "enumeration order, preserving determinism."))
story.append(para(
    "Equation (45) then selects the operating point. Objectives are "
    "normalized by their per-arrival minima, scaled by the weight vector "
    "w = (w, 1\u2212w), and evaluated with the augmented weighted Tchebycheff: "
    "aug(i) = max<sub>k</sub> w<sub>k</sub>\u00b7n\u0304<sub>k</sub>(i) + \u03c1<sub>aug</sub> \u00b7 "
    "\u03a3<sub>k</sub> w<sub>k</sub>\u00b7n\u0304<sub>k</sub>(i), with \u03c1<sub>aug</sub> = 0.05. The augmentation "
    "term breaks the flat valleys that the pure max-form produces, and the "
    "lexicographic tie-break is frozen (lower index wins) so that the "
    "selection is a total function of the candidate list. The operating "
    "weight w is not hand-tuned: it is chosen by Algorithm 2's validation "
    "phase over the grid \u03a9 = (0.3, 0.5, 0.7), as described in Section 7. "
    "Across the full suite the selected w\u002a concentrates near 0.31\u20130.36, "
    "indicating the validation stage consistently prefers a delay-dominant "
    "operating point at these workload mixes."))
story.append(para(
    "The paper's Theorem on Pareto-filtered selection motivates the filter "
    "beyond taste: admitting candidates outside the front buys nominal "
    "objective improvements in one dimension by silently spending the other, "
    "and the conformal layer must then inflate bounds to cover the riskier "
    "tails. The no-pareto ablation in Section 9 measures this effect "
    "directly: removing the filter raises the raw admission rate at "
    "d = 90 (0.844 versus 0.829) while slipping realized coverage from "
    "0.984 to 0.982 and shifting the frozen operating weight toward delay "
    "(0.33 versus 0.37), confirming that the filter trades a small amount "
    "of throughput for a measurably tighter risk envelope."))

# ══ 5. SPLIT-CONFORMAL CALIBRATION ════════════════════════════════════════
story += h1_block("5. Split-Conformal Calibration", para(
    "The statistical core is a split-conformal wrapper around the nominal "
    "predictor. For every executed workflow the system records the context "
    "x (vehicle density, discretized), the nominal predictions "
    "(T\u0302, E\u0302), the realized outcomes (T, E), the relative deadline, and "
    "the plan's nominal bounds. Equation (46) defines the nominal pair and "
    "Equation (47) the realized replay pair; their difference motivates two "
    "nonconformity scores. Equations (48)\u2013(49) scale the raw residuals by "
    "robust MAD statistics: s\u0302 = 1.4826 \u00b7 MAD with a floor at 10% of the "
    "running mean, so that a degenerate calibration stream cannot collapse "
    "the scale to zero. The final score of Equation (50)\u2013(52) is "
    "max(\u03b4_T, \u03b4_E), the larger of the two normalized residuals \u2014 a "
    "single scalar that jointly controls both dimensions, matching the "
    "paper's joint guarantee."))
story.append(para(
    "Equation (53)\u2013(54) sets the conformal quantile. Given n calibration "
    "scores, the quantile index is k = \u2308(n+1)(1\u2212\u03b1)\u2309 with \u03b1 = 0.025; "
    "when the index exceeds n (small samples), the quantile is infinite and "
    "the controller responds with its cease guard \u2014 no admission is "
    "certified until enough records accumulate, which is Corollary 1's "
    "safety property in action. Equation (55) converts the quantile q into "
    "per-workflow upper bounds: T<super>+</super> = T\u0302 + q\u00b7s\u0302<sub>T</sub> and "
    "E<super>+</super> = E\u0302 + q\u00b7s\u0302<sub>E</sub>. Equation (56) is the admission test: the plan is "
    "certified only if T<super>+</super> \u2264 D, E<super>+</super> \u2264 remaining usable battery, the "
    "context has at least n<sub>min</sub> = 50 supporting records, and the "
    "two-timescale gate of Section 6 admits the reservation. Workflows that "
    "fail certification are rejected outright \u2014 the queueing-theoretic "
    "argument being that an uncertified admission converts a bounded risk "
    "into an unbounded one."))
story.append(para(
    "Calibration data comes from three sources in sequence. The pilot phase "
    "runs four exploratory episodes whose executed records seed the first "
    "scales and a provisional quantile. The validation phase then runs one "
    "episode per grid weight, producing a fresh calibration pool per "
    "operating point, from which w\u002a is selected by realized deadline-hit "
    "utility (with a 0.3 penalty coefficient on normalized energy). The "
    "final phase refits scales and quantile on the pooled validation records "
    "of the chosen weight \u2014 provided at least 10 records exist, otherwise "
    "the pilot fit is retained as a fallback. This fresh-final-calibration "
    "discipline matters: it removes the distribution shift between the "
    "grid-search policy and the deployed policy before any test traffic "
    "arrives. In the full suite the pilot pool averages 129\u2013421 records "
    "across densities and the validation pool averages roughly 260, both "
    "comfortably above the support floor."))
story += table_block(
    "Conformal machinery at a glance",
    [["Object", "Equation", "Role"],
     ["Nonconformity score", "Eq. 49\u201352", "max(\u03b4_T, \u03b4_E), MAD-scaled residuals"],
     ["MAD scale floor", "Eq. 48", "s\u0302 \u2265 0.1\u00b7mean; degenerate-stream guard"],
     ["Quantile index", "Eq. 53", "k = \u2308(n+1)(1\u2212\u03b1)\u2309, \u03b1 = 0.025"],
     ["Infinite-quantile guard", "Eq. 54", "k > n \u21d2 cease certifications"],
     ["Per-plan bounds", "Eq. 55", "T<super>+</super> = T\u0302+q\u00b7s\u0302<sub>T</sub>, E<super>+</super> = E\u0302+q\u00b7s\u0302<sub>E</sub>"],
     ["Admission test", "Eq. 56", "T<super>+</super> \u2264 D, E<super>+</super> \u2264 B(1\u2212\u03c1), support \u2265 50"]],
    [0.28, 0.18, 0.54],
    "Table 5.1 - The seven statistical objects that implement the certified "
    "admission test. Each object cites the paper equation it implements.")

# ══ 6. TWO-TIMESCALE PROVISIONING ═════════════════════════════════════════
story += h1_block("6. Two-Timescale Provisioning", para(
    "Certified per-workflow bounds do not by themselves prevent congestion "
    "collapse: if every admission ignores aggregate load, the server pool "
    "can saturate and realized delays will drift past certified bounds in "
    "bulk. The paper's answer is a two-timescale controller. On the slow "
    "timescale (every 8 slots \u2014 three windows per 24-slot episode), "
    "Equation (60) updates per-server capacity reservations with an "
    "exponential moving average of the demand observed in the closing "
    "window: R \u2190 clip((1\u2212\u03b7)\u00b7R + \u03b7\u00b7L_window, 0, F_win) with "
    "\u03b7 = 0.35. All quantities are expressed in the same unit \u2014 cycles "
    "per slow window (F_win = capacity \u00d7 8 s) \u2014 so the reservation, "
    "the observed load, and a candidate route's demand D_m are directly "
    "comparable. The reservation acts as a soft admission gate for the fast "
    "timescale: a route placing D_m cycles on server m is provisionable "
    "only if D_m \u2264 R_m + S_max under Equations (39)\u2013(40), the "
    "supplementary lease capped at \u03ba<sub>sup</sub> of the window capacity."))
story.append(para(
    "The gate is intentionally conservative in the direction of the "
    "guarantee. Over-reservation wastes capacity but preserves headroom; "
    "under-reservation is corrected within one slow period because the EMA "
    "tracks demand upward at rate \u03b7 per period. On both shipped "
    "workloads the gate is deliberately loose headroom rather than a "
    "throughput or service filter: the no-two-timescale ablation tracks "
    "the full method on admission (\u22122.6% to +7.1%) and on service "
    "(R_service 0.9926\u20130.9961 versus 0.9942\u20130.9968 on real data; "
    "Section 10), and the gate removes only the 1.7\u20133.0% of candidate "
    "routes that cannot fit one slow window. Its function is to absorb "
    "demand spikes through the Eq. 60 EMA reservation in regimes where "
    "offered load approaches one slow window of capacity. The controller "
    "state (reservations, leases) resets at episode boundaries, matching the "
    "per-episode energy budget semantics of Equation (20)."))
story.append(para(
    "Interaction with the conformal layer is deliberately one-directional: "
    "the conformal test certifies that a specific plan's delay and energy "
    "are bounded; the provisioning gate certifies that the pool can absorb "
    "the committed load. Both must pass for an admission to occur, and "
    "neither can override the other. This separation keeps the statistical "
    "guarantee clean (coverage is a property of the calibration stream "
    "only) while the controller handles the queueing externality that "
    "coverage alone cannot see."))

# ══ 7. ALGORITHMS AND LIFECYCLE ═══════════════════════════════════════════
story += h1_block("7. Algorithms and Lifecycle", para(
    "Algorithm 1 is the per-arrival decision procedure. On each workflow "
    "arrival it (i) enumerates candidate topologies with window pruning, "
    "(ii) simulates each candidate under nominal channels and keeps the "
    "feasible set, (iii) applies the two-timescale gate to drop plans whose "
    "reservation impact is unleaseable, (iv) reduces to the Pareto front, "
    "(v) picks the Tchebycheff winner under the frozen operating weight "
    "w\u002a, and (vi) runs the certified admission test of Equation (56). "
    "Admitted plans are committed to the live pools and executed with "
    "realized channels; the resulting record (context, predictions, "
    "realizations, deadline, bounds) streams into the calibration pool for "
    "future refits. Rejected arrivals are counted and released \u2014 no state "
    "mutation occurs."))
story.append(para(
    "Algorithm 2 is the lifecycle that surrounds Algorithm 1 in every "
    "episode run. The pilot phase (4 episodes) explores with the provisional "
    "quantile and collects the first calibration stream. The validation "
    "phase runs one episode per grid point w \u2208 \u03a9, computes the realized "
    "utility of each operating point, freezes w\u002a at the argmax, and "
    "performs the fresh final calibration on the chosen point's pooled "
    "records (with the \u226510-record fallback to the pilot fit). The test "
    "phase (6 episodes) then deploys the frozen pair (w\u002a, q) on fresh "
    "traffic; all headline metrics in Section 8 are computed on test "
    "episodes only. The lifecycle is run independently per method, density, "
    "and repetition, with derived seeds described in Section 10."))
story += table_block(
    "Lifecycle phases and their outputs",
    [["Phase", "Episodes", "Output", "Guard"],
     ["Pilot", "4", "provisional scales + quantile", "cease guard if n \u2264 k"],
     ["Validation", "3 (one per w \u2208 \u03a9)", "w\u002a by realized utility", "per-w pools kept separate"],
     ["Final calibration", "0 (refit)", "(w\u002a, q, scales) frozen", "fallback to pilot if n_val < 10"],
     ["Test", "6", "headline metrics", "frozen policy, no learning"]],
    [0.20, 0.22, 0.33, 0.25],
    "Table 7.1 - Algorithm 2 phases. Metrics reporting uses test episodes "
    "exclusively; pilot and validation traffic never leaks into results.")

# ══ 8. EXPERIMENTAL EVALUATION ════════════════════════════════════════════
story += h1_block("8. Experimental Evaluation", para(
    "The evaluation runs the complete protocol: 13 methods (SACRA-PF, 8 "
    "baselines, 4 ablations) \u00d7 5 vehicle densities (30, 60, 90, 120, 150) "
    "\u00d7 30 stochastic repetitions = 1,950 lifecycle cells. Every cell "
    "constructs its own network and samples 13 episodes (4 pilot + 3 "
    "validation + 6 test) from the shared held-out arrival pool; episode "
    "arrival streams are paired across methods so that differences in "
    "metrics reflect decision policies, not traffic luck. All results below "
    "are averaged over the 30 repetitions with 95% normal confidence "
    "intervals for rate metrics and Wilson intervals for pooled coverage. "
    "The full suite executes in about two hours on a two-core worker using "
    "the deterministic checkpointed runner described in Section 10."))
story += callout_row([
    ("1,950", "lifecycle cells (13\u00d75\u00d730)"),
    ("19,440", "test arrivals per density point (SACRA)"),
    ("45/45", "unit tests green before the suite"),
    ("\u2248 2 h", "wall time on 2 cores, checkpointed"),
])
story.append(heading("8.1 Headline results", 1))
story.append(para(
    "The admission rate R_adm \u2014 the fraction of arriving workflows "
    "admitted under the certified test \u2014 is the primary throughput axis. "
    "SACRA-PF dominates every baseline at every density, and its margin "
    "widens as congestion grows: +4.8% over the best baseline at d = 30 "
    "(0.899 versus 0.858), +16.9% at d = 60, +30.5% at d = 90, and roughly "
    "+33% at d = 120 and d = 150. The margin mechanism is structural "
    "rather than tuned: baselines either over-admit and suffer replay "
    "failures and window violations (charged against them by the harness), "
    "or under-admit because their learned value estimates cannot separate "
    "borderline candidates as sharply as an explicit feasibility-and-"
    "certification test. Dist-TD3 is the weakest throughout (0.352 at "
    "d = 150), consistent with its disclosed limited-adaptation budget in "
    "the simulator harness."))
rows_main = [
    ["30", "0.899", "0.858 (Robust-TTS)", "+4.8%"],
    ["60", "0.878", "0.751 (Robust-TTS)", "+16.9%"],
    ["90", "0.830", "0.636 (DOMDRL)", "+30.5%"],
    ["120", "0.703", "0.528 (DOMDRL)", "+33.1%"],
    ["150", "0.587", "0.443 (DOMDRL)", "+32.5%"],
]
story += table_block(
    "Admission rate versus the best baseline per density",
    rows_main,
    "Table 8.1 - R_adm of SACRA-PF against the strongest baseline at each "
    "density. The relative margin grows monotonically with congestion.")
story += figure_block(os.path.join(FIG, "fig_admission.png"),
                      "Figure 8.1 - Admission rate R_adm versus vehicle "
                      "density for all 13 methods. Solid: SACRA-PF and "
                      "baselines; dashed with cross markers: ablations. "
                      "Error bars are 95% CIs over 30 repetitions.")
story.append(heading("8.2 Service quality and misses", 1))
story.append(para(
    "R_service \u2014 the fraction of admitted workflows that complete with a "
    "realized record and a deadline hit \u2014 stays between 0.997 and 0.999 "
    "for SACRA-PF at every density, while baselines range from 0.992 to "
    "0.998. The complement is quantified by R_miss, the deadline-miss rate "
    "among admitted: 0.0007\u20130.0030 for SACRA-PF across densities, versus "
    "0.0017\u20130.0077 for baselines. Realised replay failures under fading "
    "are counted as admitted-but-failed for every method (the "
    "replay_fail column of summary.csv), so the service denominators are "
    "directly comparable. Service ratios are conditional on admission: a "
    "repetition that admits nothing contributes no observation (NaN, the "
    "same convention as coverage) rather than being scored 0.0. The mechanism is the certified admission test "
    "rejecting plans whose conformal bounds touch the deadline, plus the "
    "scan-then-insert scheduler eliminating capacity oversubscription. Mean "
    "realized delays track the nominal predictions closely (2.42 s at "
    "d = 30 rising to 4.05 s at d = 150 under SACRA-PF), and the conformal "
    "headroom statistics of Section 8.3 show the certified bounds sit a "
    "comfortable margin above realizations."))
story += figure_block(os.path.join(FIG, "fig_service.png"),
                      "Figure 8.2 - R_service among admitted. SACRA-PF holds "
                      "0.997+ at all densities; all baselines trail slightly "
                      "due to replay failures and late completions.")
story += figure_block(os.path.join(FIG, "fig_delay_energy.png"),
                      "Figure 8.3 - Mean realized delay (left) and energy "
                      "(right) versus density for SACRA-PF, four "
                      "representative baselines, and the four ablations.")
story.append(heading("8.3 Coverage of the guarantee", 1))
story.append(para(
    "The paper's central claim is finite-sample joint coverage: with "
    "probability at least 1\u2212\u03b1, a certified workflow realizes both delay "
    "\u2264 T<super>+</super> and energy \u2264 E<super>+</super>. Empirically SACRA-PF achieves pooled "
    "coverage 0.9823 / 0.9837 / 0.9801 at d = 30 / 90 / 150 \u2014 always above "
    "the 97.5% target, with pooled Wilson intervals whose lower ends remain "
    "above 0.978 at the largest sample sizes. Coverage exceeds "
    "the nominal level because the admission test additionally requires "
    "T<super>+</super> \u2264 D, truncating the riskier part of the predictive distribution; "
    "the effect is the expected conservatism of a deployed (rather than "
    "oracle) guarantee. Estimand note: the reported figure is measured over "
    "admitted, successfully replayed workflows carrying calibrated bounds "
    "\u2014 coverage conditional on admission and replay success, which is "
    "conservative relative to the theorem's marginal-over-the-stream "
    "estimand under exchangeability (admission implies T<super>+</super> \u2264 D, so every "
    "covered record is a deadline hit; zero violations across all shipped "
    "records). The mean calibrated time headroom T<super>+</super>\u2212T on "
    "executed workflows is +0.30 s at d = 90 and +0.30 s at d = 150, and "
    "the energy headroom E<super>+</super>\u2212E is +0.071 J and +0.085 J respectively \u2014 "
    "tight enough to be useful for planning, positive almost everywhere "
    "(Figure 8.4)."))
story += figure_block(os.path.join(FIG, "fig_coverage.png"),
                      "Figure 8.4 - Joint coverage among executed workflows. "
                      "SACRA-PF and three of the four ablations hold the "
                      "97.5% target (dotted line); removing the conformal "
                      "layer collapses coverage to 15\u201327%.")
story += figure_block(os.path.join(FIG, "fig_score_dist.png"),
                      "Figure 8.5 - Distribution of calibrated headroom "
                      "(bound minus realization) on executed workflows at "
                      "d = 90. The ~1% left tail beyond zero is exactly the "
                      "complement of the certified coverage.")
story.append(heading("8.4 Decision-time and calibration cost", 1))
story.append(para(
    "Per-arrival decision time averages 0.57\u20130.69 ms for SACRA-PF on the "
    "reference workload across densities (candidate enumeration, scheduling "
    "simulation, Pareto filter, and conformal test), versus 0.21\u20130.38 ms "
    "for the learned baselines timed over the same decision path (their "
    "neural forward passes are tiny two-layer MLPs on nine analytic "
    "features). On the real 36-task workload the same path costs "
    "2.5\u20133.3 ms for SACRA-PF and 0.7\u20131.0 ms for baselines \u2014 the "
    "growth tracks candidate-set size, not implementation. Full "
    "recalibration (scales plus quantile refit over a few hundred records) "
    "takes 0.07\u20130.39 s on the reference set and 0.28\u20131.81 s on real "
    "data, once per lifecycle, not per arrival; the online path never "
    "re-sorts the calibration stream. Figure 8.6 places all methods on a "
    "log scale for comparison."))
story += figure_block(os.path.join(FIG, "fig_runtime.png"),
                      "Figure 8.6 - Mean per-arrival decision time (log "
                      "scale) at d = 90. SACRA-PF's 0.62 ms buys the "
                      "certification; every baseline stays under 0.4 ms.")

# ══ 9. ABLATION STUDY ═════════════════════════════════════════════════════
story += h1_block("9. Ablation Study", para(
    "Each ablation disables exactly one component and reruns the complete "
    "lifecycle (own pilot, validation, and final calibration), so every "
    "comparison is like-for-like at identical traffic. Removing the "
    "conformal layer (ABL-no-conformal) admits on nominal predictions "
    "alone: the raw admission rate rises slightly (0.840 versus 0.829 at "
    "d = 90, +1.3%) but joint coverage collapses to 0.179 \u2014 an 82% "
    "guarantee failure rate that would be unacceptable in deployment, and "
    "the clearest demonstration that nominal feasibility is not statistical "
    "safety. On the reference workload the certified bound is nearly free "
    "in throughput because the synthetic residuals are light-tailed; on "
    "real data the same ablation recovers +12% to +36% admission "
    "(Section 10). Removing Pareto filtering (ABL-no-pareto) admits "
    "dominated candidates: R_adm increases to 0.844 at d = 90 while "
    "coverage slips to 0.982 and the frozen operating weight drifts toward "
    "delay (0.33 versus 0.37), confirming Section 4's risk-envelope "
    "argument."))
story.append(para(
    "The remaining two ablations isolate the physical-layer components. "
    "Without handover routes (ABL-no-handover), single-server alternatives "
    "must absorb every offload; the admission rate dips to 0.823 at "
    "d = 90 and coverage holds (0.987), showing the handover path adds "
    "flexibility precisely when the nearest server is window-constrained. "
    "Without the two-timescale gate (ABL-no-two-timescale), reservations "
    "vanish: on the reference workload the gate is non-binding by physics "
    "(7-task DAGs never exceed 26% of one 3-core slow window), so the "
    "ablation tracks the full method (0.830 versus 0.829, coverage 0.984). "
    "The same holds on the real workload: service stays at parity (R_service "
    "0.9926\u20130.9961 versus 0.9942\u20130.9968; Section 10), so the gate "
    "is protective headroom that does not bind on either shipped workload. "
    "Together the four ablations attribute the "
    "system's behaviour to its parts: conformal calibration buys the "
    "guarantee, Pareto filtering buys tail quality, handover routes buy "
    "coverage of the feasible space, and two-timescale provisioning "
    "supplies overload headroom for regimes these suites do not reach."))
rows_abl = [
    ["SACRA-PF (full)", "0.829", "0.9984", "0.9837", "0.0015", "0.62"],
    ["w/o conformal", "0.840", "0.9966", "0.1785", "0.0033", "0.61"],
    ["w/o Pareto", "0.844", "0.9986", "0.9819", "0.0013", "0.59"],
    ["w/o handover", "0.823", "0.9989", "0.9873", "0.0010", "0.28"],
    ["w/o two-timescale", "0.830", "0.9983", "0.9844", "0.0016", "0.62"],
]
story += table_block(
    "Ablation results at density 90",
    rows_abl,
    "Table 9.1 - Ablations at d = 90 (30 repetitions). Columns: R_adm, "
    "R_service, pooled joint coverage, R_miss among admitted, and mean "
    "decision time in ms. Every ablation reruns its own lifecycle.")
story += figure_block(os.path.join(FIG, "fig_ablation.png"),
                      "Figure 9.1 - Ablation study at d = 90 across three "
                      "headline metrics. The w/o-conformal coverage bar is "
                      "the failure mode the certification layer exists to "
                      "prevent.")

# ══ 10. REAL-WORLD DATASET EVALUATION ═══════════════════════════
story += h1_block("10. Real-World Dataset Evaluation", para(
    "The entire pipeline was additionally exercised on a REAL public "
    "dataset built from two citable sources: workload = WfCommons "
    "WfInstances v1.5 (CC-BY-4.0; 2,000 DAG records of real measured "
    "production workflow executions, 36.5 tasks per DAG on average, real "
    "file sizes, real DAG topologies) and mobility = Porto Taxi GPS "
    "trajectories (UCI id 339; 3,750 rows of real 15 s-ping trajectories "
    "converted to 1 s slot speeds). Both load through the same schema "
    "V1\u2013V11 validator with zero code changes \u2014 the contract the "
    "client's proprietary dataset will use. The identical 1,950-cell "
    "protocol (13 methods \u00d7 5 densities \u00d7 30 repetitions, paired "
    "streams) was re-run on this dataset; results ship in results_real/ "
    "with per-repetition checkpoints and the raw record layer."))
story.append(heading("10.1 The guarantee holds on real workloads", 1))
story.append(para(
    "SACRA-PF pooled joint coverage on real data is 0.9801 / 0.9804 / "
    "0.9839 / 0.9854 / 0.9831 at d = 30 / 60 / 90 / 120 / 150 \u2014 at or "
    "above the 97.5% target at every density \u2014 while the no-conformal "
    "ablation collapses to 0.220\u20130.314. The guarantee therefore survives "
    "the transition from light-tailed synthetic residuals to the "
    "heavy-tailed residuals of real 36-task DAGs (conformal quantile "
    "q \u2248 33\u201356 normalised units). Admission on real data is 0.287 / "
    "0.249 / 0.205 / 0.221 / 0.217 versus the best nominal baseline "
    "(MORL-TBER) at 0.336 / 0.249 / 0.230 / 0.217 / 0.201: from d = 60 "
    "upward SACRA-PF matches or beats the strongest baseline while "
    "additionally certifying coverage; at d = 30 the certificate costs "
    "about 15% admission against unbounded nominal admissions."))
story.append(heading("10.2 Where the price of the guarantee sits", 1))
story.append(para(
    "An instrumented probe (results_real/reattribution.json) decomposes "
    "every rejection on real data. With the gate in dimensionally coherent "
    "units (cycles per slow window), the Eq. 39\u201340 gate removes only "
    "1.7\u20133.0% of candidate routes, while the certified admission ladder "
    "accounts for 67\u201383% of test arrivals. Consistently, removing the "
    "conformal test raises real-data admission by +12.0% to +36.1% "
    "relative (and collapses coverage), whereas removing the gate moves "
    "admission by only \u22122.6% to +7.1% with service at parity "
    "(R_service 0.9926\u20130.9961 for the ablation versus "
    "0.9942\u20130.9968 for the full method). The gate is therefore "
    "protective headroom \u2014 non-binding on both shipped workloads "
    "\u2014 and the certified ladder alone is the throughput filter. One "
    "metric convention is disclosed here: service ratios are conditional "
    "on admission, so zero-admission repetitions (2 of 30 SACRA-PF reps "
    "at d = 90, 7 cells across the ablation family) contribute no service "
    "observation (NaN) instead of being scored 0.0 \u2014 the conflation "
    "that had produced a spurious service dip at d = 90 in the first "
    "post-fix aggregation."))
story.append(heading("10.3 Lifecycle behaviour on real data", 1))
story.append(para(
    "The Algorithm-2 lifecycle adapts to the harder regime exactly as "
    "designed: the pilot extends to meet the Eq. 56 context support "
    "(56\u2013172 pilot records from d = 30 to 150), and the fresh final "
    "calibration engages wherever the Eq. 53 order statistic exists on the "
    "validation pool \u2014 14 of 15 probed lifecycles; at d = 30 the mean "
    "validation pool holds 32 records (< 39) so the disclosed pilot "
    "fallback quantile is used, auditable per cell through the n_val "
    "column of summary.csv. Replay failures under fading are counted for "
    "every method (7\u201330 per SACRA-PF cell); decision costs stay at "
    "2.5\u20133.3 ms per arrival against 0.7\u20131.0 ms for the baselines timed "
    "over the same decision path. All quantitative claims in this section "
    "reconcile against the shipped raw records."))

# ══ 10. REPRODUCIBILITY ═══════════════════════════════════════════════════
story += h1_block("11. Reproducibility", para(
    "Every stochastic choice in the suite flows from a single global seed, "
    "GLOBAL_SEED = 20260927, through a deterministic two-part derivation. "
    "The STREAM seed is (global seed + 1000\u00b7density + 100000\u00b7rep) "
    "mod 2<super>3</super><super>1</super> and drives the episode sampler and the network "
    "instance, so every method at a (density, rep) cell receives the "
    "IDENTICAL arrival streams and contact geometry \u2014 the paired design "
    "is enforced by construction and verified by a dedicated test. The "
    "METHOD seed offsets the stream seed by crc32(method) mod 977 and "
    "drives only the method's own policy, learner, and realised-replay "
    "generator. Parallel execution is bit-identical to serial execution, "
    "and the checkpointed runner can resume an interrupted suite without "
    "perturbing any completed cell; checkpoint keys are parsed with "
    "ast.literal_eval (never eval) so a tampered checkpoint cannot execute "
    "code. The reference dataset generator is likewise seeded per record, "
    "so regenerating data/reference reproduces the identical 2,000-DAG "
    "pool."))
story.append(para(
    "The comparison protocol is paired and disclosed. All methods see the "
    "same arrival streams per (density, rep); all methods use the same "
    "candidate enumeration, the same insertion scheduler, the same window "
    "checks, and the same replay evaluator. Baseline adaptations use "
    "queue-naive analytic features (nine dimensions) and disclosed learner "
    "budgets rather than hidden tuning; they are protocol-level "
    "re-implementations at the same decision interface, not faithful "
    "reproductions of the published algorithms' full machinery, and "
    "comparisons should be read with that disclosure attached. The metrics "
    "layer computes per-cell values on test episodes only, counts "
    "realised replay failures as admitted-but-failed for every method, "
    "and aggregates with means and 95% CIs across repetitions, with pooled "
    "Wilson intervals for coverage. Raw SACRA-PF record dumps (context, "
    "realizations, deadline, bounds \u2014 eight columns) are exported per "
    "density so that every figure in this document can be regenerated "
    "independently from the shipped artifacts."))
story.append(code_block(
    "# regenerate the full suite\n"
    "python scripts/run_experiments.py                 # 13x5x30, resume-safe\n"
    "\n"
    "# regenerate figures from results/\n"
    "python scripts/make_figures.py\n"
    "\n"
    "# run the unit suite (45 tests)\n"
    "python -m pytest tests/ -q"))
story.append(para(
    "Software provenance: Python 3.12, NumPy 2.1.3 (the entire simulation "
    "stack is pure NumPy \u2014 no pandas, no SciPy), ReportLab 4.4.9 for "
    "this document, and matplotlib 3.9.2 for figures. No random state is "
    "drawn outside the documented chains; hashing uses zlib.crc32 because "
    "Python's built-in hash of strings is process-randomized. The suite's "
    "determinism is enforced by a dedicated test that runs one cell twice "
    "and asserts identical metric dictionaries."))

doc = build_doc(
    OUT,
    "SACRA-PF Technical Documentation",
    "Statistics-guaranteed admission-controlled resource allocation for "
    "vehicular edge computing: system model, algorithms, and full "
    "experimental evaluation",
    "SACRA-PF Research Implementation",
    story)
print("wrote", OUT)

