"""
optimizer.py
============
Critical-Path and Risk-Bounded Decomposition (CP-RBD).

Two-level decomposition:
    1. Continuous layer  - water-filling allocation of CPU, bandwidth, power
       for a fixed placement x (delegated to resource_manager).
    2. Discrete layer     - critical-path subtasks are re-assigned to candidate
       execution nodes (local or reachable MEC) one at a time; a move is
       accepted if it improves the weighted objective while respecting the
       reliability bound and capacity constraints.

Multi-objective handling: epsilon-constraint.  We sweep (eta_E, eta_B) over a
grid; for each pair we minimize J_D = sum of makespans subject to J_E <= eta_E
and J_B <= eta_B.  Non-dominated solutions form the Pareto front.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from config import SimConfig
from dag_generator import generate_dag
from resource_manager import (
    allocate_resources_continuously,
    check_capacity,
    check_connectivity,
    compute_makespan,
    critical_path,
    estimate_reliability,
    fleet_load_imbalance,
)
from task import DAG, MECServer, Solution, Vehicle


# ---------------------------------------------------------------------------
# Objective weights (for scalarized inner score during discrete moves)
# Calibrated so that no single objective dominates the per-DAG score during
# local search.  Fleet-level J_B is still reported at full magnitude.
# ---------------------------------------------------------------------------
W_DELAY     = 2.0     # primary: minimize makespan
W_ENERGY    = 0.05    # secondary: weight energy modestly
W_LOAD      = 0.1     # tertiary: gentle nudge against overloaded MECs
W_RISK      = 5.0     # quaternary: strong penalty for deadline violations


def _scalar_objective(solutions: List[Solution],
                      mec_servers: List[MECServer],
                      eta_E: float,
                      eta_B: float) -> Tuple[float, float, float, float, float]:
    """Return (scalar, J_D, J_E, J_B, J_R).

    The reported J_R is the pure Monte-Carlo violation probability (Eq. 21),
    so it matches the values written to CSVs and shown in figures.  The scalar
    used for ranking during local search is driven by the smoother
    ``safety_slack`` (Eq. 29) -- see ``_score_dag`` -- which carries signal
    even when the MC probability is saturated at 0 or 1.
    """
    J_D = sum(s.makespan_mean for s in solutions)
    J_E = sum(s.energy for s in solutions)
    J_B = fleet_load_imbalance(solutions, mec_servers)
    J_R = sum(s.deadline_violation for s in solutions)
    # Scalar uses the smooth chance-constraint slack (Eq. 29) for the risk term.
    R_smooth = sum(s.safety_slack for s in solutions)
    # Penalize constraint violations
    penalty = max(0.0, J_E - eta_E) * 1e3 + max(0.0, J_B - eta_B) * 1e3
    scalar = W_DELAY * J_D + W_ENERGY * J_E + W_LOAD * J_B + W_RISK * R_smooth + penalty
    return scalar, J_D, J_E, J_B, J_R


# ---------------------------------------------------------------------------
# Single-DAG placement refinement
# ---------------------------------------------------------------------------
def refine_placement_single_dag(sol: Solution,
                                dag: DAG,
                                vehicle: Vehicle,
                                mec_servers: List[MECServer],
                                H_v: np.ndarray,
                                A_v: np.ndarray,
                                H_samples: np.ndarray,
                                noise_mw: float,
                                cfg: SimConfig,
                                eta_E: float,
                                eta_B: float,
                                fleet_state: Dict) -> Solution:
    """Refine placement for a single DAG using CP-RBD.

    fleet_state: dict carrying J_E, J_B, etc. *excluding* this DAG, so the
    inner-loop scoring can compute the fleet-level objective after a move.
    """
    # Initial continuous allocation + metrics
    allocate_resources_continuously(sol, dag, vehicle, mec_servers,
                                    H_v, noise_mw, cfg)
    makespan = compute_makespan(sol, dag)
    mu, var, vio = estimate_reliability(sol, dag, vehicle, mec_servers,
                                        H_samples, noise_mw, cfg)
    sol.makespan_mean = mu
    sol.makespan_var = var
    sol.deadline_violation = vio

    best_sol = _clone_solution(sol)
    best_score = _score_dag(best_sol, dag, vehicle, mec_servers,
                            fleet_state, eta_E, eta_B, cfg)

    # ---- Phase 0: Global move - try placing the ENTIRE DAG on each candidate ----
    # This escapes the all-local / all-offload local minima.
    # Use deterministic makespan for trials (fast path); MC reliability only on accept.
    cands_global = [0] + [s + 1 for s in range(len(mec_servers)) if A_v[s] == 1]
    for cand in cands_global:
        if cand == int(best_sol.x[0]):
            continue
        trial = _clone_solution(best_sol)
        trial.x[:] = cand
        try:
            allocate_resources_continuously(trial, dag, vehicle, mec_servers,
                                            H_v, noise_mw, cfg)
        except Exception:
            continue
        if not check_capacity(trial, dag, mec_servers):
            continue
        mk = compute_makespan(trial, dag)
        # Fast scoring using deterministic makespan + normalized deadline slack.
        # The chance-constraint slack (Eq. 29) lower-bounds the MC estimate; using
        # it here lets the search drive toward the chance constraint even before
        # the (expensive) Monte-Carlo confirm.  deadline_violation stays 0/1.
        trial.makespan_mean = mk
        trial.safety_slack = max(0.0, (mk - dag.T_max) / max(dag.T_max, 1e-9))
        trial.deadline_violation = 1.0 if mk > dag.T_max else 0.0
        score = _score_dag(trial, dag, vehicle, mec_servers,
                           fleet_state, eta_E, eta_B, cfg)
        if score < best_score - 1e-9:
            # Confirm with MC reliability
            mu_t, var_t, vio_t = estimate_reliability(
                trial, dag, vehicle, mec_servers, H_samples, noise_mw, cfg)
            trial.makespan_mean = mu_t
            trial.makespan_var = var_t
            trial.deadline_violation = vio_t
            score = _score_dag(trial, dag, vehicle, mec_servers,
                               fleet_state, eta_E, eta_B, cfg)
            if score < best_score - 1e-9:
                best_sol = trial
                best_score = score

    # ---- Phase 1: Critical-path single-subtask moves ----
    no_improve = 0
    for it in range(cfg.max_iterations):
        cp = critical_path(best_sol, dag)
        improved = False
        for i in cp:
            current_s = int(best_sol.x[i])
            # Candidate nodes: local (0) + every reachable MEC
            cands = [0] + [s + 1 for s in range(len(mec_servers)) if A_v[s] == 1]
            for cand in cands:
                if cand == current_s:
                    continue
                trial = _clone_solution(best_sol)
                trial.x[i] = cand
                # Re-allocate resources
                try:
                    allocate_resources_continuously(trial, dag, vehicle,
                                                    mec_servers, H_v, noise_mw, cfg)
                except Exception:
                    continue
                if not check_capacity(trial, dag, mec_servers):
                    continue
                mk = compute_makespan(trial, dag)
                # Fast scoring + normalized chance-constraint slack (Eq. 29)
                trial.makespan_mean = mk
                trial.safety_slack = max(0.0, (mk - dag.T_max) / max(dag.T_max, 1e-9))
                trial.deadline_violation = 1.0 if mk > dag.T_max else 0.0
                score = _score_dag(trial, dag, vehicle, mec_servers,
                                   fleet_state, eta_E, eta_B, cfg)
                if score < best_score - 1e-9:
                    # Confirm with MC reliability
                    mu_t, var_t, vio_t = estimate_reliability(
                        trial, dag, vehicle, mec_servers, H_samples, noise_mw, cfg)
                    trial.makespan_mean = mu_t
                    trial.makespan_var = var_t
                    trial.deadline_violation = vio_t
                    score = _score_dag(trial, dag, vehicle, mec_servers,
                                       fleet_state, eta_E, eta_B, cfg)
                    if score < best_score - 1e-9:
                        best_sol = trial
                        best_score = score
                        improved = True
        if improved:
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.no_improve_patience:
                break
    return best_sol


def _score_dag(sol: Solution,
               dag: DAG,
               vehicle: Vehicle,
               mec_servers: List[MECServer],
               fleet_state: Dict,
               eta_E: float,
               eta_B: float,
               cfg: SimConfig) -> float:
    """Scalar score for a single-DAG solution given fleet context."""
    # Fleet-level aggregates including this DAG
    J_E = fleet_state["J_E_others"] + sol.energy
    # Load imbalance: need to recompute with this DAG's contribution.
    # Approximation: add this DAG's per-server load to fleet_state's load vector.
    load = fleet_state["load_others"].copy()
    cap = np.array([s.F_max for s in mec_servers])
    for i in range(dag.N):
        s_idx = int(sol.x[i])
        if s_idx > 0:
            load[s_idx - 1] += sol.f[i]
    util = load / np.maximum(cap, 1e-9)   # unclipped (matches fleet_load_imbalance)
    J_B = float(np.sum((util - util.mean()) ** 2))
    J_D = fleet_state["J_D_others"] + sol.makespan_mean
    # Internal ranking uses the smooth chance-constraint slack (Eq. 29), not the
    # reported 0/1 MC probability.  J_R_others carries the per-DAG slacks of the
    # other vehicles; sol.safety_slack carries this DAG's slack.
    J_R = fleet_state["J_R_others"] + sol.safety_slack
    penalty = max(0.0, J_E - eta_E) * 1e3 + max(0.0, J_B - eta_B) * 1e3
    return (W_DELAY * J_D + W_ENERGY * J_E
            + W_LOAD * J_B + W_RISK * J_R + penalty)


def _clone_solution(sol: Solution) -> Solution:
    import copy
    new = Solution(
        dag=sol.dag,
        x=sol.x.copy(),
        f=sol.f.copy(),
        P=sol.P.copy(),
        B=sol.B.copy(),
        service_times=sol.service_times.copy(),
        start_times=sol.start_times.copy(),
        finish_times=sol.finish_times.copy(),
        makespan_mean=sol.makespan_mean,
        makespan_var=sol.makespan_var,
        energy=sol.energy,
        deadline_violation=sol.deadline_violation,
        safety_slack=sol.safety_slack,
    )
    return new


# ---------------------------------------------------------------------------
# Fleet-level CP-RBD driver
# ---------------------------------------------------------------------------
def cp_rbd_optimize(dags: List[DAG],
                    vehicles: List[Vehicle],
                    mec_servers: List[MECServer],
                    H: np.ndarray,                 # (V, R) current channel
                    A: np.ndarray,                 # (V, R) connectivity
                    H_samples: np.ndarray,         # (S, V, R) for reliability
                    cfg: SimConfig,
                    eta_E: float = np.inf,
                    eta_B: float = np.inf,
                    initial_solutions: Optional[List[Solution]] = None
                    ) -> List[Solution]:
    """Run CP-RBD on the fleet for one time slot.

    Order vehicles by DAG deadline tightness; refine each DAG sequentially,
    threading fleet state (J_E_others, J_D_others, load_others, J_R_others)
    through the calls so later vehicles see the impact of earlier placements.
    """
    V = len(dags)
    solutions: List[Solution] = []
    if initial_solutions is None:
        # Default: all-local
        for v in range(V):
            sol = Solution(dag=dags[v], x=np.zeros(dags[v].N, dtype=int),
                           f=np.zeros(dags[v].N), P=np.zeros(dags[v].N),
                           B=np.zeros(dags[v].N),
                           service_times=np.zeros(dags[v].N),
                           start_times=np.zeros(dags[v].N),
                           finish_times=np.zeros(dags[v].N))
            solutions.append(sol)
    else:
        for s in initial_solutions:
            solutions.append(_clone_solution(s))

    noise_mw = cfg.noise_mw
    # Initial continuous allocation for all (to seed fleet state)
    for v in range(V):
        allocate_resources_continuously(solutions[v], dags[v], vehicles[v],
                                        mec_servers, H[v], noise_mw, cfg)
        mk = compute_makespan(solutions[v], dags[v])
        mu, var, vio = estimate_reliability(solutions[v], dags[v],
                                            vehicles[v], mec_servers,
                                            H_samples[:, v, :], noise_mw, cfg)
        solutions[v].makespan_mean = mu
        solutions[v].makespan_var = var
        solutions[v].deadline_violation = vio

    # Order by deadline tightness (tighter first)
    order = sorted(range(V), key=lambda v: dags[v].T_max)

    for v in order:
        # Fleet state *excluding* this DAG
        others = [solutions[u] for u in range(V) if u != v]
        J_E_others = sum(s.energy for s in others)
        J_D_others = sum(s.makespan_mean for s in others)
        J_R_others = sum(s.safety_slack for s in others)
        # Load vector excluding this DAG
        load = np.zeros(len(mec_servers))
        for s in others:
            for i in range(s.dag.N):
                s_idx = int(s.x[i])
                if s_idx > 0:
                    load[s_idx - 1] += s.f[i]
        fleet_state = {
            "J_E_others": J_E_others,
            "J_D_others": J_D_others,
            "J_R_others": J_R_others,
            "load_others": load,
        }
        new_sol = refine_placement_single_dag(
            solutions[v], dags[v], vehicles[v], mec_servers,
            H[v], A[v], H_samples[:, v, :], noise_mw, cfg, eta_E, eta_B,
            fleet_state)
        solutions[v] = new_sol
    return solutions


# ---------------------------------------------------------------------------
# Eq. (30): Pareto front via epsilon-constraint sweep
#   minimize J_D  subject to  J_E ≤ η_E,  J_B ≤ η_B
# ---------------------------------------------------------------------------
def cp_rbd_pareto(dags: List[DAG],
                  vehicles: List[Vehicle],
                  mec_servers: List[MECServer],
                  H: np.ndarray,
                  A: np.ndarray,
                  H_samples: np.ndarray,
                  cfg: SimConfig) -> List[Tuple[float, float, float, float]]:
    """Sweep (eta_E, eta_B) grid and return non-dominated (J_E, J_D, J_B, J_R)."""
    # First, get an unconstrained solution to estimate magnitudes
    base = cp_rbd_optimize(dags, vehicles, mec_servers, H, A, H_samples, cfg)
    base_JE = sum(s.energy for s in base)
    base_JB = fleet_load_imbalance(base, mec_servers)

    e_lo, e_hi, e_n = cfg.pareto_grid_E
    b_lo, b_hi, b_n = cfg.pareto_grid_B
    eta_Es = np.linspace(e_lo * base_JE, e_hi * base_JE, e_n)
    eta_Bs = np.linspace(b_lo * base_JB, e_hi * base_JB if False else b_hi * base_JB, b_n)

    points: List[Tuple[float, float, float, float]] = []
    for eta_E in eta_Es:
        for eta_B in eta_Bs:
            sols = cp_rbd_optimize(dags, vehicles, mec_servers, H, A, H_samples,
                                   cfg, eta_E=float(eta_E),
                                   eta_B=float(eta_B),
                                   initial_solutions=base)
            J_D = sum(s.makespan_mean for s in sols)
            J_E = sum(s.energy for s in sols)
            J_B = fleet_load_imbalance(sols, mec_servers)
            J_R = sum(s.deadline_violation for s in sols)
            points.append((J_E, J_D, J_B, J_R))

    # Non-dominated sort
    pts = np.array(points)
    mask = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        if not mask[i]:
            continue
        for j in range(len(pts)):
            if i == j or not mask[j]:
                continue
            # j dominates i if j <= i in all and < in at least one
            if np.all(pts[j] <= pts[i] + 1e-12) and np.any(pts[j] < pts[i] - 1e-12):
                mask[i] = False
                break
    pareto = pts[mask]
    return [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in pareto]


# ---------------------------------------------------------------------------
# Convergence trace (for the convergence-curve figure)
# ---------------------------------------------------------------------------
def cp_rbd_with_trace(dags: List[DAG],
                      vehicles: List[Vehicle],
                      mec_servers: List[MECServer],
                      H: np.ndarray,
                      A: np.ndarray,
                      H_samples: np.ndarray,
                      cfg: SimConfig) -> Tuple[List[Solution], List[float]]:
    """Run CP-RBD and record scalar objective after each iteration.

    We track the fleet-level scalar after each vehicle is refined (one
    iteration = one vehicle's refinement). Returns solutions and a list of
    scalar values.
    """
    V = len(dags)
    solutions: List[Solution] = []
    for v in range(V):
        sol = Solution(dag=dags[v], x=np.zeros(dags[v].N, dtype=int),
                       f=np.zeros(dags[v].N), P=np.zeros(dags[v].N),
                       B=np.zeros(dags[v].N),
                       service_times=np.zeros(dags[v].N),
                       start_times=np.zeros(dags[v].N),
                       finish_times=np.zeros(dags[v].N))
        solutions.append(sol)

    noise_mw = cfg.noise_mw
    for v in range(V):
        allocate_resources_continuously(solutions[v], dags[v], vehicles[v],
                                        mec_servers, H[v], noise_mw, cfg)
        mk = compute_makespan(solutions[v], dags[v])
        mu, var, vio = estimate_reliability(solutions[v], dags[v],
                                            vehicles[v], mec_servers,
                                            H_samples[:, v, :], noise_mw, cfg)
        solutions[v].makespan_mean = mu
        solutions[v].makespan_var = var
        solutions[v].deadline_violation = vio

    order = sorted(range(V), key=lambda v: dags[v].T_max)
    trace: List[float] = []
    # Initial scalar
    _, J_D0, J_E0, J_B0, J_R0 = _scalar_objective(solutions, mec_servers,
                                                   np.inf, np.inf)
    trace.append(W_DELAY * J_D0 + W_ENERGY * J_E0 + W_LOAD * J_B0 + W_RISK * J_R0)
    for v in order:
        others = [solutions[u] for u in range(V) if u != v]
        J_E_others = sum(s.energy for s in others)
        J_D_others = sum(s.makespan_mean for s in others)
        J_R_others = sum(s.safety_slack for s in others)
        load = np.zeros(len(mec_servers))
        for s in others:
            for i in range(s.dag.N):
                s_idx = int(s.x[i])
                if s_idx > 0:
                    load[s_idx - 1] += s.f[i]
        fleet_state = {"J_E_others": J_E_others, "J_D_others": J_D_others,
                       "J_R_others": J_R_others, "load_others": load}
        new_sol = refine_placement_single_dag(
            solutions[v], dags[v], vehicles[v], mec_servers,
            H[v], A[v], H_samples[:, v, :], noise_mw, cfg,
            np.inf, np.inf, fleet_state)
        solutions[v] = new_sol
        _, J_D, J_E, J_B, J_R = _scalar_objective(solutions, mec_servers,
                                                   np.inf, np.inf)
        trace.append(W_DELAY * J_D + W_ENERGY * J_E + W_LOAD * J_B + W_RISK * J_R)
    return solutions, trace
