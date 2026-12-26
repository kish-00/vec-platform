"""
simulation.py
=============
Top-level simulation driver.

Runs a configurable set of scenarios:

    * Vehicle-count sweep  - V in {20, 40, 60, 80, 100}, default R=10, N=10.
    * RSU-count sweep      - R in {5, 10, 15, 20}, default V=40, N=10.
    * DAG-size sweep       - N in {5, 10, 15, 20}, default V=40, R=10.
    * Data-size sweep      - D_max in {0.5, 2, 3.5, 5} Mbits.
    * Convergence trace    - single mid-scale scenario, returns iteration trace.
    * Pareto front         - single mid-scale scenario, (eta_E, eta_B) sweep.

For each scenario and each algorithm we average over ``n_runs`` independent
runs, each consisting of ``T_slots`` time slots.  Metrics (energy, delay,
load imbalance, reliability) are collected per slot, then averaged across
slots and runs.  Results are written to a flat CSV in
``results/raw/<scenario>_<algorithm>.csv`` and also returned as a list of
dicts for the plotting module to consume.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from baselines import (
    BASELINE_FUNCS,
    reset_dqn_agent,
    reset_td3_agent,
)
from config import SimConfig
from dag_generator import generate_dag
from environment import Environment
from optimizer import (
    cp_rbd_optimize,
    cp_rbd_pareto,
    cp_rbd_with_trace,
)
from resource_manager import (
    fleet_load_imbalance,
    compute_interference_matrix,
    compute_service_times,
    compute_makespan,
    estimate_reliability,
)


# ---------------------------------------------------------------------------
# One time slot, one algorithm
# ---------------------------------------------------------------------------
def run_one_slot(algo: str, env: Environment, dags, cfg: SimConfig,
                 rng: np.random.Generator
                 ) -> Tuple[List, float, float, float, float]:
    """Run one algorithm for one slot. Return (solutions, J_E, J_D, J_B, J_R)."""
    H = env.channel_gains()
    A = env.connectivity_matrix()
    H_samples = env.sample_channel_gains(cfg.n_channel_samples)   # (S, V, R)
    if algo == "CP-RBD":
        sols = cp_rbd_optimize(dags, env.vehicles, env.mec_servers,
                               H, A, H_samples, cfg)
    elif algo == "Random":
        sols = BASELINE_FUNCS[algo](dags, env.vehicles, env.mec_servers,
                                    H, A, H_samples, cfg, rng=rng)
    else:
        sols = BASELINE_FUNCS[algo](dags, env.vehicles, env.mec_servers,
                                    H, A, H_samples, cfg)

    # ---- Fleet-level interference recompute (Eq. 4) ------------------------
    # When cfg.interference_model == 'full', the per-vehicle placement done
    # above assumed OFDMA (I=0). We now recompute service times, makespan and
    # reliability for every vehicle using the actual co-channel interference
    # I_{v,s} = sum_{u!=v} P_{u,s} * h_{u,s}, so the reported J_E/J_D/J_R
    # reflect the true SINR. Under 'ofdma' (default) I is all-zero and this
    # block is a no-op, leaving existing results unchanged.
    if cfg.interference_model == 'full':
        I_mat = compute_interference_matrix(sols, env.vehicles, env.mec_servers,
                                            H, cfg)              # (V, R)
        noise_mw = cfg.noise_mw
        for v_idx, (sol, dag, veh) in enumerate(zip(sols, dags, env.vehicles)):
            I_v = I_mat[v_idx]
            # Recompute energy + service times with interference, then makespan
            sol.energy = 0.0
            compute_service_times(sol, dag, veh, env.mec_servers,
                                  H[v_idx], noise_mw,
                                  cfg.kappa_vehicle, cfg.kappa_mec, I_v=I_v)
            mk = compute_makespan(sol, dag)
            sol.makespan_mean = mk
            # Recompute reliability with the interference-aware rate samples
            estimate_reliability(sol, dag, veh, env.mec_servers,
                                 H_samples[:, v_idx, :], noise_mw, cfg, I_v=I_v)

    J_E = sum(s.energy for s in sols)
    J_D = sum(s.makespan_mean for s in sols)
    J_B = fleet_load_imbalance(sols, env.mec_servers)
    J_R = sum(s.deadline_violation for s in sols)
    return sols, J_E, J_D, J_B, J_R


# ---------------------------------------------------------------------------
# Worker for parallel execution (one algorithm, one scenario, all runs/slots)
# ---------------------------------------------------------------------------
def _run_algo_scenario_worker(args) -> pd.DataFrame:
    """Worker: run one algorithm on one scenario. Picklable for multiprocessing."""
    cfg_dict, algo, scenario_name, n_runs, n_slots = args
    cfg = SimConfig(**cfg_dict)
    rows: List[Dict] = []
    for run_id in range(n_runs):
        cfg_run = SimConfig(**{**cfg.to_dict(),
                                "seed": cfg.seed + run_id * 101})
        env = Environment(cfg_run)
        if algo == "DQN":
            reset_dqn_agent(cfg_run.R, seed=cfg_run.seed)
        elif algo == "TD3":
            reset_td3_agent(cfg_run.R, seed=cfg_run.seed)
        rng = cfg_run.rng(offset=run_id)
        for slot in range(n_slots):
            dags = [generate_dag(cfg_run, vid=v, dag_id=slot, rng=rng)
                    for v in range(cfg_run.V)]
            sols, J_E, J_D, J_B, J_R = run_one_slot(
                algo, env, dags, cfg_run, rng)
            rows.append({
                "scenario": scenario_name,
                "algorithm": algo,
                "V": cfg_run.V,
                "R": cfg_run.R,
                "N": cfg_run.N_subtasks,
                "D_max": cfg_run.D_max_Mbits,
                "run_id": run_id,
                "slot": slot,
                "J_E": J_E,
                "J_D": J_D,
                "J_B": J_B,
                "J_R": J_R,
            })
            env.step()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# One scenario (one set of cfg parameters, n_runs independent runs)
# ---------------------------------------------------------------------------
def run_scenario(cfg: SimConfig,
                 algo: str,
                 scenario_name: str,
                 n_runs: Optional[int] = None,
                 n_slots: Optional[int] = None,
                 verbose: bool = True) -> pd.DataFrame:
    """Run a single algorithm on a single scenario; return per-slot DataFrame."""
    n_runs = n_runs or cfg.n_runs
    n_slots = n_slots or cfg.T_slots
    rows: List[Dict] = []
    t_start = time.time()
    for run_id in range(n_runs):
        # Fresh environment and RNG per run
        cfg_run = SimConfig(**{**cfg.to_dict(),
                                "seed": cfg.seed + run_id * 101})
        env = Environment(cfg_run)
        # Reset DQN / TD3 agent at start of each scenario per run
        if algo == "DQN":
            reset_dqn_agent(cfg_run.R, seed=cfg_run.seed)
        elif algo == "TD3":
            reset_td3_agent(cfg_run.R, seed=cfg_run.seed)
        rng = cfg_run.rng(offset=run_id)
        for slot in range(n_slots):
            dags = [generate_dag(cfg_run, vid=v, dag_id=slot, rng=rng)
                    for v in range(cfg_run.V)]
            sols, J_E, J_D, J_B, J_R = run_one_slot(
                algo, env, dags, cfg_run, rng)
            rows.append({
                "scenario": scenario_name,
                "algorithm": algo,
                "V": cfg_run.V,
                "R": cfg_run.R,
                "N": cfg_run.N_subtasks,
                "D_max": cfg_run.D_max_Mbits,
                "run_id": run_id,
                "slot": slot,
                "J_E": J_E,
                "J_D": J_D,
                "J_B": J_B,
                "J_R": J_R,
            })
            env.step()
        if verbose:
            print(f"  [{algo}/{scenario_name}] run {run_id+1}/{n_runs} done "
                  f"({time.time()-t_start:.1f}s)", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Scenario sweeps (with parallel algorithm execution)
# ---------------------------------------------------------------------------
def _sweep_parallel(cfg: SimConfig, algorithms: List[str],
                    scenario_cfgs: List[Tuple[str, SimConfig]],
                    out_dir: str, n_runs: int, n_slots: int,
                    file_prefix: str = "") -> pd.DataFrame:
    """Run all (scenario, algo) pairs in parallel using ProcessPoolExecutor.

    Schedules at most ``len(algorithms)`` workers at a time per scenario,
    so memory is bounded.
    """
    all_dfs = []
    # Build all tasks
    tasks = []
    for name, c in scenario_cfgs:
        for algo in algorithms:
            tasks.append((c.to_dict(), algo, name, n_runs, n_slots))

    # Run in parallel - max 6 workers (one per algorithm)
    with ProcessPoolExecutor(max_workers=min(6, len(algorithms))) as ex:
        future_to_meta = {ex.submit(_run_algo_scenario_worker, t):
                          (t[2], t[1]) for t in tasks}
        for fut in as_completed(future_to_meta):
            name, algo = future_to_meta[fut]
            try:
                df = fut.result()
                all_dfs.append(df)
                prefix = file_prefix or name
                df.to_csv(os.path.join(out_dir, f"{prefix}_{algo}.csv"),
                          index=False)
                print(f"  [done] {name}/{algo} ({len(df)} rows)", flush=True)
            except Exception as e:
                print(f"  [FAIL] {name}/{algo}: {e}", flush=True)
    return pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()


def sweep_vehicles(cfg: SimConfig, algorithms: List[str],
                   out_dir: str, n_runs: int = None,
                   n_slots: int = None) -> pd.DataFrame:
    print("\n=== Sweep: number of vehicles ===", flush=True)
    scenario_cfgs = [(f"V{V}", SimConfig(**{**cfg.to_dict(), "V": int(V)}))
                     for V in cfg.V_sweep]
    return _sweep_parallel(cfg, algorithms, scenario_cfgs, out_dir,
                           n_runs or cfg.n_runs, n_slots or cfg.T_slots)


def sweep_rsus(cfg: SimConfig, algorithms: List[str],
               out_dir: str, n_runs: int = None,
               n_slots: int = None) -> pd.DataFrame:
    print("\n=== Sweep: number of RSUs ===", flush=True)
    scenario_cfgs = [(f"R{R}", SimConfig(**{**cfg.to_dict(), "R": int(R)}))
                     for R in cfg.R_sweep]
    return _sweep_parallel(cfg, algorithms, scenario_cfgs, out_dir,
                           n_runs or cfg.n_runs, n_slots or cfg.T_slots)


def sweep_dag_size(cfg: SimConfig, algorithms: List[str],
                   out_dir: str, n_runs: int = None,
                   n_slots: int = None) -> pd.DataFrame:
    print("\n=== Sweep: DAG size (subtasks) ===", flush=True)
    scenario_cfgs = [(f"N{N}", SimConfig(**{**cfg.to_dict(), "N_subtasks": int(N)}))
                     for N in cfg.N_sweep]
    return _sweep_parallel(cfg, algorithms, scenario_cfgs, out_dir,
                           n_runs or cfg.n_runs, n_slots or cfg.T_slots)


def sweep_data_size(cfg: SimConfig, algorithms: List[str],
                    out_dir: str, n_runs: int = None,
                    n_slots: int = None) -> pd.DataFrame:
    print("\n=== Sweep: task data size ===", flush=True)
    scenario_cfgs = [(f"D{D}", SimConfig(**{**cfg.to_dict(),
                                            "D_max_Mbits": float(D)}))
                     for D in cfg.D_sweep]
    return _sweep_parallel(cfg, algorithms, scenario_cfgs, out_dir,
                           n_runs or cfg.n_runs, n_slots or cfg.T_slots)


# ---------------------------------------------------------------------------
# Convergence trace (CP-RBD only)
# ---------------------------------------------------------------------------
def run_convergence_trace(cfg: SimConfig,
                          n_runs: int = None) -> pd.DataFrame:
    """Run CP-RBD on a single slot, multiple runs, return scalar trace."""
    n_runs = n_runs or max(cfg.n_runs // 2, 3)
    rows: List[Dict] = []
    for run_id in range(n_runs):
        cfg_run = SimConfig(**{**cfg.to_dict(), "seed": cfg.seed + run_id * 17})
        env = Environment(cfg_run)
        rng = cfg_run.rng(offset=run_id)
        dags = [generate_dag(cfg_run, vid=v, dag_id=0, rng=rng)
                for v in range(cfg_run.V)]
        H = env.channel_gains()
        A = env.connectivity_matrix()
        H_samples = env.sample_channel_gains(cfg_run.n_channel_samples)
        _, trace = cp_rbd_with_trace(dags, env.vehicles, env.mec_servers,
                                     H, A, H_samples, cfg_run)
        for it, val in enumerate(trace):
            rows.append({"run_id": run_id, "iteration": it, "objective": val})
        print(f"  [convergence] run {run_id+1}/{n_runs} done", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pareto front (CP-RBD only)
# ---------------------------------------------------------------------------
def run_pareto_front(cfg: SimConfig, n_runs: int = None) -> pd.DataFrame:
    """Run CP-RBD Pareto sweep. Return per-run Pareto points."""
    n_runs = n_runs or max(cfg.n_runs // 2, 3)
    rows: List[Dict] = []
    for run_id in range(n_runs):
        cfg_run = SimConfig(**{**cfg.to_dict(), "seed": cfg.seed + run_id * 23})
        env = Environment(cfg_run)
        rng = cfg_run.rng(offset=run_id)
        dags = [generate_dag(cfg_run, vid=v, dag_id=0, rng=rng)
                for v in range(cfg_run.V)]
        H = env.channel_gains()
        A = env.connectivity_matrix()
        H_samples = env.sample_channel_gains(cfg_run.n_channel_samples)
        pareto = cp_rbd_pareto(dags, env.vehicles, env.mec_servers,
                               H, A, H_samples, cfg_run)
        for J_E, J_D, J_B, J_R in pareto:
            rows.append({"run_id": run_id,
                         "J_E": J_E, "J_D": J_D, "J_B": J_B, "J_R": J_R})
        print(f"  [pareto] run {run_id+1}/{n_runs} done "
              f"({len(pareto)} Pareto points)", flush=True)
    return pd.DataFrame(rows)
