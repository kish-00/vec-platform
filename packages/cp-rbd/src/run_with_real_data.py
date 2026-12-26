"""
run_with_real_data.py
=====================
Driver that runs the CP-RBD framework on the user-provided real-world
datasets (AVN tasks CSV + EV traffic XLSX).

Runs:
  1. A primary scenario: V=489 real vehicles, R=10 RSUs, all 7 algorithms.
  2. A scaling sweep: V in {50, 100, 200, 489} from real data.
  3. CP-RBD convergence trace + Pareto front on the primary scenario.

Outputs (under /home/z/my-project/cp_rbd_run/results/raw/):
  - real_V{V}_R{R}_{algorithm}.csv     per-slot metrics for primary scenario
  - real_sweep_V{V}_R{R}_{algorithm}.csv per-slot metrics for sweep
  - real_convergence.csv                CP-RBD iteration trace
  - real_pareto.csv                     CP-RBD Pareto front points
  - real_summary.csv                    mean ± std summary across algorithms
  - real_data_overview.csv              statistics about the loaded data
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Add src to path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from config import ALGORITHMS, SimConfig                       # noqa: E402
from baselines import reset_dqn_agent, reset_td3_agent         # noqa: E402
from optimizer import (                                        # noqa: E402
    cp_rbd_optimize, cp_rbd_pareto, cp_rbd_with_trace,
)
from resource_manager import fleet_load_imbalance              # noqa: E402
from real_data_loader import (                                 # noqa: E402
    load_real_scenario,
    build_real_dags_for_fleet,
)

# ---------------------------------------------------------------------------
# Constants (repo-relative so the driver runs from any checkout)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent

UPLOAD_DIR = os.path.join(REPO_ROOT, "data")
AVN_CSV = os.path.join(UPLOAD_DIR, "AVN_tasks_dataset_500_vehicles.csv")
EV_XLSX = os.path.join(UPLOAD_DIR, "ev_traffic_data_100000_vehicles_.xlsx")

OUT_DIR = os.path.join(REPO_ROOT, "results")
RAW_DIR = os.path.join(OUT_DIR, "raw")
FIG_DIR = os.path.join(REPO_ROOT, "figures")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(os.path.join(FIG_DIR, "png"), exist_ok=True)
os.makedirs(os.path.join(FIG_DIR, "pdf"), exist_ok=True)


# ---------------------------------------------------------------------------
# One-slot runner (mirrors simulation.run_one_slot but uses pre-built env)
# ---------------------------------------------------------------------------
def run_one_slot_real(algo: str,
                      vehicles, mec_servers, dags,
                      cfg: SimConfig, rng: np.random.Generator,
                      H, A, H_samples):
    """Run one algorithm for one slot on the real-data scenario."""
    if algo == "CP-RBD":
        sols = cp_rbd_optimize(dags, vehicles, mec_servers,
                               H, A, H_samples, cfg)
    elif algo == "Random":
        from baselines import BASELINE_FUNCS
        sols = BASELINE_FUNCS[algo](dags, vehicles, mec_servers,
                                    H, A, H_samples, cfg, rng=rng)
    else:
        from baselines import BASELINE_FUNCS
        sols = BASELINE_FUNCS[algo](dags, vehicles, mec_servers,
                                    H, A, H_samples, cfg)

    J_E = sum(s.energy for s in sols)
    J_D = sum(s.makespan_mean for s in sols)
    J_B = fleet_load_imbalance(sols, mec_servers)
    J_R = sum(s.deadline_violation for s in sols)
    return sols, J_E, J_D, J_B, J_R


# ---------------------------------------------------------------------------
# Custom Environment shim (uses real vehicles / MEC servers)
# ---------------------------------------------------------------------------
class RealDataEnvironment:
    """Lightweight environment wrapper that uses real vehicles/servers.

    Reuses Environment's channel-gain / connectivity methods by
    delegating to a synthesized Environment whose internal lists we
    overwrite.
    """
    def __init__(self, cfg: SimConfig, vehicles, mec_servers):
        from environment import Environment
        self.cfg = cfg
        self.vehicles = vehicles
        self.mec_servers = mec_servers
        self.t = 0
        # Use a real Environment just for its channel/connected methods,
        # but swap in our real vehicles and MEC servers.
        self._inner = Environment(cfg)
        self._inner.vehicles = vehicles
        self._inner.mec_servers = mec_servers
        self._inner.rng = cfg.rng(offset=1000)

    def step(self):
        cfg = self.cfg
        for v in self.vehicles:
            if self._inner.rng.random() < 0.1:
                v.heading = self._inner.rng.choice(
                    [0, np.pi / 2, np.pi, -np.pi / 2])
            v.move(cfg.dt_s, (cfg.area_width_m, cfg.area_height_m))
        self.t += 1

    # Delegate channel / connectivity / sampling to the inner env
    def connectivity_matrix(self):
        return self._inner.connectivity_matrix()

    def channel_gains(self):
        return self._inner.channel_gains()

    def sample_channel_gains(self, n):
        return self._inner.sample_channel_gains(n)


# ---------------------------------------------------------------------------
# Single-scenario runner (one V, one R, all algorithms, multiple runs/slots)
# ---------------------------------------------------------------------------
def run_real_scenario(cfg: SimConfig, vehicles, mec_servers, avn_df,
                      algorithms: list, scenario_name: str,
                      n_runs: int, n_slots: int,
                      verbose: bool = True) -> pd.DataFrame:
    rows = []
    t_start = time.time()
    for algo in algorithms:
        for run_id in range(n_runs):
            cfg_run = SimConfig(**{**cfg.to_dict(),
                                    "seed": cfg.seed + run_id * 101})
            # Rebuild vehicles from scratch each run (deterministic given seed)
            ev_df = None  # already baked into vehicles list
            env = RealDataEnvironment(cfg_run, vehicles, mec_servers)

            if algo == "DQN":
                reset_dqn_agent(cfg_run.R, seed=cfg_run.seed)
            elif algo == "TD3":
                reset_td3_agent(cfg_run.R, seed=cfg_run.seed)
            rng = cfg_run.rng(offset=run_id * 13)

            for slot in range(n_slots):
                # Build DAGs from real AVN tasks for this slot
                dags = build_real_dags_for_fleet(
                    avn_df, vehicles, cfg_run,
                    slot=slot, n_subtasks_target=None)

                H = env.channel_gains()
                A = env.connectivity_matrix()
                H_samples = env.sample_channel_gains(cfg_run.n_channel_samples)

                try:
                    sols, J_E, J_D, J_B, J_R = run_one_slot_real(
                        algo, vehicles, mec_servers, dags,
                        cfg_run, rng, H, A, H_samples)
                except Exception as e:
                    print(f"  [FAIL] {scenario_name}/{algo} run{run_id} "
                          f"slot{slot}: {e}", flush=True)
                    J_E = J_D = J_B = J_R = float("nan")

                rows.append({
                    "scenario": scenario_name,
                    "algorithm": algo,
                    "V": cfg_run.V,
                    "R": cfg_run.R,
                    "N": float(np.mean([d.N for d in dags])),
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
                print(f"  [{algo}/{scenario_name}] run {run_id+1}/{n_runs} "
                      f"done ({time.time()-t_start:.1f}s)", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Convergence + Pareto (CP-RBD only)
# ---------------------------------------------------------------------------
def run_real_convergence(cfg, vehicles, mec_servers, avn_df,
                         n_runs=2) -> pd.DataFrame:
    rows = []
    for run_id in range(n_runs):
        cfg_run = SimConfig(**{**cfg.to_dict(),
                                "seed": cfg.seed + run_id * 17})
        env = RealDataEnvironment(cfg_run, vehicles, mec_servers)
        rng = cfg_run.rng(offset=run_id)
        dags = build_real_dags_for_fleet(avn_df, vehicles, cfg_run, slot=0)
        H = env.channel_gains()
        A = env.connectivity_matrix()
        H_samples = env.sample_channel_gains(cfg_run.n_channel_samples)
        _, trace = cp_rbd_with_trace(dags, vehicles, mec_servers,
                                     H, A, H_samples, cfg_run)
        for it, val in enumerate(trace):
            rows.append({"run_id": run_id, "iteration": it, "objective": val})
        print(f"  [convergence] run {run_id+1}/{n_runs} done "
              f"({len(trace)} iters)", flush=True)
    return pd.DataFrame(rows)


def run_real_pareto(cfg, vehicles, mec_servers, avn_df,
                    n_runs=2) -> pd.DataFrame:
    rows = []
    for run_id in range(n_runs):
        cfg_run = SimConfig(**{**cfg.to_dict(),
                                "seed": cfg.seed + run_id * 23})
        env = RealDataEnvironment(cfg_run, vehicles, mec_servers)
        rng = cfg_run.rng(offset=run_id)
        dags = build_real_dags_for_fleet(avn_df, vehicles, cfg_run, slot=0)
        H = env.channel_gains()
        A = env.connectivity_matrix()
        H_samples = env.sample_channel_gains(cfg_run.n_channel_samples)
        pareto = cp_rbd_pareto(dags, vehicles, mec_servers,
                               H, A, H_samples, cfg_run)
        for J_E, J_D, J_B, J_R in pareto:
            rows.append({"run_id": run_id,
                         "J_E": J_E, "J_D": J_D,
                         "J_B": J_B, "J_R": J_R})
        print(f"  [pareto] run {run_id+1}/{n_runs} done "
              f"({len(pareto)} points)", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------
def make_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-(scenario, algorithm) mean ± std across runs and slots."""
    g = df.groupby(["scenario", "algorithm"]).agg(
        J_E_mean=("J_E", "mean"), J_E_std=("J_E", "std"),
        J_D_mean=("J_D", "mean"), J_D_std=("J_D", "std"),
        J_B_mean=("J_B", "mean"), J_B_std=("J_B", "std"),
        J_R_mean=("J_R", "mean"), J_R_std=("J_R", "std"),
    ).reset_index()
    return g


def make_data_overview(avn_df: pd.DataFrame, ev_df: pd.DataFrame,
                       vehicles, mec_servers) -> pd.DataFrame:
    rows = [{
        "metric": "AVN total tasks",
        "value": len(avn_df),
    }, {
        "metric": "AVN unique vehicles",
        "value": int(avn_df["VehicleID"].nunique()),
    }, {
        "metric": "AVN tasks per vehicle (mean)",
        "value": float(avn_df.groupby("VehicleID").size().mean()),
    }, {
        "metric": "AVN tasks per vehicle (min/max)",
        "value": f"{int(avn_df.groupby('VehicleID').size().min())}/"
                 f"{int(avn_df.groupby('VehicleID').size().max())}",
    }, {
        "metric": "AVN TaskType distribution",
        "value": ", ".join(f"{k}={v}" for k, v in
                           avn_df["TaskType"].value_counts().items()),
    }, {
        "metric": "AVN PositionX range (m)",
        "value": f"{avn_df['PositionX'].min():.1f} - "
                 f"{avn_df['PositionX'].max():.1f}",
    }, {
        "metric": "AVN PositionY range (m)",
        "value": f"{avn_df['PositionY'].min():.1f} - "
                 f"{avn_df['PositionY'].max():.1f}",
    }, {
        "metric": "AVN TaskSize (Mb) range",
        "value": f"{avn_df['TaskSize_Mb'].min():.2f} - "
                 f"{avn_df['TaskSize_Mb'].max():.2f}",
    }, {
        "metric": "AVN ServiceTime (ms) range",
        "value": f"{avn_df['ServiceTime_ms'].min():.2f} - "
                 f"{avn_df['ServiceTime_ms'].max():.2f}",
    }, {
        "metric": "EV total rows",
        "value": len(ev_df),
    }, {
        "metric": "EV Speed (m/s) range",
        "value": f"{ev_df['Speed'].min():.2f} - {ev_df['Speed'].max():.2f}",
    }, {
        "metric": "EV VehicleType distribution",
        "value": ", ".join(f"{k}={v}" for k, v in
                           ev_df["VehicleType"].value_counts().items()),
    }, {
        "metric": "Loaded vehicles",
        "value": len(vehicles),
    }, {
        "metric": "Loaded MEC servers",
        "value": len(mec_servers),
    }, {
        "metric": "MEC F_max range (GHz)",
        "value": f"{min(s.F_max for s in mec_servers):.1f} - "
                 f"{max(s.F_max for s in mec_servers):.1f}",
    }]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true",
                   help="Quick smoke test (V=50, 1 run x 3 slots, all algos)")
    p.add_argument("--sweep", action="store_true",
                   help="Run V-sweep (50, 100, 200, 489) in addition to primary")
    p.add_argument("--n_runs", type=int, default=2)
    p.add_argument("--n_slots", type=int, default=5)
    p.add_argument("--n_vehicles", type=int, default=489)
    p.add_argument("--n_rsus", type=int, default=10)
    p.add_argument("--algorithms", type=str, default="all",
                   help="Comma-separated algo names, or 'all'")
    p.add_argument("--skip_convergence", action="store_true")
    p.add_argument("--skip_pareto", action="store_true")
    args = p.parse_args()

    t_total = time.time()
    print("=" * 70, flush=True)
    print("CP-RBD SIMULATION ON REAL-WORLD DATA", flush=True)
    print("=" * 70, flush=True)
    print(f"AVN CSV : {AVN_CSV}", flush=True)
    print(f"EV XLSX : {EV_XLSX}", flush=True)
    print(f"Output  : {RAW_DIR}", flush=True)

    # ---------- Load real data ----------
    print("\n[1/5] Loading real-world datasets...", flush=True)
    cfg, vehicles, mec_servers, avn_df = load_real_scenario(
        AVN_CSV, EV_XLSX,
        n_vehicles=args.n_vehicles,
        n_rsus=args.n_rsus,
        seed=42,
    )
    print(f"  Loaded {len(vehicles)} vehicles, {len(mec_servers)} MEC servers",
          flush=True)
    print(f"  AVN tasks: {len(avn_df)} rows, "
          f"{avn_df['VehicleID'].nunique()} unique vehicles", flush=True)

    # Save data overview
    from real_data_loader import load_ev_traffic
    ev_df_full = load_ev_traffic(EV_XLSX, n_rows=5000)
    overview = make_data_overview(avn_df, ev_df_full, vehicles, mec_servers)
    overview.to_csv(os.path.join(RAW_DIR, "real_data_overview.csv"),
                    index=False)
    print(f"  Data overview saved.", flush=True)

    # ---------- Choose algorithms ----------
    if args.algorithms == "all":
        algorithms = list(ALGORITHMS)
    else:
        algorithms = [a.strip() for a in args.algorithms.split(",")
                      if a.strip() in ALGORITHMS]

    # ---------- Smoke or full ----------
    if args.smoke:
        print("\n[2/5] SMOKE TEST: V=50, 1 run x 3 slots, all algorithms",
              flush=True)
        cfg_smoke, veh_smoke, mec_smoke, avn_smoke = load_real_scenario(
            AVN_CSV, EV_XLSX, n_vehicles=50, n_rsus=10, seed=42)
        df = run_real_scenario(cfg_smoke, veh_smoke, mec_smoke, avn_smoke,
                               algorithms, "smoke_V50",
                               n_runs=1, n_slots=3)
        df.to_csv(os.path.join(RAW_DIR, "smoke_V50_all.csv"), index=False)
        print("\n=== Smoke test results ===", flush=True)
        print(df.groupby("algorithm")[["J_E", "J_D", "J_B", "J_R"]].mean(),
              flush=True)
        print(f"\n[Total: {time.time()-t_total:.1f}s]", flush=True)
        return

    # ---------- Primary scenario ----------
    print(f"\n[2/5] PRIMARY scenario: V={cfg.V}, R={cfg.R}, "
          f"{args.n_runs} runs x {args.n_slots} slots, "
          f"{len(algorithms)} algorithms", flush=True)
    primary_name = f"real_V{cfg.V}_R{cfg.R}"
    df_primary = run_real_scenario(cfg, vehicles, mec_servers, avn_df,
                                   algorithms, primary_name,
                                   n_runs=args.n_runs, n_slots=args.n_slots)
    df_primary.to_csv(os.path.join(RAW_DIR, f"{primary_name}_all.csv"),
                      index=False)
    # Also save per-algo
    for algo in algorithms:
        sub = df_primary[df_primary["algorithm"] == algo]
        sub.to_csv(os.path.join(RAW_DIR,
                                f"{primary_name}_{algo}.csv"), index=False)

    print("\n=== Primary scenario mean metrics ===", flush=True)
    print(df_primary.groupby("algorithm")[["J_E", "J_D", "J_B", "J_R"]].mean()
          .round(4), flush=True)

    # ---------- Scaling sweep ----------
    if args.sweep:
        print(f"\n[3/5] SCALING sweep: V in {{50, 100, 200, {cfg.V}}}",
              flush=True)
        sweep_dfs = [df_primary.assign(scenario=f"V{cfg.V}")]
        for V in [50, 100, 200]:
            if V >= cfg.V:
                continue
            cfg_v, veh_v, mec_v, avn_v = load_real_scenario(
                AVN_CSV, EV_XLSX, n_vehicles=V, n_rsus=cfg.R, seed=42)
            df_v = run_real_scenario(cfg_v, veh_v, mec_v, avn_v,
                                     algorithms, f"V{V}",
                                     n_runs=args.n_runs, n_slots=args.n_slots)
            df_v.to_csv(os.path.join(RAW_DIR,
                                     f"real_sweep_V{V}_R{cfg.R}_all.csv"),
                        index=False)
            sweep_dfs.append(df_v)
        df_sweep = pd.concat(sweep_dfs, ignore_index=True)
        df_sweep.to_csv(os.path.join(RAW_DIR, "real_sweep_vehicles_all.csv"),
                        index=False)
    else:
        df_sweep = df_primary

    # ---------- Convergence + Pareto ----------
    if not args.skip_convergence:
        print(f"\n[4/5] CONVERGENCE trace (CP-RBD)", flush=True)
        df_conv = run_real_convergence(cfg, vehicles, mec_servers, avn_df,
                                       n_runs=max(1, args.n_runs // 2))
        df_conv.to_csv(os.path.join(RAW_DIR, "real_convergence.csv"),
                       index=False)

    if not args.skip_pareto:
        print(f"\n[5/5] PARETO front (CP-RBD)", flush=True)
        df_pareto = run_real_pareto(cfg, vehicles, mec_servers, avn_df,
                                    n_runs=max(1, args.n_runs // 2))
        df_pareto.to_csv(os.path.join(RAW_DIR, "real_pareto.csv"),
                         index=False)

    # ---------- Summary ----------
    print("\n=== Generating summary ===", flush=True)
    summary = make_summary(df_sweep)
    summary.to_csv(os.path.join(RAW_DIR, "real_summary.csv"), index=False)
    print(summary.round(4).to_string(index=False), flush=True)

    print(f"\n[Total time: {time.time()-t_total:.1f}s]", flush=True)
    print(f"Results: {RAW_DIR}", flush=True)


if __name__ == "__main__":
    main()
