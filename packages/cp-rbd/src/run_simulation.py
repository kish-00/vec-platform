#!/usr/bin/env python3
"""
run_simulation.py
=================
CLI entry point for the CP-RBD simulation framework.

Examples
--------
# Full publication-grade sweep (all 10 figures, all scenarios, ~30-60 min):
    python run_simulation.py --full --output ../results --figures ../figures

# Quick smoke test:
    python run_simulation.py --smoke

# Custom single scenario:
    python run_simulation.py --vehicles 40 --rsus 10 --dag_size 10 \
        --algorithm CP-RBD --output ../results

# Just regenerate figures from existing CSVs:
    python run_simulation.py --plot-only --output ../results --figures ../figures
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Add src to path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from config import ALGORITHMS, SimConfig  # noqa: E402
from simulation import (                  # noqa: E402
    run_convergence_trace,
    run_pareto_front,
    run_scenario,
    sweep_dag_size,
    sweep_data_size,
    sweep_rsus,
    sweep_vehicles,
)
from plotting import (                    # noqa: E402
    plot_figure_10_comparison_table,
    plot_figure_5_rsu_impact,
    plot_figure_6_dag_size,
    plot_figure_7_data_size,
    plot_figure_8_convergence,
    plot_figure_9_pareto,
    plot_figures_1_to_4,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="CP-RBD simulation framework for vehicular MEC.")
    p.add_argument("--full", action="store_true",
                   help="Run the full publication-grade sweep.")
    p.add_argument("--smoke", action="store_true",
                   help="Quick smoke test (3 runs, 20 slots, smaller sweeps).")
    p.add_argument("--plot-only", action="store_true",
                   help="Skip simulation, only regenerate figures from CSVs.")
    p.add_argument("--vehicles", type=int, default=None,
                   help="Number of vehicles (single-scenario mode).")
    p.add_argument("--rsus", type=int, default=None,
                   help="Number of MEC servers (single-scenario mode).")
    p.add_argument("--dag_size", type=int, default=None,
                   help="Subtasks per DAG (single-scenario mode).")
    p.add_argument("--algorithm", type=str, default="CP-RBD",
                   choices=ALGORITHMS + ["all"],
                   help="Algorithm to run in single-scenario mode.")
    p.add_argument("--output", type=str, default="../results",
                   help="Output directory for CSV results.")
    p.add_argument("--figures", type=str, default="../figures",
                   help="Output directory for figures.")
    p.add_argument("--runs", type=int, default=None,
                   help="Override n_runs.")
    p.add_argument("--slots", type=int, default=None,
                   help="Override T_slots.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    cfg = SimConfig()

    if args.vehicles is not None: cfg.V = args.vehicles
    if args.rsus is not None: cfg.R = args.rsus
    if args.dag_size is not None: cfg.N_subtasks = args.dag_size
    if args.runs is not None: cfg.n_runs = args.runs
    if args.slots is not None: cfg.T_slots = args.slots

    out_dir = os.path.abspath(args.output)
    fig_dir = os.path.abspath(args.figures)
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    if args.smoke:
        cfg.V_sweep = (20, 40, 60)
        cfg.R_sweep = (5, 10)
        cfg.N_sweep = (5, 10)
        cfg.D_sweep = (0.5, 2.0, 5.0)
        cfg.n_runs = 3
        cfg.T_slots = 20

    algorithms = list(ALGORITHMS)
    t_total = time.time()

    if args.plot_only:
        print("=== Plot-only mode: regenerating figures from CSVs ===")
        _regenerate_plots(raw_dir, fig_dir)
        return

    if args.full or args.smoke:
        # ---- Full sweep ----
        print(f"=== Publication-grade sweep ({cfg.n_runs} runs x {cfg.T_slots} slots) ===")
        df_v = sweep_vehicles(cfg, algorithms, raw_dir,
                              n_runs=cfg.n_runs, n_slots=cfg.T_slots)
        df_v.to_csv(os.path.join(raw_dir, "all_vehicles.csv"), index=False)

        df_r = sweep_rsus(cfg, algorithms, raw_dir,
                          n_runs=cfg.n_runs, n_slots=cfg.T_slots)
        df_r.to_csv(os.path.join(raw_dir, "all_rsus.csv"), index=False)

        df_n = sweep_dag_size(cfg, algorithms, raw_dir,
                              n_runs=cfg.n_runs, n_slots=cfg.T_slots)
        df_n.to_csv(os.path.join(raw_dir, "all_dag_size.csv"), index=False)

        df_d = sweep_data_size(cfg, algorithms, raw_dir,
                               n_runs=cfg.n_runs, n_slots=cfg.T_slots)
        df_d.to_csv(os.path.join(raw_dir, "all_data_size.csv"), index=False)

        # ---- Convergence trace ----
        print("\n=== Convergence trace (CP-RBD) ===")
        cfg_conv = SimConfig(**{**cfg.to_dict(), "V": 40, "R": 10,
                                "N_subtasks": 10})
        df_conv = run_convergence_trace(cfg_conv, n_runs=max(cfg.n_runs // 2, 3))
        df_conv.to_csv(os.path.join(raw_dir, "convergence.csv"), index=False)

        # ---- Pareto front ----
        print("\n=== Pareto front (CP-RBD) ===")
        df_pareto = run_pareto_front(cfg_conv,
                                     n_runs=max(cfg.n_runs // 2, 3))
        df_pareto.to_csv(os.path.join(raw_dir, "pareto.csv"), index=False)

        # ---- Generate all figures ----
        print("\n=== Generating figures ===")
        plot_figures_1_to_4(df_v, fig_dir)
        plot_figure_5_rsu_impact(df_r, fig_dir)
        plot_figure_6_dag_size(df_n, fig_dir)
        plot_figure_7_data_size(df_d, fig_dir)
        plot_figure_8_convergence(df_conv, fig_dir)
        plot_figure_9_pareto(df_pareto, fig_dir)
        agg = plot_figure_10_comparison_table(df_v, fig_dir)
        agg.to_csv(os.path.join(raw_dir, "comparison_table.csv"))
        print(f"\n[Total time: {time.time()-t_total:.1f}s]")
        print(f"Figures: {fig_dir}")
        print(f"Raw CSVs: {raw_dir}")
        return

    # ---- Single-scenario mode ----
    algos = algorithms if args.algorithm == "all" else [args.algorithm]
    name = f"V{cfg.V}_R{cfg.R}_N{cfg.N_subtasks}"
    for algo in algos:
        df = run_scenario(cfg, algo, name,
                          n_runs=cfg.n_runs, n_slots=cfg.T_slots)
        df.to_csv(os.path.join(raw_dir, f"{name}_{algo}.csv"), index=False)
    print(f"\n[Total time: {time.time()-t_total:.1f}s]")


def _regenerate_plots(raw_dir: str, fig_dir: str) -> None:
    """Rebuild figures from existing CSVs."""
    df_v = pd.read_csv(os.path.join(raw_dir, "all_vehicles.csv"))
    df_r = pd.read_csv(os.path.join(raw_dir, "all_rsus.csv"))
    df_n = pd.read_csv(os.path.join(raw_dir, "all_dag_size.csv"))
    df_d = pd.read_csv(os.path.join(raw_dir, "all_data_size.csv"))
    df_conv = pd.read_csv(os.path.join(raw_dir, "convergence.csv"))
    df_pareto = pd.read_csv(os.path.join(raw_dir, "pareto.csv"))
    plot_figures_1_to_4(df_v, fig_dir)
    plot_figure_5_rsu_impact(df_r, fig_dir)
    plot_figure_6_dag_size(df_n, fig_dir)
    plot_figure_7_data_size(df_d, fig_dir)
    plot_figure_8_convergence(df_conv, fig_dir)
    plot_figure_9_pareto(df_pareto, fig_dir)
    plot_figure_10_comparison_table(df_v, fig_dir)
    print("Figures regenerated.")


if __name__ == "__main__":
    main()
