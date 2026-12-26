#!/usr/bin/env python3
"""
run_full_sweep.py
=================
Full publication-grade sweep runner.

Runs all 4 parameter sweeps (V, R, N, D) × 7 algorithms, plus convergence
and Pareto analyses, then generates all 10 figures.  Results and figures are
written to the ``cp_rbd/results/`` and ``cp_rbd/figures/`` directories.

Progress is logged to ``cp_rbd/results/simulation.log`` and stdout.

Usage
-----
    cd src && python run_full_sweep.py
    # Or in the background:
    cd src && nohup python run_full_sweep.py > ../results/simulation.log 2>&1 &
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from config import ALGORITHMS, SimConfig  # noqa: E402
from simulation import (                          # noqa: E402
    run_convergence_trace,
    run_pareto_front,
    sweep_dag_size,
    sweep_data_size,
    sweep_rsus,
    sweep_vehicles,
)
from plotting import (                              # noqa: E402
    plot_figure_10_comparison_table,
    plot_figure_5_rsu_impact,
    plot_figure_6_dag_size,
    plot_figure_7_data_size,
    plot_figure_8_convergence,
    plot_figure_9_pareto,
    plot_figures_1_to_4,
)


def log(msg: str) -> None:
    print(msg, flush=True)


def main():
    # --- paths ---
    base = os.path.dirname(HERE)
    raw_dir = os.path.join(base, "results", "raw")
    fig_dir = os.path.join(base, "figures")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(os.path.join(fig_dir, "png"), exist_ok=True)
    os.makedirs(os.path.join(fig_dir, "pdf"), exist_ok=True)

    # --- configuration ---
    cfg = SimConfig()                # defaults: V=40, R=10, N=10, seed=42
    N_RUNS = 3                       # independent runs per scenario
    N_SLOTS = 15                     # time slots per run
    algorithms = list(ALGORITHMS)

    log("=" * 65)
    log("  CP-RBD Full Publication Sweep")
    log(f"  {N_RUNS} runs × {N_SLOTS} slots per scenario")
    log(f"  V∈{cfg.V_sweep}  R∈{cfg.R_sweep}  N∈{cfg.N_sweep}  D∈{cfg.D_sweep}")
    log(f"  Algorithms: {algorithms}")
    log("=" * 65)

    t_total = time.time()

    # ---- 1. Vehicle sweep ----
    log("\n>>> Sweep: Number of Vehicles")
    df_v = sweep_vehicles(cfg, algorithms, raw_dir,
                          n_runs=N_RUNS, n_slots=N_SLOTS)
    df_v.to_csv(os.path.join(raw_dir, "all_vehicles.csv"), index=False)
    log(f"    V-sweep done ({time.time()-t_total:.0f}s elapsed)")

    # ---- 2. RSU sweep ----
    log("\n>>> Sweep: Number of RSUs")
    df_r = sweep_rsus(cfg, algorithms, raw_dir,
                      n_runs=N_RUNS, n_slots=N_SLOTS)
    df_r.to_csv(os.path.join(raw_dir, "all_rsus.csv"), index=False)
    log(f"    R-sweep done ({time.time()-t_total:.0f}s elapsed)")

    # ---- 3. DAG size sweep ----
    log("\n>>> Sweep: DAG Size (subtasks)")
    df_n = sweep_dag_size(cfg, algorithms, raw_dir,
                          n_runs=N_RUNS, n_slots=N_SLOTS)
    df_n.to_csv(os.path.join(raw_dir, "all_dag_size.csv"), index=False)
    log(f"    N-sweep done ({time.time()-t_total:.0f}s elapsed)")

    # ---- 4. Data size sweep ----
    log("\n>>> Sweep: Task Data Size")
    df_d = sweep_data_size(cfg, algorithms, raw_dir,
                           n_runs=N_RUNS, n_slots=N_SLOTS)
    df_d.to_csv(os.path.join(raw_dir, "all_data_size.csv"), index=False)
    log(f"    D-sweep done ({time.time()-t_total:.0f}s elapsed)")

    # ---- 5. Convergence trace ----
    log("\n>>> Convergence Trace (CP-RBD)")
    cfg_conv = SimConfig(**{**cfg.to_dict(), "V": 40, "R": 10, "N_subtasks": 10})
    df_conv = run_convergence_trace(cfg_conv, n_runs=2)
    df_conv.to_csv(os.path.join(raw_dir, "convergence.csv"), index=False)
    log(f"    Convergence done ({time.time()-t_total:.0f}s elapsed)")

    # ---- 6. Pareto front ----
    log("\n>>> Pareto Front (CP-RBD, ε-constraint sweep)")
    df_pareto = run_pareto_front(cfg_conv, n_runs=1)
    df_pareto.to_csv(os.path.join(raw_dir, "pareto.csv"), index=False)
    log(f"    Pareto done ({time.time()-t_total:.0f}s elapsed)")

    # ---- 7. Generate all figures ----
    log("\n>>> Generating Figures")
    plot_figures_1_to_4(df_v, fig_dir)
    log("    Figures 1-4 (V-sweep) done")
    plot_figure_5_rsu_impact(df_r, fig_dir)
    log("    Figure 5 (R-impact) done")
    plot_figure_6_dag_size(df_n, fig_dir)
    log("    Figure 6 (N-impact) done")
    plot_figure_7_data_size(df_d, fig_dir)
    log("    Figure 7 (D-impact) done")
    plot_figure_8_convergence(df_conv, fig_dir)
    log("    Figure 8 (convergence) done")
    plot_figure_9_pareto(df_pareto, fig_dir)
    log("    Figure 9 (Pareto) done")
    agg = plot_figure_10_comparison_table(df_v, fig_dir)
    agg.to_csv(os.path.join(raw_dir, "comparison_table.csv"))
    log("    Figure 10 (comparison bar) done")

    wall = time.time() - t_total
    log("\n" + "=" * 65)
    log(f"  TOTAL TIME: {wall:.0f}s ({wall/60:.1f} min)")
    log(f"  Raw CSVs: {raw_dir}")
    log(f"  Figures:  {fig_dir}")
    log("=" * 65)


if __name__ == "__main__":
    main()
