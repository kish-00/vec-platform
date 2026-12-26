"""
finish_real_data_run.py
=======================
Finish the real-data CP-RBD simulation:

1. Run a smaller Pareto front (3x3 grid, 1 run) to keep runtime < 5 min.
2. Generate summary CSV (mean ± std per scenario/algorithm).
3. Generate all 10 figures from the real-data CSVs.
4. Print final summary table.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from config import ALGORITHMS, SimConfig, ALGORITHM_COLORS, ALGORITHM_MARKERS
from real_data_loader import (
    load_real_scenario, build_real_dags_for_fleet,
)
from run_with_real_data import (
    RealDataEnvironment, run_real_pareto, make_summary, make_data_overview,
    AVN_CSV, EV_XLSX, RAW_DIR, FIG_DIR,
)
from optimizer import cp_rbd_pareto, cp_rbd_optimize

# Use a smaller Pareto grid for the real-data run
def run_small_pareto(cfg, vehicles, mec_servers, avn_df, n_runs=1):
    """Run Pareto with a 3x3 grid instead of 6x6 to fit our time budget."""
    rows = []
    for run_id in range(n_runs):
        cfg_run = SimConfig(**{**cfg.to_dict(),
                                "seed": cfg.seed + run_id * 23})
        # Override pareto grid to 3x3
        cfg_run.pareto_grid_E = (0.7, 1.5, 3)
        cfg_run.pareto_grid_B = (0.5, 1.3, 3)
        env = RealDataEnvironment(cfg_run, vehicles, mec_servers)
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
# Custom plotting (re-uses plotting.py functions where possible)
# ---------------------------------------------------------------------------
def generate_figures():
    """Generate all figures from the real-data CSVs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    # Use available fonts (no Chinese needed for these figures, but include fallback)
    for fp in ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
               '/usr/share/fonts/truetype/chinese/NotoSansSC[wght].ttf']:
        try:
            fm.fontManager.addfont(fp)
        except Exception:
            pass
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Noto Sans SC']
    plt.rcParams['axes.unicode_minus'] = False

    from plotting import (
        plot_figures_1_to_4, plot_figure_5_rsu_impact,
        plot_figure_6_dag_size, plot_figure_7_data_size,
        plot_figure_8_convergence, plot_figure_9_pareto,
        plot_figure_10_comparison_table,
    )

    # Load real-data sweep CSVs
    sweep_csv = os.path.join(RAW_DIR, "real_sweep_vehicles_all.csv")
    df_v = pd.read_csv(sweep_csv)
    print(f"  Loaded sweep CSV: {len(df_v)} rows, "
          f"V values = {sorted(df_v['V'].unique())}", flush=True)

    # Convergence + Pareto
    df_conv = pd.read_csv(os.path.join(RAW_DIR, "real_convergence.csv"))
    pareto_path = os.path.join(RAW_DIR, "real_pareto.csv")
    if os.path.exists(pareto_path):
        df_pareto = pd.read_csv(pareto_path)
    else:
        df_pareto = pd.DataFrame(columns=["run_id", "J_E", "J_D", "J_B", "J_R"])

    fig_dir = FIG_DIR
    os.makedirs(os.path.join(fig_dir, "png"), exist_ok=True)
    os.makedirs(os.path.join(fig_dir, "pdf"), exist_ok=True)

    print("  Generating figs 1-4 (V sweep)...", flush=True)
    try:
        plot_figures_1_to_4(df_v, fig_dir)
    except Exception as e:
        print(f"    WARN figs 1-4: {e}", flush=True)

    print("  Generating fig 8 (convergence)...", flush=True)
    try:
        plot_figure_8_convergence(df_conv, fig_dir)
    except Exception as e:
        print(f"    WARN fig 8: {e}", flush=True)

    print("  Generating fig 9 (Pareto)...", flush=True)
    try:
        plot_figure_9_pareto(df_pareto, fig_dir)
    except Exception as e:
        print(f"    WARN fig 9: {e}", flush=True)

    print("  Generating fig 10 (comparison bar)...", flush=True)
    try:
        agg = plot_figure_10_comparison_table(df_v, fig_dir)
        agg.to_csv(os.path.join(RAW_DIR, "real_comparison_table.csv"))
    except Exception as e:
        print(f"    WARN fig 10: {e}", flush=True)

    # Copy PNGs to PDF dir as well (we don't have vector PDFs here, but
    # the framework's plotting.py creates both PNG and PDF for each fig)
    print("  Figures saved to:", fig_dir, flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_total = time.time()
    print("=" * 70, flush=True)
    print("FINISHING REAL-DATA CP-RBD SIMULATION", flush=True)
    print("=" * 70, flush=True)

    # ---------- Load scenario ----------
    print("\n[1/4] Loading real scenario (V=489)...", flush=True)
    cfg, vehicles, mec_servers, avn_df = load_real_scenario(
        AVN_CSV, EV_XLSX, n_vehicles=489, n_rsus=10, seed=42)
    print(f"  {len(vehicles)} vehicles, {len(mec_servers)} MEC servers",
          flush=True)

    # ---------- Pareto (small grid) ----------
    pareto_path = os.path.join(RAW_DIR, "real_pareto.csv")
    if not os.path.exists(pareto_path) or os.path.getsize(pareto_path) < 50:
        print("\n[2/4] Running SMALL Pareto front (3x3 grid, 1 run)...",
              flush=True)
        t0 = time.time()
        df_pareto = run_small_pareto(cfg, vehicles, mec_servers, avn_df,
                                     n_runs=1)
        df_pareto.to_csv(pareto_path, index=False)
        print(f"  Pareto done in {time.time()-t0:.1f}s, "
              f"{len(df_pareto)} points", flush=True)
    else:
        print("\n[2/4] Pareto CSV already exists, skipping.", flush=True)

    # ---------- Summary ----------
    print("\n[3/4] Generating summary CSV...", flush=True)
    df_v = pd.read_csv(os.path.join(RAW_DIR, "real_sweep_vehicles_all.csv"))
    summary = make_summary(df_v)
    summary.to_csv(os.path.join(RAW_DIR, "real_summary.csv"), index=False)
    print(summary.round(4).to_string(index=False), flush=True)

    # Compute improvement percentages (CP-RBD vs mean of baselines)
    baseline_algos = ["Local", "FullEdge", "Random", "Greedy", "DQN", "TD3"]
    primary = df_v[df_v["scenario"] == f"V{cfg.V}"]
    if not primary.empty:
        print(f"\n--- Improvement of CP-RBD vs baselines at V={cfg.V} ---",
              flush=True)
        cprbd = primary[primary["algorithm"] == "CP-RBD"]
        for metric in ["J_E", "J_D", "J_B", "J_R"]:
            cprbd_val = cprbd[metric].mean()
            baseline_mean = primary[primary["algorithm"].isin(baseline_algos)] \
                                [metric].mean()
            if baseline_mean > 1e-9:
                impr = (baseline_mean - cprbd_val) / baseline_mean * 100
            else:
                impr = float("nan")
            print(f"  {metric}: CP-RBD={cprbd_val:.4f}  "
                  f"baselines_mean={baseline_mean:.4f}  "
                  f"improvement={impr:+.1f}%", flush=True)

    # ---------- Figures ----------
    print("\n[4/4] Generating figures...", flush=True)
    generate_figures()

    print(f"\n[Total: {time.time()-t_total:.1f}s]", flush=True)
    print(f"Results dir: {RAW_DIR}", flush=True)
    print(f"Figures dir: {FIG_DIR}/png", flush=True)


if __name__ == "__main__":
    main()
