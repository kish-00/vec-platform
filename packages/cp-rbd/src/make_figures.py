"""Generate all 10 figures from raw CSVs."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd
from plotting import (
    plot_figure_10_comparison_table,
    plot_figure_5_rsu_impact,
    plot_figure_6_dag_size,
    plot_figure_7_data_size,
    plot_figure_8_convergence,
    plot_figure_9_pareto,
    plot_figures_1_to_4,
)

PROJ = HERE.parent
RAW = str(PROJ / "results" / "raw")
FIGS = str(PROJ / "figures")

print("Loading data...", flush=True)
df_v = pd.read_csv(os.path.join(RAW, "all_vehicles.csv"))
df_r = pd.read_csv(os.path.join(RAW, "all_rsus.csv"))
df_n = pd.read_csv(os.path.join(RAW, "all_dag_size.csv"))
df_d = pd.read_csv(os.path.join(RAW, "all_data_size.csv"))
df_conv = pd.read_csv(os.path.join(RAW, "convergence.csv"))
df_par = pd.read_csv(os.path.join(RAW, "pareto.csv"))

print("Generating figures 1-4 (V sweep)...", flush=True)
plot_figures_1_to_4(df_v, FIGS)

print("Generating figure 5 (RSU impact)...", flush=True)
plot_figure_5_rsu_impact(df_r, FIGS)

print("Generating figure 6 (DAG size impact)...", flush=True)
plot_figure_6_dag_size(df_n, FIGS)

print("Generating figure 7 (data size impact)...", flush=True)
plot_figure_7_data_size(df_d, FIGS)

print("Generating figure 8 (convergence)...", flush=True)
plot_figure_8_convergence(df_conv, FIGS)

print("Generating figure 9 (Pareto front)...", flush=True)
plot_figure_9_pareto(df_par, FIGS)

print("Generating figure 10 (comparison)...", flush=True)
agg = plot_figure_10_comparison_table(df_v, FIGS)
agg.to_csv(os.path.join(RAW, "comparison_table.csv"))

print("\nAll figures generated!", flush=True)
print(f"PNG: {FIGS}/png/", flush=True)
print(f"PDF: {FIGS}/pdf/", flush=True)
