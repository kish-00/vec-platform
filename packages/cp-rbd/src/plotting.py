"""
plotting.py
===========
Publication-quality plotting for all 10 required figures.

Every figure is saved in BOTH PNG (300 dpi) and PDF (vector) under
``figures/png/`` and ``figures/pdf/`` respectively.

The module consumes pre-aggregated pandas DataFrames (the raw CSVs that
``simulation.py`` writes).  Aggregation (mean ± std across runs and slots) is
done here so the plotting logic is decoupled from the simulation loop.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ALGORITHM_COLORS, ALGORITHM_MARKERS, ALGORITHMS

# ---------------------------------------------------------------------------
# Font setup (Latin-only labels, but ensure consistent rendering)
# ---------------------------------------------------------------------------
try:
    fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
except Exception:
    pass

mpl.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    12,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "legend.frameon":    False,
    "legend.fontsize":   10,
    "figure.dpi":        120,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "axes.unicode_minus": False,
})


# ---------------------------------------------------------------------------
# Aggregation helper
# ---------------------------------------------------------------------------
def _aggregate(df: pd.DataFrame, group_cols: List[str],
               metric: str) -> pd.DataFrame:
    """Return DataFrame with mean and std of metric per group."""
    g = df.groupby(group_cols)[metric]
    out = g.agg(["mean", "std"]).reset_index()
    return out


def _save(fig, out_dir: str, name: str) -> None:
    png_dir = os.path.join(out_dir, "png")
    pdf_dir = os.path.join(out_dir, "pdf")
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(pdf_dir, exist_ok=True)
    fig.savefig(os.path.join(png_dir, f"{name}.png"))
    fig.savefig(os.path.join(pdf_dir, f"{name}.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 1-4: V-sweep for each metric
# ---------------------------------------------------------------------------
def plot_v_sweep_metric(df_v: pd.DataFrame,
                        metric: str,
                        ylabel: str,
                        title: str,
                        out_dir: str,
                        fname: str,
                        log_y: bool = False) -> None:
    agg = _aggregate(df_v, ["V", "algorithm"], metric)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algo in ALGORITHMS:
        sub = agg[agg["algorithm"] == algo].sort_values("V")
        if sub.empty:
            continue
        ax.errorbar(sub["V"], sub["mean"], yerr=sub["std"],
                    label=algo, color=ALGORITHM_COLORS[algo],
                    marker=ALGORITHM_MARKERS[algo], markersize=7,
                    capsize=3, linewidth=1.6)
    ax.set_xlabel("Number of Vehicles")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_y:
        ax.set_yscale("log")
    ax.legend(loc="best", ncol=2)
    fig.tight_layout()
    _save(fig, out_dir, fname)


# Combined V-sweep dashboard (figures 1-4)
def plot_figures_1_to_4(df_v: pd.DataFrame, out_dir: str) -> None:
    """Generate the four V-sweep figures (energy, delay, load, reliability)."""
    plot_v_sweep_metric(df_v, "J_E", "Total Energy (J)",
                        "Energy Consumption vs. Number of Vehicles",
                        out_dir, "fig01_energy_vs_vehicles")
    plot_v_sweep_metric(df_v, "J_D", "Total DAG Delay (s)",
                        "DAG Completion Delay vs. Number of Vehicles",
                        out_dir, "fig02_delay_vs_vehicles")
    plot_v_sweep_metric(df_v, "J_B", "Load Imbalance Index",
                        "MEC Load Imbalance vs. Number of Vehicles",
                        out_dir, "fig03_load_vs_vehicles")
    plot_v_sweep_metric(df_v, "J_R", "Deadline Violation Probability",
                        "Reliability Risk vs. Number of Vehicles",
                        out_dir, "fig04_risk_vs_vehicles")


# ---------------------------------------------------------------------------
# Plot 5: Impact of number of RSUs (4 subplots, one per metric)
# ---------------------------------------------------------------------------
def plot_figure_5_rsu_impact(df_r: pd.DataFrame, out_dir: str) -> None:
    metrics = [("J_E", "Total Energy (J)"),
               ("J_D", "Total DAG Delay (s)"),
               ("J_B", "Load Imbalance Index"),
               ("J_R", "Violation Probability")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, (m, yl) in zip(axes.flat, metrics):
        agg = _aggregate(df_r, ["R", "algorithm"], m)
        for algo in ALGORITHMS:
            sub = agg[agg["algorithm"] == algo].sort_values("R")
            if sub.empty:
                continue
            ax.errorbar(sub["R"], sub["mean"], yerr=sub["std"],
                        label=algo, color=ALGORITHM_COLORS[algo],
                        marker=ALGORITHM_MARKERS[algo], markersize=6,
                        capsize=2, linewidth=1.5)
        ax.set_ylabel(yl)
        ax.set_title(yl)
        ax.set_xlabel("Number of RSUs")
    axes.flat[0].legend(loc="best", ncol=2, fontsize=9)
    fig.suptitle("Impact of MEC Server (RSU) Density", fontsize=14, y=1.0)
    fig.tight_layout()
    _save(fig, out_dir, "fig05_rsu_impact")


# ---------------------------------------------------------------------------
# Plot 6: Impact of DAG size (delay + energy, 2 subplots)
# ---------------------------------------------------------------------------
def plot_figure_6_dag_size(df_n: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for ax, m, yl in zip(axes,
                         ["J_D", "J_E"],
                         ["Total DAG Delay (s)", "Total Energy (J)"]):
        agg = _aggregate(df_n, ["N", "algorithm"], m)
        for algo in ALGORITHMS:
            sub = agg[agg["algorithm"] == algo].sort_values("N")
            if sub.empty:
                continue
            ax.errorbar(sub["N"], sub["mean"], yerr=sub["std"],
                        label=algo, color=ALGORITHM_COLORS[algo],
                        marker=ALGORITHM_MARKERS[algo], markersize=6,
                        capsize=2, linewidth=1.5)
        ax.set_xlabel("Number of Subtasks per DAG")
        ax.set_ylabel(yl)
        ax.set_title(yl)
    axes[0].legend(loc="best", ncol=2, fontsize=9)
    fig.suptitle("Impact of DAG Size (Number of Subtasks)", fontsize=13)
    fig.tight_layout()
    _save(fig, out_dir, "fig06_dag_size_impact")


# ---------------------------------------------------------------------------
# Plot 7: Impact of task data size (4 subplots)
# ---------------------------------------------------------------------------
def plot_figure_7_data_size(df_d: pd.DataFrame, out_dir: str) -> None:
    metrics = [("J_E", "Total Energy (J)"),
               ("J_D", "Total DAG Delay (s)"),
               ("J_B", "Load Imbalance Index"),
               ("J_R", "Violation Probability")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, (m, yl) in zip(axes.flat, metrics):
        agg = _aggregate(df_d, ["D_max", "algorithm"], m)
        for algo in ALGORITHMS:
            sub = agg[agg["algorithm"] == algo].sort_values("D_max")
            if sub.empty:
                continue
            ax.errorbar(sub["D_max"], sub["mean"], yerr=sub["std"],
                        label=algo, color=ALGORITHM_COLORS[algo],
                        marker=ALGORITHM_MARKERS[algo], markersize=6,
                        capsize=2, linewidth=1.5)
        ax.set_xlabel("Max Task Data Size (Mbits)")
        ax.set_ylabel(yl)
        ax.set_title(yl)
    axes.flat[0].legend(loc="best", ncol=2, fontsize=9)
    fig.suptitle("Impact of Task Data Size", fontsize=14, y=1.0)
    fig.tight_layout()
    _save(fig, out_dir, "fig07_data_size_impact")


# ---------------------------------------------------------------------------
# Plot 8: Convergence curve of CP-RBD
# ---------------------------------------------------------------------------
def plot_figure_8_convergence(df_conv: pd.DataFrame, out_dir: str) -> None:
    """Plot mean ± std scalar objective across iterations, normalized to t=0."""
    # Normalize each run to its initial value
    df = df_conv.copy()
    df["norm_obj"] = df.groupby("run_id")["objective"].transform(
        lambda x: x / max(x.iloc[0], 1e-9))
    agg = df.groupby("iteration")["norm_obj"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(agg["iteration"], agg["mean"], color=ALGORITHM_COLORS["CP-RBD"],
            linewidth=2.2, marker="*", markersize=8, label="CP-RBD")
    ax.fill_between(agg["iteration"], agg["mean"] - agg["std"],
                    agg["mean"] + agg["std"], alpha=0.2,
                    color=ALGORITHM_COLORS["CP-RBD"])
    ax.set_xlabel("Iteration (per-vehicle refinement)")
    ax.set_ylabel("Normalized Scalar Objective")
    ax.set_title("Convergence Curve of CP-RBD")
    ax.legend(loc="best")
    fig.tight_layout()
    _save(fig, out_dir, "fig08_convergence")


# ---------------------------------------------------------------------------
# Plot 9: Pareto front (Delay vs Energy, Energy vs Load)
# ---------------------------------------------------------------------------
def _pareto_front_2d(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Return boolean mask of 2D non-dominated points (minimize both axes).

    A point (x_i, y_i) is non-dominated if no other point (x_j, y_j) has
    x_j <= x_i AND y_j <= y_i with at least one strict inequality.
    """
    n = len(xs)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominated = (xs <= xs[i] + 1e-12) & (ys <= ys[i] + 1e-12) & \
                    ((xs < xs[i] - 1e-12) | (ys < ys[i] - 1e-12))
        dominated[i] = False
        keep[dominated] = False
    return keep


def plot_figure_9_pareto(df_pareto: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    E = df_pareto["J_E"].to_numpy()
    D = df_pareto["J_D"].to_numpy()
    B = df_pareto["J_B"].to_numpy()

    # ---- Left: Delay vs Energy (non-dominated frontier connected) ----
    ax = axes[0]
    ax.scatter(E, D, c=ALGORITHM_COLORS["CP-RBD"], s=55, alpha=0.45,
               marker="*", label="All sweep points")
    nd = _pareto_front_2d(E, D)
    order = np.argsort(E[nd])
    ex, dx = E[nd][order], D[nd][order]
    ax.plot(ex, dx, '-', color=ALGORITHM_COLORS["CP-RBD"], linewidth=2.0,
            label="Non-dominated front")
    ax.scatter(ex, dx, c=ALGORITHM_COLORS["CP-RBD"], s=90, marker="*",
               edgecolor="black", linewidth=0.5, zorder=5)
    mean_E, mean_D = E.mean(), D.mean()
    ax.scatter([mean_E], [mean_D], c="crimson", s=120, marker="X",
               zorder=6, label="Mean operating point")
    ax.set_xlabel("Total Energy (J)")
    ax.set_ylabel("Total DAG Delay (s)")
    ax.set_title(f"Pareto Front: Delay vs Energy ({nd.sum()} pts)")
    ax.legend(loc="best")

    # ---- Right: Energy vs Load ----
    ax = axes[1]
    ax.scatter(B, E, c=ALGORITHM_COLORS["CP-RBD"], s=55, alpha=0.45,
               marker="*", label="All sweep points")
    nd2 = _pareto_front_2d(B, E)
    order2 = np.argsort(B[nd2])
    bx, ex2 = B[nd2][order2], E[nd2][order2]
    ax.plot(bx, ex2, '-', color=ALGORITHM_COLORS["CP-RBD"], linewidth=2.0,
            label="Non-dominated front")
    ax.scatter(bx, ex2, c=ALGORITHM_COLORS["CP-RBD"], s=90, marker="*",
               edgecolor="black", linewidth=0.5, zorder=5)
    mean_B = B.mean()
    ax.scatter([mean_B], [mean_E], c="crimson", s=120, marker="X",
               zorder=6, label="Mean operating point")
    ax.set_xlabel("Load Imbalance Index")
    ax.set_ylabel("Total Energy (J)")
    ax.set_title(f"Pareto Front: Energy vs Load ({nd2.sum()} pts)")
    ax.legend(loc="best")
    fig.suptitle("CP-RBD Pareto Front (Epsilon-Constraint Sweep)",
                 fontsize=13)
    fig.tight_layout()
    _save(fig, out_dir, "fig09_pareto_front")


# ---------------------------------------------------------------------------
# Plot 10: Comparison bar table (mean per algorithm, baseline scenario)
# ---------------------------------------------------------------------------
def plot_figure_10_comparison_table(df_v: pd.DataFrame,
                                    out_dir: str) -> pd.DataFrame:
    """Generate a normalized grouped bar chart at the mid-scale vehicle count.

    Returns a *flat* summary DataFrame (one row per algorithm, columns
    J_E_mean/J_E_std/...) that ``run_simulation.py`` writes straight to CSV --
    avoiding the duplicated multi-index header the previous version produced.
    """
    metrics = ["J_E", "J_D", "J_B", "J_R"]
    # Pick V=60 if present, else middle of available Vs
    Vs = sorted(df_v["V"].unique())
    target_V = 60 if 60 in Vs else Vs[len(Vs) // 2]
    sub = df_v[df_v["V"] == target_V]

    # ---- flat summary table for CSV export ----
    rows = []
    for algo in ALGORITHMS:
        asub = sub[sub["algorithm"] == algo]
        if asub.empty:
            continue
        row = {"algorithm": algo, "V": target_V}
        for m in metrics:
            row[f"{m}_mean"] = float(asub[m].mean())
            row[f"{m}_std"] = float(asub[m].std())
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("algorithm")

    # ---- normalized grouped bar chart ----
    maxes = {m: max(summary[f"{m}_mean"].max(), 1e-9) for m in metrics}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    n_algos = len(summary)
    width = 0.8 / max(n_algos, 1)
    x = np.arange(len(metrics))
    for i, algo in enumerate(summary.index):
        norm_vals = [summary.loc[algo, f"{m}_mean"] / maxes[m] for m in metrics]
        ax.bar(x + i * width - n_algos * width / 2, norm_vals,
               width=width, label=algo, color=ALGORITHM_COLORS[algo],
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Energy", "Delay", "Load Imb.", "Risk"])
    ax.set_ylabel("Normalized Value (per metric, max=1)")
    ax.set_title(f"Normalized Metric Comparison at V={target_V}")
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    fig.tight_layout()
    _save(fig, out_dir, "fig10_comparison_bar")
    return summary
