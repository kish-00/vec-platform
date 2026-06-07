from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

OBJ_NAMES = ["Energy (J_E)", "Delay (J_D)", "Load Balance (J_B)", "Reliability (J_R)"]
OBJ_SHORT = ["Energy", "Delay", "LoadBal", "Reliability"]


def _filter_nonempty(results):
    return {k: v for k, v in results.items() if v.get("pareto")}


def _pareto_pairwise(results, output_dir):
    valid = _filter_nonempty(results)
    if not valid:
        return
    n_obj = 4
    fig, axes = plt.subplots(n_obj, n_obj, figsize=(16, 16))
    colors = plt.cm.tab10(np.linspace(0, 1, len(valid)))
    for i in range(n_obj):
        for j in range(n_obj):
            ax = axes[i, j]
            if i == j:
                ax.text(0.5, 0.5, OBJ_SHORT[i], ha="center", va="center", fontsize=12)
                ax.set_frame_on(False)
                ax.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)
                continue
            for idx, (name, data) in enumerate(valid.items()):
                objs = np.array([s.objectives for s in data["pareto"] if s.objectives is not None])
                if objs.size == 0:
                    continue
                ax.scatter(objs[:, j], objs[:, i], c=[colors[idx]], s=8, alpha=0.6, label=name if i == 0 and j == 1 else "")
            if i == n_obj - 1:
                ax.set_xlabel(OBJ_SHORT[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(OBJ_SHORT[i], fontsize=9)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=colors[idx], markersize=8, label=name)
               for idx, name in enumerate(valid.keys())]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(valid), 5), fontsize=10)
    fig.suptitle("Pairwise Pareto Fronts per Algorithm", fontsize=14)
    fig.tight_layout(rect=[0, 0.06, 1, 0.97])
    path = os.path.join(output_dir, "pareto_pairwise.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _convergence_comparison(results, output_dir):
    valid = _filter_nonempty(results)
    if not valid:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, data in valid.items():
        conv = data.get("convergence", [])
        if conv:
            ax.plot(conv, label=name, linewidth=1.5)
    ax.set_xlabel("Iteration / Episode")
    ax.set_ylabel("Best Scalar Objective")
    ax.set_title("Convergence Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(output_dir, "convergence_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _comparison_bars(results, output_dir):
    valid = _filter_nonempty(results)
    if not valid:
        return
    algo_names = list(valid.keys())
    n_algos = len(algo_names)
    n_obj = 4
    best_obj = np.zeros((n_algos, n_obj))
    for idx, name in enumerate(algo_names):
        pareto = valid[name]["pareto"]
        scalars = [np.sum(s.objectives) for s in pareto if s.objectives is not None]
        if scalars:
            best = pareto[int(np.argmin(scalars))]
            best_obj[idx] = best.objectives
    x = np.arange(n_obj)
    width = 0.8 / n_algos
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, n_algos))
    for idx in range(n_algos):
        offset = (idx - n_algos / 2 + 0.5) * width
        ax.bar(x + offset, best_obj[idx], width, label=algo_names[idx], color=colors[idx], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(OBJ_SHORT)
    ax.set_ylabel("Objective Value")
    ax.set_title("Best Solution per Algorithm (min-sum scalarization)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(output_dir, "comparison_bars.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _offloading_analysis(results, output_dir):
    valid = _filter_nonempty(results)
    if not valid:
        return
    categories = ["Local", "Edge (RSU)", "Cloud"]
    n_cat = len(categories)
    algo_names = list(valid.keys())
    n_algos = len(algo_names)
    counts = np.zeros((n_algos, n_cat))
    for idx, name in enumerate(algo_names):
        pareto = valid[name]["pareto"]
        scalars = [np.sum(s.objectives) for s in pareto if s.objectives is not None]
        if not scalars:
            continue
        best = pareto[int(np.argmin(scalars))]
        R = best.env.config.num_mec_servers
        total = 0
        for s_val in best.x.values():
            if s_val == 0:
                counts[idx, 0] += 1
            elif 1 <= s_val <= R:
                counts[idx, 1] += 1
            else:
                counts[idx, 2] += 1
            total += 1
        if total > 0:
            counts[idx] = counts[idx] / total * 100
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(n_algos)
    bottom = np.zeros(n_algos)
    colors = ["#2ecc71", "#3498db", "#e74c3c"]
    for c_idx in range(n_cat):
        ax.bar(x, counts[:, c_idx], bottom=bottom, label=categories[c_idx],
               color=colors[c_idx], alpha=0.85, width=0.6)
        bottom += counts[:, c_idx]
    ax.set_xticks(x)
    ax.set_xticklabels(algo_names, rotation=30, ha="right")
    ax.set_ylabel("Offloading Distribution (%)")
    ax.set_title("Offloading Strategy Distribution (Best Solution)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(output_dir, "offloading_analysis.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _pareto_3d(results, output_dir):
    valid = _filter_nonempty(results)
    if not valid:
        return
    try:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        colors = plt.cm.tab10(np.linspace(0, 1, len(valid)))
        for idx, (name, data) in enumerate(valid.items()):
            objs = np.array([s.objectives for s in data["pareto"] if s.objectives is not None])
            if objs.size == 0:
                continue
            ax.scatter(objs[:, 0], objs[:, 1], objs[:, 2],
                       c=[colors[idx]], s=10, alpha=0.7, label=name)
        ax.set_xlabel(OBJ_SHORT[0])
        ax.set_ylabel(OBJ_SHORT[1])
        ax.set_zlabel(OBJ_SHORT[2])
        ax.set_title("3D Pareto Front (Energy / Delay / Load Balance)")
        ax.legend(fontsize=8)
        path = os.path.join(output_dir, "pareto_3d.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
    except Exception:
        pass


def _pareto_scatter_all(results, output_dir):
    valid = _filter_nonempty(results)
    if not valid:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(valid)))
    for idx, (name, data) in enumerate(valid.items()):
        objs = np.array([s.objectives for s in data["pareto"] if s.objectives is not None])
        if objs.size == 0:
            continue
        ax.scatter(objs[:, 0], objs[:, 1], c=[colors[idx]], s=10, alpha=0.6, label=name)
    ax.set_xlabel(OBJ_NAMES[0])
    ax.set_ylabel(OBJ_NAMES[1])
    ax.set_title("Pareto Fronts: Energy vs Delay (All Algorithms)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(output_dir, "pareto_scatter_all.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _summary_table(results) -> str:
    lines = []
    lines.append("=" * 80)
    lines.append(f"{'Algorithm':<20} {'Pareto Size':<15} {'Best Scalar':<20} {'Violations':<15}")
    lines.append("-" * 80)
    for name, data in results.items():
        pareto = data.get("pareto", [])
        conv = data.get("convergence", [])
        psize = len(pareto)
        best_scalar = min(conv) if conv else float("nan")
        violations = 0.0
        if pareto:
            scalars = [np.sum(s.objectives) for s in pareto if s.objectives is not None]
            if scalars:
                best = pareto[int(np.argmin(scalars))]
                violations = best.constraint_violations
        lines.append(f"{name:<20} {psize:<15} {best_scalar:<20.6e} {violations:<15.6f}")
    lines.append("=" * 80)
    return "\n".join(lines)


def run_analysis(results, output_dir="outputs", config=None):
    os.makedirs(output_dir, exist_ok=True)

    _pareto_pairwise(results, output_dir)
    _convergence_comparison(results, output_dir)
    _comparison_bars(results, output_dir)
    _offloading_analysis(results, output_dir)
    _pareto_3d(results, output_dir)
    _pareto_scatter_all(results, output_dir)

    summary = _summary_table(results)
    print(summary)

    with open(os.path.join(output_dir, "results_summary.txt"), "w") as f:
        f.write(summary)

    with PdfPages(os.path.join(output_dir, "analysis_report.pdf")) as pdf:
        for fname in ["pareto_pairwise.png", "convergence_comparison.png",
                       "comparison_bars.png", "offloading_analysis.png",
                       "pareto_3d.png", "pareto_scatter_all.png"]:
            fpath = os.path.join(output_dir, fname)
            if os.path.exists(fpath):
                img = plt.imread(fpath)
                fig, ax = plt.subplots(figsize=(10, 8))
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(fname.replace(".png", "").replace("_", " ").title())
                pdf.savefig(fig)
                plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axis("off")
        ax.text(0.05, 0.95, summary, fontsize=8, fontfamily="monospace",
                transform=ax.transAxes, verticalalignment="top")
        ax.set_title("Results Summary", fontsize=12)
        pdf.savefig(fig)
        plt.close(fig)

    print(f"[ANALYSIS] Plots + PDF saved to {output_dir}/")
